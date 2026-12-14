"""Verify matching and source/output pixels, then score on CPU while generators run."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time

import cv2
import numpy as np
from PIL import Image
import torch
from torch.nn.functional import normalize
from transformers import SiglipModel, SiglipProcessor

from phase2.design import load, fingerprint, seed_for, schedule
from scripts.edges import edges, compare
from scripts.generate import preprocess
from scripts.grids import default_grid

RUN=Path('runs/phase2')
OUT=Path('results/phase2')
SWAP={'red':'blue','blue':'red','yellow':'green','green':'yellow'}
COLOR=re.compile(r'\b(red|blue|yellow|green|orange|purple)\b',re.I)

def foil(text):
    hits=COLOR.findall(text.lower())
    if len(hits)!=1 or hits[0] not in SWAP:
        return None
    return COLOR.sub(SWAP[hits[0]],text.lower())

def validate(rows,case,seed,cfg,ident):
    if [r['arm'] for r in rows]!=cfg['arms']:
        raise ValueError('Incomplete or duplicated arm')
    for field in ('noise_hash','condition_hash','text_hash','pooled_hash','target_density'):
        if len({r[field] for r in rows})!=1:
            raise ValueError(f'Unpaired {field} in {case["id"]}')
    for r in rows:
        required=dict(experiment=ident,id=case['id'],split=case['split'],seed=seed,resolution=cfg['resolution'],
                      n_dit=6,cfg_batch=2,**schedule(r['sigmas'],r['arm'],cfg['control']))
        np.testing.assert_allclose(r['sigmas'],default_grid(6),atol=2e-7)
        for k,v in required.items():
            if r[k]!=v:
                raise ValueError(f'{case["id"]} {r["arm"]} wrong {k}')
        if not (0<=r['computed_control']<=r['n_control'] and
                r['computed_control']<=r['computed_dit']<=6 and
                r['n_control']-r['computed_control']<=6-r['computed_dit']):
            raise ValueError('Invalid physical call counts')
        n=6 if r['arm']=='full' and case['split']==cfg['diagnostic_split'] else 0
        if len(r['probe'])!=n or r['diagnostic_dit']!=n:
            raise ValueError('Unexpected probe data')
    json.dumps(rows,allow_nan=False)

def verified_images(rows,folder,case,cfg):
    ref=np.asarray(preprocess(case,cfg))[:,:,0]
    with Image.open(folder/'control.png') as im:
        np.testing.assert_array_equal(ref,np.asarray(im.convert('L')))
    images=[]
    for r in rows:
        with Image.open(folder/(r['arm']+'.png')) as im:
            im=im.convert('RGB')
            if hashlib.sha256(im.tobytes()).hexdigest()!=r['image_hash']:
                raise ValueError('Generated image mismatch')
            pred=edges(np.asarray(im))
            m=compare(ref,pred,cfg['radius'])
            if any(r[k]!=v for k,v in m.items()):
                raise ValueError('Edge score mismatch')
            r.update(net_f1=m['excess_f1'],density=m['target_density'])
            for name,v in [('px1',compare(ref,pred,1)),('px4',compare(ref,pred,4)),
                           ('weak',compare(ref,cv2.Canny(cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2GRAY),50,100),2))]:
                r['net_'+name]=v['excess_f1']
                r['f1_'+name]=v['f1']
            images.append(im)
    return images

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--watch',action='store_true',help='wait for producers, with a 20 min inactivity limit')
    parser.add_argument('--fresh',action='store_true',help='recompute previously scored images as well')
    args=parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    cfg,cases=load()
    ident=fingerprint(cfg)
    score_key=hashlib.sha256(Path(__file__).read_bytes()+Path('configs/siglip.lock.json').read_bytes()).hexdigest()
    cache=Path('cache/phase2_scores')/ident/score_key
    cache.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    processor=SiglipProcessor.from_pretrained('models/siglip',local_files_only=True)
    model=SiglipModel.from_pretrained('models/siglip',local_files_only=True,use_safetensors=True).float().eval()
    todo=set(range(len(cases)))
    last=time.monotonic()
    while todo:
        for i in sorted(todo):
            case=cases[i]
            seed=seed_for(cfg,i)
            folder=RUN/case['id']/str(seed)
            files=[folder/(a+'.json') for a in cfg['arms']]
            if not all(p.is_file() for p in files):
                continue
            payloads=[p.read_bytes() for p in files]
            source=hashlib.sha256(b''.join(payloads)).hexdigest()
            target=cache/(case['id']+'.json')
            cached=json.loads(target.read_bytes()) if target.exists() and not args.fresh else {}
            if cached.get('source')!=source:
                rows=[json.loads(b) for b in payloads]
                validate(rows,case,seed,cfg,ident)
                images=verified_images(rows,folder,case,cfg)
                alternative=foil(case['prompt'])
                labels=[case['prompt'].lower()]+([alternative] if alternative else [])
                inputs=processor(text=labels,images=images,padding='max_length',truncation=True,
                                 max_length=64,return_tensors='pt')
                result=model(**inputs)
                scores=(normalize(result.image_embeds,dim=-1)@normalize(result.text_embeds,dim=-1).T).numpy()
                if not np.isfinite(scores).all():
                    raise ValueError('Nonfinite SigLIP score')
                for r,s in zip(rows,scores,strict=True):
                    r['siglip']=float(s[0])
                    r['foil']=alternative
                    r['color_margin']=float(s[0]-s[1]) if alternative else None
                tmp=target.with_suffix('.tmp')
                tmp.write_text(json.dumps(dict(source=source,rows=rows),allow_nan=False))
                tmp.replace(target)
            todo.remove(i)
            last=time.monotonic()
            print('Scored',len(cases)-len(todo),case['id'],flush=True)
        if todo:
            if not args.watch or time.monotonic()-last>1200:
                raise SystemExit(f'Missing {len(todo)} full blocks, refusing final analysis')
            time.sleep(10)
    rows=[]
    for i,case in enumerate(cases):
        record=json.loads((cache/(case['id']+'.json')).read_bytes())
        validate(record['rows'],case,seed_for(cfg,i),cfg,ident)
        rows.extend(record['rows'])
    (OUT/'traces.json').write_text(json.dumps(rows,allow_nan=False)+'\n')
    (OUT/'verification.json').write_text(json.dumps(dict(experiment=ident,scoring=score_key,
        samples=len(cases),rows=len(rows),device='cpu',precision='float32',manifest=cfg['manifest_sha256'],
        physical_dit=sum(r['computed_dit'] for r in rows),physical_control=sum(r['computed_control'] for r in rows),
        probes=sum(r['diagnostic_dit'] for r in rows),max_peak_gib=max(r['peak_gib'] for r in rows)),indent=2)+'\n')
    print('Verified generation and scoring',len(rows))

if __name__=='__main__':
    main()
