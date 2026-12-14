"""Verify paired runs and calculate independent SigLIP text/image cosine at full image input."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from transformers import SiglipModel, SiglipProcessor

from scripts.generate import experiment_id
from scripts.summarize import summarize


def verify(run, cfg, cases, partial):
    rows, grouped = [], defaultdict(list)
    identity = experiment_id(cfg)
    if 'budget_provider_sha256' in cfg:
        assert hashlib.sha256(Path('scripts/budget.py').read_bytes()).hexdigest() == cfg['budget_provider_sha256']
    for case in cases:
        for seed in cfg['seeds']:
            for arm, params in cfg['arms'].items():
                path = run/case['id']/str(seed)/(arm+'.json')
                if partial and not path.is_file():
                    continue
                d = json.loads(path.read_text())
                key = (case['id'],seed)
                assert (d['id'],d['seed'],d['arm'],d['split']) == (*key,arm,case['split'])
                assert d['experiment'] == identity, f'Different code/config: {path}'
                assert d['n_dit'] == len(d['weights']) == params['n']
                assert d['n_control'] == sum(w != 0 for w in d['weights'])
                if isinstance(params.get('policy'),list):
                    assert d['weights'] == [w*cfg['control'] for w in params['policy']]
                assert d['cfg_batch'] == 2 and len(d['sigmas']) == params['n']+1
                assert path.with_suffix('.png').is_file()
                grouped[key].append(d)
                rows.append(d)
    if not rows:
        raise ValueError('No completed observations')
    for key,records in grouped.items():
        for k in ('noise_hash','condition_hash','gpu'):
            assert len({r[k] for r in records}) == 1, f'Unpaired {key} {k}'
    print(f'Validated {len(rows)} generations in {len(grouped)} matched blocks')
    return rows


@torch.inference_mode()
def score(run, cases, rows):
    path = 'models/siglip'
    processor = SiglipProcessor.from_pretrained(path, local_files_only=True)
    model = SiglipModel.from_pretrained(path,local_files_only=True,use_safetensors=True).float().cuda().eval()
    prompts = [case['prompt'].lower() for case in cases]
    indices = {c['id']:i for i,c in enumerate(cases)}
    for i in range(0,len(rows),16):
        block = rows[i:i+16]
        images = []
        for r in block:
            file = run/r['id']/str(r['seed'])/(r['arm']+'.png')
            with Image.open(file) as im:
                im = im.convert('RGB')
                assert hashlib.sha256(im.tobytes()).hexdigest() == r['image_hash']
                images.append(im)
        inputs = processor(text=prompts,images=images,padding='max_length',truncation=True,
                           max_length=64,return_tensors='pt').to('cuda')
        out = model(**inputs)
        cos = (torch.nn.functional.normalize(out.image_embeds,dim=-1)
               @ torch.nn.functional.normalize(out.text_embeds,dim=-1).T).cpu().numpy()
        assert np.isfinite(cos).all()
        for r,values in zip(block,cos):
            idx = indices[r['id']]
            r['siglip'] = float(values[idx])
            r['margin'] = float(values[idx] - np.delete(values,idx).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run',type=Path,default=Path('runs/pilot'))
    ap.add_argument('--out',type=Path,default=Path('results/pilot'))
    ap.add_argument('--config',type=Path,default=Path('configs/pilot.json'))
    ap.add_argument('--partial',action='store_true')
    args = ap.parse_args()
    cases = json.loads(Path('data/cases.json').read_text())
    cfg = json.loads(args.config.read_text())
    rows = verify(args.run,cfg,cases,args.partial)
    score(args.run,cases,rows)
    args.out.mkdir(exist_ok=True,parents=True)
    with (args.out/'rows.csv').open('w',newline='') as f:
        csvfile = csv.DictWriter(f,[k for k,v in rows[0].items() if not isinstance(v,list)],extrasaction='ignore')
        csvfile.writeheader()
        csvfile.writerows(rows)
    (args.out/'traces.json').write_text(json.dumps(rows,allow_nan=False,indent=1)+'\n')
    summarize(rows,args.out)


if __name__ == '__main__':
    main()
