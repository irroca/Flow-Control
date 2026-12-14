"""Paired 6-step grid changes and a 30-step anchor, on the original dev prompts only."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from torch.nn.functional import normalize
from transformers import SiglipModel,SiglipProcessor
from phase2.tail import ARMS,ROOT,identity
from phase2.design import load,fingerprint,seed_for
from phase2.detail import measure
from phase2.coarse import reduced
from phase2.analyze import stats
from scripts.edges import compare,edges
from scripts.summarize import save

OUT=Path('results/phase2/tail')
FIELDS=['net_f1','net_512','siglip','f1','hf_share','fine','middle','coarse','pred_density']
LABELS=['front','front_split','hold','hold_split','full','full_split','off','off_split','full30']

def get_pair(folder,arm,ident,case,seed):
    r=json.loads((folder/(arm+'.json')).read_bytes())
    assert r['experiment']==ident and (r['id'],r['seed'],r['arm'])==(case['id'],seed,arm)
    with Image.open(folder/(arm+'.png')) as im:
        image=im.convert('RGB')
    assert image.size==(1024,1024) and hashlib.sha256(image.tobytes()).hexdigest()==r['image_hash']
    return r,image

@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    cfg,cases=load()
    OUT.mkdir(exist_ok=True,parents=True)
    processor=SiglipProcessor.from_pretrained('models/siglip',local_files_only=True)
    model=SiglipModel.from_pretrained('models/siglip',local_files_only=True,use_safetensors=True).float().eval()
    paired=[]; rows=[]
    for i,c in enumerate(cases):
        if c['split']!='dev': continue
        seed=seed_for(cfg,i)
        old=Path('runs/phase2')/c['id']/str(seed)
        new=ROOT/c['id']/str(seed)
        samples={}
        for a in ARMS:
            samples[a]=get_pair(old,a,fingerprint(cfg),c,seed)
            samples[a+'_split']=get_pair(new,a,identity(cfg),c,seed)
            r=samples[a][0]; s=samples[a+'_split'][0]
            assert r['sigmas'][:5]==s['sigmas'][:5] and r['update_norms'][:4]==s['update_norms'][:4]
            assert s['sigmas'][5]==s['sigmas'][4]/2 and r['applied']==s['applied']
            assert abs(r['area']-s['area'])<1e-7
        samples['full30']=get_pair(new,'full30',identity(cfg),c,seed)
        for k in ('noise_hash','condition_hash','text_hash','pooled_hash'):
            assert len({r[k] for r,_ in samples.values()})==1
        labels=[c['prompt'].lower()]
        inputs=processor(text=labels,images=[samples[a][1] for a in LABELS],padding='max_length',
                         truncation=True,max_length=64,return_tensors='pt')
        output=model(**inputs)
        sim=(normalize(output.image_embeds,dim=-1)@normalize(output.text_embeds,dim=-1).T).numpy()[:,0]
        with Image.open(c['image']) as source:
            original=np.asarray(ImageOps.fit(source.convert('RGB'),(1024,1024),Image.Resampling.LANCZOS))
        ref=edges(original); small=reduced(original,512)
        block={}
        for a,score in zip(LABELS,sim,strict=True):
            r,im=samples[a]
            rgb=np.asarray(im)
            fine=compare(ref,edges(rgb),2)
            m=compare(small,reduced(rgb,512),1)
            assert fine['excess_f1']==r['excess_f1']
            row=dict(id=c['id'],seed=seed,arm=a,image_hash=r['image_hash'],n_control=r['n_control'],
                     n_dit=r['n_dit'],area=r['area'],net_f1=fine['excess_f1'],f1=fine['f1'],
                     pred_density=fine['pred_density'],net_512=m['excess_f1'],siglip=float(score),**measure(rgb))
            block[a]=np.array([row[k] for k in FIELDS])
            rows.append(row)
        paired.append(block)
        canvas=Image.new('RGB',(1570,776),'#faf9f5')
        pen=ImageDraw.Draw(canvas)
        pen.text((16,10),c['id']+'   '+c['prompt'],font=ImageFont.load_default(size=18),fill='#13364b')
        for j,a in enumerate(['control','off','front','hold','full','full30','off_split','front_split','hold_split','full_split']):
            x=12+310*(j%5); y=48+362*(j//5)
            im=samples[a][1] if a!='control' else Image.fromarray(ref)
            canvas.paste(im.resize((300,300),Image.Resampling.LANCZOS),(x,y+24))
            pen.text((x,y),a,font=ImageFont.load_default(size=17),fill='#163646')
            if a!='control':
                pen.text((x,y+330),'net %.3f   512 %.3f   text %.3f'%tuple(block[a][:3]),
                         font=ImageFont.load_default(size=14),fill='#27675e')
        canvas.save(OUT/(c['id']+'.jpg'),quality=91)
    assert len(paired)==16
    vals={a:np.stack([b[a] for b in paired]) for a in LABELS}
    assert all(np.isfinite(x).all() for x in vals.values())
    save(OUT/'rows.csv',rows)
    save(OUT/'summary.csv',[dict(arm=a,n=len(paired),**dict(zip(FIELDS,x.mean(0)))) for a,x in vals.items()])
    idx=np.random.default_rng(cfg['bootstrap_seed']).integers(16,size=(cfg['bootstrap_reps'],16))
    contrasts=[]
    diffs={a:vals[a+'_split']-vals[a] for a in ARMS}
    diffs.update({a+'_minus_off':diffs[a]-diffs['off'] for a in ARMS if a!='off'})
    for name,d in diffs.items():
        lo,hi=stats(d,idx)
        for j,m in enumerate(FIELDS):
            contrasts.append(dict(contrast=name,metric=m,n=16,delta=d[:,j].mean(),low=lo[j],
                                  high=hi[j],wins=int((d[:,j]>0).sum())))
    save(OUT/'contrasts.csv',contrasts)
    print((OUT/'summary.csv').read_text())

if __name__=='__main__':
    main()
