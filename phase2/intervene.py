"""Change a single color word while holding the source and both noise draws fixed."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random

import cv2
import torch
from diffusers import StableDiffusion3Pipeline
from safetensors.torch import save_file

from phase2.design import load,seed_for,fingerprint
from phase2.encode import read,key
from phase2.run import model,Block
from phase2.score import foil,COLOR,SWAP

ARMS=['front','back_eq','hold','full']
OUT=Path('runs/phase2-color')

def edit(prompt):
    # Keep capitalization and all non-color tokens exactly as used by the original T5.
    if foil(prompt) is None:
        return None
    def sub(match):
        old=match.group()
        new=SWAP[old.lower()]
        return new.upper() if old.isupper() else new.capitalize() if old.istitle() else new
    edited=COLOR.sub(sub,prompt)
    assert edited.lower()==foil(prompt)
    return edited

def identity(cfg):
    return hashlib.sha256(fingerprint(cfg).encode()+Path(__file__).read_bytes()+
                          Path('phase2/score.py').read_bytes()).hexdigest()

@torch.inference_mode()
def encode(jobs):
    prompts=[prompt for _,_,prompt in jobs if not key(prompt).exists()]
    if prompts:
        pipe=StableDiffusion3Pipeline.from_pretrained('models/base',transformer=None,vae=None,
              local_files_only=True,use_safetensors=True,torch_dtype=torch.float16).to('cuda')
        for p in prompts:
            a,_,b,_=pipe.encode_prompt(prompt=p,prompt_2=None,prompt_3=None,
                                       device=torch.device('cuda'),do_classifier_free_guidance=False)
            if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
                raise FloatingPointError('Nonfinite text features')
            f=key(p)
            tmp=f.with_suffix('.tmp')
            save_file({'tokens':a.cpu().contiguous(),'pooled':b.cpu().contiguous()},str(tmp))
            tmp.replace(f)
    for _,_,p in jobs: read(p,'cpu')
    print('Verified',len(jobs),'alternate embeddings')

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--encode',action='store_true')
    ap.add_argument('--rank',type=int,default=0)
    ap.add_argument('--workers',type=int,default=1)
    args=ap.parse_args()
    assert 0<=args.rank<args.workers
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    cfg,cases=load()
    ident=identity(cfg)
    jobs=[(case,seed_for(cfg,i),edit(case['prompt'])) for i,case in enumerate(cases)
          if case['split']=='test' and foil(case['prompt']) is not None]
    assert len(jobs)==22
    if args.encode:
        encode(jobs)
        return
    pipe=None
    for case,seed,alt in jobs[args.rank::args.workers]:
        dest=OUT/case['id']/str(seed)
        dest.mkdir(parents=True,exist_ok=True)
        todo=[]
        for arm in ARMS:
            file=dest/(arm+'.json')
            if file.exists() and json.loads(file.read_bytes())['experiment']!=ident:
                raise ValueError(f'Changed experiment at {file}')
            if not file.exists() or not file.with_suffix('.png').exists():
                todo.append(arm)
        if not todo: continue
        if pipe is None: pipe=model()
        block=Block(pipe,cfg,dict(case,prompt=alt),seed)
        block.control.save(dest/'control.png')
        random.Random(seed).shuffle(todo)
        for arm in todo:
            image,r=block.infer(arm)
            r.update(experiment=ident,alt_prompt=alt)
            file=dest/(arm+'.json')
            image.save(file.with_suffix('.png'),compress_level=1)
            tmp=file.with_suffix('.tmp')
            tmp.write_text(json.dumps(r,allow_nan=False)+'\n')
            tmp.replace(file)
            print(r['id'],arm,alt,flush=True)
        del block

if __name__=='__main__':
    main()
