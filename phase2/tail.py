"""Exploratory last-interval ablation on all 16 development cases only."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random
import cv2
import torch
import numpy as np
from phase2.run import Block,model
from phase2.design import fingerprint,load,seed_for
from scripts.edges import edges,compare
from scripts.generate import sha
ROOT=Path('runs/phase2-tail')
ARMS=['front','hold','full','off']

def identity(cfg):
    return hashlib.sha256(fingerprint(cfg).encode()+Path(__file__).read_bytes()).hexdigest()

@contextmanager
def split_last(block):
    scheduler=block.pipe.scheduler
    setup=scheduler.set_timesteps
    ss=block.ss
    def configure(*args,**kw):
        setup(*args,**kw)
        assert scheduler.sigmas.tolist()==ss
        scheduler.sigmas[-2]=scheduler.sigmas[-3]/2
        scheduler.timesteps[-1]=scheduler.sigmas[-2]*scheduler.config.num_train_timesteps
        assert scheduler.sigmas.tolist()[:-2]==ss[:-2]
    scheduler.set_timesteps=configure
    try:
        configure(6,device='cuda')
        block.ss=scheduler.sigmas.tolist()
        block.tensors.clear()
        yield
    finally:
        scheduler.set_timesteps=setup
        block.ss=ss
        block.tensors.clear()
        setup(6,device='cuda')

def reference(block):
    pipe=block.pipe
    captured=[]
    def remember(mod,args,kw):
        if not captured:
            captured.append((sha(kw['hidden_states'][:1]),sha(kw['controlnet_cond'])))
    h=pipe.controlnet.register_forward_pre_hook(remember,with_kwargs=True)
    try:
        torch.manual_seed(100000+block.seed)
        im=pipe(**block.text,control_image=block.control,height=block.size,width=block.size,
             num_inference_steps=30,generator=torch.Generator(device='cuda').manual_seed(block.seed),
             guidance_scale=block.cfg['cfg'],controlnet_conditioning_scale=block.cfg['control']).images[0]
    finally:
        h.remove()
    assert captured==[(block.hashes['noise_hash'],block.hashes['condition_hash'])]
    assert len(pipe.scheduler.sigmas)==31 and np.asarray(im).std()>1
    m=compare(np.asarray(block.control)[:,:,0],edges(np.asarray(im)),block.cfg['radius'])
    return im,dict(**m,**block.hashes,id=block.case['id'],seed=block.seed,arm='full30',split='dev',
                   n_dit=30,n_control=30,area=.8,sigmas=pipe.scheduler.sigmas.tolist(),
                   image_hash=hashlib.sha256(im.tobytes()).hexdigest())

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=1)
    ap.add_argument('--rank',type=int,default=0)
    args=ap.parse_args()
    assert 0<=args.rank<args.workers
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    cfg,cases=load()
    ident=identity(cfg)
    pipe=model()
    for i,c in enumerate(cases):
        if c['split']!='dev' or i%args.workers!=args.rank: continue
        seed=seed_for(cfg,i)
        dest=ROOT/c['id']/str(seed)
        dest.mkdir(parents=True,exist_ok=True)
        orig=Path('runs/phase2')/c['id']/str(seed)
        block=Block(pipe,cfg,c,seed)
        order=ARMS+['full30']
        random.Random(seed).shuffle(order)
        for label in order:
            path=dest/(label+'.json')
            if path.is_file() and path.with_suffix('.png').is_file():
                if json.loads(path.read_bytes())['experiment']!=ident:
                    raise ValueError('Different tail experiment')
                continue
            base=json.loads((orig/(('full' if label=='full30' else label)+'.json')).read_bytes())
            assert base['experiment']==fingerprint(cfg)
            assert all(base[k]==v for k,v in block.hashes.items())
            if label=='full30':
                im,r=reference(block)
            else:
                with split_last(block):
                    im,r=block.infer(label)
                assert r['update_norms'][:4]==base['update_norms'][:4]
                assert r['sigmas'][:5]==base['sigmas'][:5]
                assert abs(r['area']-base['area'])<1e-7
                assert r['computed_dit']==6 and r['computed_control']==base['n_control']
            r['experiment']=ident
            im.save(path.with_suffix('.png'),compress_level=1)
            temp=path.with_suffix('.tmp')
            temp.write_text(json.dumps(r,allow_nan=False)+'\n')
            temp.replace(path)
            print(i,c['id'],label,r['excess_f1'],flush=True)
        del block

if __name__=='__main__':
    main()
