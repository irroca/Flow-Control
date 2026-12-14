"""SD3.5, one image per block. Share identical Euler prefixes ONLY within a block."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import time
import cv2
import numpy as np
import torch
from diffusers import SD3ControlNetModel, StableDiffusion3ControlNetPipeline
from scripts.generate import sha, preprocess, path_stats
from scripts.grids import default_grid
from scripts.edges import compare, edges
from phase2.design import load, seed_for, schedule, fingerprint
from phase2.encode import read

ROOT=Path('runs/phase2')
DEVICE='cuda'

def model():
    opts=dict(local_files_only=True,use_safetensors=True,torch_dtype=torch.float16)
    cn=SD3ControlNetModel.from_pretrained('models/control',**opts)
    empty={k+s:None for k in ('text_encoder','tokenizer') for s in ('','_2','_3')}
    pipe=StableDiffusion3ControlNetPipeline.from_pretrained('models/base',controlnet=cn,**empty,**opts)
    pipe.to(DEVICE)
    pipe.set_progress_bar_config(disable=True)
    for m in pipe.components.values():
        if isinstance(m,torch.nn.Module):
            m.eval().requires_grad_(False)
    assert pipe.scheduler.config.shift==3 and not pipe.scheduler.config.use_dynamic_shifting
    assert pipe.transformer.config.num_layers==24
    return pipe

def guided(output,cfg):
    neg,pos=output.chunk(2)
    return neg+cfg*(pos-neg)

def rms(v):
    return v.float().square().mean().sqrt()

class Block:
    def __init__(self,pipe,cfg,case,seed):
        self.pipe,self.cfg,self.case,self.seed=pipe,cfg,case,seed
        self.control=preprocess(case,cfg)
        a,b=read(case['prompt'])
        na,nb=read(cfg['negative'])
        self.text=dict(prompt_embeds=a,negative_prompt_embeds=na,
                       pooled_prompt_embeds=b,negative_pooled_prompt_embeds=nb)
        self.tokens=torch.cat([na,a])
        self.pooled=torch.cat([nb,b])
        self.size=cfg['resolution']
        self.tensors={}
        torch.manual_seed(100000+seed)
        ctrl=pipe.prepare_image(image=self.control,width=self.size,height=self.size,batch_size=1,
             num_images_per_prompt=1,device=DEVICE,dtype=a.dtype,do_classifier_free_guidance=True,guess_mode=False)
        zero=pipe.controlnet.config.force_zeros_for_pooled_projection
        shift=0 if zero else pipe.vae.config.shift_factor
        self.c=(pipe.vae.encode(ctrl).latent_dist.sample()-shift)*pipe.vae.config.scaling_factor
        self.ctext=None if pipe.controlnet.config.joint_attention_dim is None else self.tokens
        self.cpool=torch.zeros_like(self.pooled) if zero else self.pooled
        self.z=pipe.prepare_latents(1,pipe.transformer.config.in_channels,self.size,self.size,a.dtype,
                                    DEVICE,torch.Generator(device=DEVICE).manual_seed(seed),None)
        self.hashes=dict(noise_hash=sha(self.z),condition_hash=sha(self.c),text_hash=sha(self.tokens),
                         pooled_hash=sha(self.pooled))
        pipe.scheduler.set_timesteps(cfg['n'],device=DEVICE)
        self.ss=pipe.scheduler.sigmas.tolist()
        np.testing.assert_allclose(self.ss,default_grid(6),atol=2e-7)

    def stock(self,arm):
        assert arm in ('full','front')
        torch.manual_seed(100000+self.seed)
        return self.pipe(**self.text,control_image=self.control,height=self.size,width=self.size,
                  num_inference_steps=6,generator=torch.Generator(device=DEVICE).manual_seed(self.seed),
                  guidance_scale=self.cfg['cfg'],controlnet_conditioning_scale=self.cfg['control'],
                  control_guidance_end=1. if arm=='full' else 2/6).images[0]

    def infer(self,arm,diagnose=False):
        pipe,cfg=self.pipe,self.cfg
        ss=self.ss
        spec=schedule(ss,arm,cfg['control'])
        pipe.scheduler.set_timesteps(6,device=DEVICE)
        history=[self.z]
        carry=None
        extra=[]
        steps=controls=0
        # A cached raw DiT output is only valid at exactly the same input and control history.
        # hold has a private cache so that no intermediate residual needs to be shared.
        prefix=('hold',) if spec['reuse'] else ()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        for i,(t,w) in enumerate(zip(pipe.scheduler.timesteps,spec['weights'],strict=True)):
            prefix=prefix+(w,)
            z=history[-1]
            if prefix in self.tensors and not diagnose:
                old_z,raw=self.tensors[prefix]
                assert torch.equal(old_z,z), 'Prefix replay diverged'
            else:
                x=torch.cat([z,z])
                common=dict(hidden_states=x,timestep=t.expand(2),joint_attention_kwargs=None,return_dict=False)
                if w:
                    carry=pipe.controlnet(**common,encoder_hidden_states=self.ctext,pooled_projections=self.cpool,
                            controlnet_cond=self.c,conditioning_scale=w)[0]
                    controls+=1
                elif not spec['reuse']:
                    carry=None
                assert (carry is not None)==bool(spec['applied'][i])
                kw=dict(**common,encoder_hidden_states=self.tokens,pooled_projections=self.pooled)
                raw=pipe.transformer(**kw,block_controlnet_hidden_states=carry)[0]
                steps+=1
                if diagnose:
                    assert arm=='full'
                    off=pipe.transformer(**kw,block_controlnet_hidden_states=None)[0]
                    dv=guided(raw,cfg['cfg']).float()-guided(off,cfg['cfg']).float()
                    extra.append(torch.stack([rms(dv),rms(dv)*(ss[i]-ss[i+1]),rms(guided(off,cfg['cfg']))]))
                self.tensors[prefix]=(z,raw)
            v=guided(raw,cfg['cfg'])
            history.append(pipe.scheduler.step(v,t,z,return_dict=False)[0])
        latent=history[-1]/pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor
        rgb=pipe.vae.decode(latent,return_dict=False)[0]
        image=pipe.image_processor.postprocess(rgb,output_type='pil')[0]
        torch.cuda.synchronize()
        seconds=time.perf_counter()-start
        peak=torch.cuda.max_memory_allocated()/2**30
        if not torch.isfinite(rgb).all() or np.asarray(image).std()<1.:
            raise ValueError(f'Invalid output {self.case["id"]} {arm}')
        metrics=compare(np.asarray(self.control)[:,:,0],edges(np.asarray(image)),cfg['radius'])
        return image,dict(**self.hashes,**spec,**metrics,**path_stats(history),sigmas=ss,
             id=self.case['id'],seed=self.seed,split=self.case['split'],arm=arm,n_dit=6,cfg_batch=2,
             resolution=self.size,seconds=seconds,peak_gib=peak,computed_dit=steps,computed_control=controls,
             diagnostic_dit=len(extra),probe=torch.stack(extra).tolist() if extra else [],
             gpu=os.environ.get('CUDA_VISIBLE_DEVICES','0'),device=torch.cuda.get_device_name(),
             image_hash=hashlib.sha256(image.tobytes()).hexdigest())

def parity(pipe,cfg,case):
    block=Block(pipe,cfg,case,771)
    for arm in ('full','front'):
        ref=block.stock(arm)
        ours,stats=block.infer(arm)
        np.testing.assert_array_equal(np.asarray(ref),np.asarray(ours))
        print('Stock exact pixels',arm,'physical DiT/ControlNet',stats['computed_dit'],stats['computed_control'],flush=True)

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--rank',type=int,default=0)
    ap.add_argument('--workers',type=int,default=1)
    ap.add_argument('--split',choices=['dev','test','all'],default='all')
    args=ap.parse_args()
    assert 0<=args.rank<args.workers
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    cfg,cases=load()
    ident=fingerprint(cfg)
    pipe=None
    for i,case in enumerate(cases):
        if i%args.workers!=args.rank or args.split not in ('all',case['split']):
            continue
        seed=seed_for(cfg,i)
        dest=ROOT/case['id']/str(seed)
        dest.mkdir(parents=True,exist_ok=True)
        order=cfg['arms'][:]
        random.Random(seed).shuffle(order)
        todo=[]
        for arm in order:
            file=dest/(arm+'.json')
            if file.exists() and json.loads(file.read_bytes())['experiment']!=ident:
                raise ValueError(f'Changed experiment at {file}')
            if not file.exists() or not file.with_suffix('.png').exists():
                todo.append(arm)
        if not todo: continue
        if pipe is None:
            pipe=model()
            parity(pipe,cfg,cases[0])
        block=Block(pipe,cfg,case,seed)
        block.control.save(dest/'control.png')
        for arm in todo:
            image,stats=block.infer(arm,arm=='full' and case['split']==cfg['diagnostic_split'])
            stats.update(experiment=ident)
            file=dest/(arm+'.json')
            image.save(file.with_suffix('.png'),compress_level=1)
            tmp=file.with_suffix('.tmp')
            tmp.write_text(json.dumps(stats,allow_nan=False)+'\n')
            tmp.replace(file)
            print(i,case['id'],arm,'F1 %.4f seconds %.3f peak %.2f'%(stats['f1'],stats['seconds'],stats['peak_gib']),flush=True)
        del block

if __name__=='__main__':
    main()
