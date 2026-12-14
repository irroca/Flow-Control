"""Probe the attainable gain of changing only step 5. Cache frozen supervision on new data."""
import argparse
import json
import os
from pathlib import Path
import shutil
import cv2
import torch
from safetensors.torch import save_file
from phase2.design import load as old_load, seed_for, fingerprint
from phase2.run import model, Block
from phase3.core import CACHE,ROOT,REFRESH,condition,field,average,decode,rgb_hash,write_json,digest
from phase3.data import load, jobs, SHA

def prefix(b):
    sch=b.pipe.scheduler
    z=b.z
    for i in range(4):
        t=sch.timesteps[i]
        if i in REFRESH: carry=condition(b,z,t)
        prev,_=field(b,z,t,carry)
        z=sch.step(prev,t,z,return_dict=False)[0]
    v,raw=field(b,z,sch.timesteps[4],carry)
    features=dict(z=z,v=v,pos=raw[1:],prev=prev,control=b.c[1:])
    return features,carry

def teacher(b,x,carry):
    z=x["z"]
    t=b.pipe.scheduler.timesteps[4]
    fresh=condition(b,z,t)
    f=field(b,z,t,fresh)[0]
    targets={"fresh1":f.float()}
    for parts in (2,4):
        targets["fresh"+str(parts)]=average(b,z,4,f,fresh=True,parts=parts)
        targets["held"+str(parts)]=average(b,z,4,x["v"],carry,parts=parts)
    return targets

def finish(b,z,velocity,carry,split=False):
    sch=b.pipe.scheduler
    sch.set_timesteps(6,device="cuda")
    if split:
        sch.sigmas[-2]=sch.sigmas[-3]/2
        sch.timesteps[-1]=sch.sigmas[-2]*1000
    z=sch.step(velocity.to(z.dtype),sch.timesteps[4],z,return_dict=False)[0]
    last=field(b,z,sch.timesteps[5],carry)[0]
    z=sch.step(last,sch.timesteps[5],z,return_dict=False)[0]
    return decode(b,z)

def dump_arm(out,b,arm,image,n_dit,n_control,**extra):
    if not (out/(arm+".png")).exists() or rgb_hash(image)!=read_hash(out/(arm+".png")):
        image.save(out/(arm+".png"),compress_level=1)
    rec=dict(id=b.case["id"],seed=b.seed,arm=arm,image_hash=rgb_hash(image),
             n_dit=n_dit,n_control=n_control,**b.hashes,**extra)
    write_json(out/(arm+".json"),rec)

def read_hash(path):
    from PIL import Image
    with Image.open(path) as src: return rgb_hash(src.convert("RGB"))

def dev_images(b,x,carry,y,version):
    dest=ROOT/"oracle"/b.case["id"]/str(b.seed)
    dest.mkdir(parents=True,exist_ok=True)
    for arm in ["hold","split",*y]:
        im=finish(b,x["z"],y.get(arm,x["v"]),carry,arm=="split")
        if arm in ("hold","split"):
            folder="phase2-tail" if arm=="split" else "phase2"
            old=json.loads((Path("runs")/folder/b.case["id"]/str(b.seed)/"hold.json").read_bytes())
            assert all(old[k]==v for k,v in b.hashes.items()) and rgb_hash(im)==old["image_hash"]
        extra=int(arm[-1]) if arm in y else 0
        fresh=arm.startswith("fresh")
        dump_arm(dest,b,arm,im,6+extra-int(arm in y),2+extra*int(fresh),version=version)
    ref=Path("runs/phase2-tail")/b.case["id"]/str(b.seed)
    old=json.loads((ref/"full30.json").read_bytes())
    assert all(old[k]==v for k,v in b.hashes.items()) and read_hash(ref/"full30.png")==old["image_hash"]
    for ext in ("json","png"): shutil.copyfile(ref/("full30."+ext),dest/("full30."+ext))

def version(cfg):
    return [fingerprint(cfg),SHA,digest("phase3/core.py"),digest(__file__),digest("phase3/data.py")]

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--mode",choices=["oracle","cache","both"],default="both")
    args=parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    cfg,_=load()
    tag=version(cfg)
    _,prior=old_load()
    queue=[]
    if args.mode!="cache":
        queue.extend((c,seed_for(cfg,i)) for i,c in enumerate(prior) if c["split"]=="dev")
    if args.mode!="oracle":
        queue.extend(jobs("train"))
        queue.extend(jobs("val"))
    pipe=model()
    for n,(c,seed) in enumerate(queue):
        if n%int(os.environ["WORKERS"])!=int(os.environ["RANK"]): continue
        output=CACHE/c["split"]/c["id"]
        output.mkdir(exist_ok=True,parents=True)
        record=output/"metadata.json"
        if record.is_file():
            old=json.loads(record.read_bytes())
            assert old["version"]==tag and old["seed"]==seed and old["sha256"]==digest(output/"step.safetensors")
            continue
        b=Block(pipe,cfg,c,seed)
        x,carry=prefix(b)
        y=teacher(b,x,carry)
        data={k:v.detach().float().contiguous().cpu() for k,v in {**x,**y}.items()}
        assert all(v.shape==(1,16,128,128) and torch.isfinite(v).all() for v in data.values())
        if c["split"]=="dev": dev_images(b,x,carry,y,tag)
        save_file(data,str(output/"step.safetensors"))
        write_json(record,dict(id=c["id"],seed=seed,split=c["split"],version=tag,**b.hashes,
                             h=b.ss[4]-b.ss[5],sha256=digest(output/"step.safetensors")))
        print(n,c["id"],c["split"],flush=True)
        del b,x,y,carry

if __name__=="__main__": main()
