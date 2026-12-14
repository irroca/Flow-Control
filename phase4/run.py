"""Frozen P0 validation. The two relocated schedules share only their identical six velocity calls."""
import argparse
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
import cv2
import numpy as np
import torch
from phase2.design import load
from phase2.run import Block,model
from phase2.tail import reference
from phase3 import bench
from phase3.collect import dump_arm,read_hash
from phase3.core import digest,write_json,rgb_hash,condition,field,decode
from phase3.gridtest import LOCK as PREVIOUS,signature as previous_signature, jobs as previous_jobs
from phase3.learner import load_head,correct
from phase3.relocate import grid,sample
from phase4.design import jobs,arms,OUT,RUNS,LOCK,CALLS,PATH

def signature():
    assert previous_signature()==json.loads(PREVIOUS.read_bytes())
    files=[PREVIOUS,PATH,"data/phase4/audit.json","docs/phase4-protocol.md",
           "configs/phase2.json","configs/siglip.lock.json","configs/base.lock.json","configs/control.lock.json",
           "phase2/tail.py","phase2/coarse.py","phase2/detail.py","phase2/intervene.py","phase3/bench.py",
           "phase3/collect.py","phase3/learner.py","phase3/aggregate.py","phase3/score.py",
           "results/phase3/train/conv.safetensors","results/phase4/models.json",
           *["phase4/"+n+".py" for n in ("prepare","design","run","verify_models","score","stats")]]
    return {str(p):digest(p) for p in files}

def paired_move(b,head):
    sch=b.pipe.scheduler
    ss,refresh,corr=grid(b.ss,"move")
    sch.set_timesteps(len(ss)-1,device="cuda")
    sch.sigmas=torch.tensor(ss,dtype=sch.sigmas.dtype,device=sch.sigmas.device)
    sch.timesteps=sch.sigmas[:-1]*sch.config.num_train_timesteps
    z=b.z
    for i,t in enumerate(sch.timesteps):
        if i in refresh: carry=condition(b,z,t)
        v,raw=field(b,z,t,carry)
        if i==corr:
            assert i==5
            x=dict(z=z,v=v,pos=raw[1:],prev=prev,control=b.c[1:])
            adjusted=correct(head,x).to(z.dtype)
            # Two independent scheduler cursors at the last Euler update.
            plain=copy.copy(sch).step(v,t,z,return_dict=False)[0]
            corrected=sch.step(adjusted,t,z,return_dict=False)[0]
            return {"move":decode(b,plain),"move_conv":decode(b,corrected)}
        prev=v
        z=sch.step(v,t,z,return_dict=False)[0]
    raise RuntimeError("Missing final update")

def panels(rank,workers):
    requested=list(jobs())
    # Balance long trajectories independently of seed index, without changing input pairs.
    first=[x for x in requested if x[0]["ref30"]][rank::workers]
    rest=[x for x in requested if not x[0]["ref30"]][rank::workers]
    while first or rest:
        if first: yield first.pop(0)
        for _ in range(3):
            if rest: yield rest.pop(0)

def count_forwards(pipe,head):
    counters=[0,0,0]
    def hook(i):
        def increment(*_): counters[i]+=1
        return increment
    for i,module in enumerate([pipe.transformer,pipe.controlnet,head]):
        module.register_forward_pre_hook(hook(i))
    return counters

def warmup(pipe,head,cfg,counters,rank,tag):
    case,seed=list(previous_jobs("test",2))[rank]
    b=Block(pipe,cfg,case,seed)
    old=json.loads((Path("results/phase3/grid/trace")/f'{case["id"]}_{seed}.json').read_bytes())
    assert all(old[k]==v for k,v in b.hashes.items())
    counters[:]=[0,0,0]
    ims=paired_move(b,head)
    assert counters==[6,2,1]
    for a,im in ims.items():
        assert rgb_hash(im)==old["arms"][a]["rgb"]
    write_json(OUT/"preflight"/f"worker{rank}.json",dict(lock=tag,id=case["id"],seed=seed,
           torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),device=os.environ["CUDA_VISIBLE_DEVICES"],
           calls=counters.copy(),images={a:rgb_hash(v) for a,v in ims.items()}))
    print("Validated shared path against previous independent forwards",case["id"],seed,flush=True)

def validate_saved(c,s,tag):
    stem=f'{c["id"]}_{s}'
    trace=OUT/"trace"/(stem+".json")
    if not trace.exists():return False
    r=json.loads(trace.read_bytes())
    assert r["lock"]==tag and r["id"]==c["id"] and r["seed"]==s
    folder=RUNS/c["id"]/str(s)
    for a in arms(c):
        assert read_hash(folder/(a+".png"))==r["arms"][a]["rgb"]
        assert digest(folder/(a+".json"))==r["arms"][a]["metadata"]
    return True

def generate_group(b,head,counters,tag):
    case,seed=b.case,b.seed
    folder=RUNS/case["id"]/str(seed)
    folder.mkdir(parents=True,exist_ok=True)
    records,observed={},{}
    for operation in ["split","pair","full"]+(["full30"] if case["ref30"] else []):
        counters[:]=[0,0,0]
        if operation=="pair":
            ims=paired_move(b,head)
        elif operation=="full30":
            im,info=reference(b)
            assert info["image_hash"]==rgb_hash(im)
            ims={"full30":im}
        else:
            ims={operation:bench.generate(b,operation,{},None)}
        observed[operation]=counters.copy()
        assert counters==CALLS["move_conv" if operation=="pair" else operation]
        ss=b.pipe.scheduler.sigmas.tolist()
        for a,im in ims.items():
            assert im.size==(1024,1024) and im.mode=="RGB" and np.asarray(im).std()>1
            dump_arm(folder,b,a,im,*CALLS[a][:2],lock=tag,n_head=CALLS[a][2])
            records[a]=dict(calls=CALLS[a],rgb=rgb_hash(im),metadata=digest(folder/(a+".json")),sigmas=ss)
    assert list(records)==arms(case)
    write_json(OUT/"trace"/f'{case["id"]}_{seed}.json',
       dict(lock=tag,id=case["id"],seed=seed,arms=records,physical_calls=observed,**b.hashes))

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("action",choices=("lock","generate"))
    args=ap.parse_args()
    if args.action=="lock":
        if LOCK.exists(): raise FileExistsError(LOCK)
        assert len(list(jobs()))==400 and sum(len(arms(c)) for c,s in jobs())==1700
        write_json(LOCK,signature())
        print("Frozen",digest(LOCK))
        return
    assert json.loads(LOCK.read_bytes())==signature()
    tag=digest(LOCK)
    rank,workers=int(os.environ.get("RANK","0")),int(os.environ.get("WORKERS","1"))
    assert 0<=rank<workers<=4
    queue=[(c,s) for c,s in panels(rank,workers) if not validate_saved(c,s,tag)]
    if not queue: return
    cfg,_=load()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    pipe=model()
    head=load_head("conv","cuda")
    count=count_forwards(pipe,head)
    warmup(pipe,head,cfg,count,rank,tag)
    for n,(c,s) in enumerate(queue,1):
        start=time.monotonic()
        b=Block(pipe,cfg,c,s)
        generate_group(b,head,count,tag)
        del b
        print(datetime.now(timezone.utc).isoformat(),n,len(queue),c["id"],s,"ref" if c["ref30"] else "main",
              round(time.monotonic()-start,2),flush=True)
    print("Complete",rank,flush=True)

if __name__=="__main__":main()
