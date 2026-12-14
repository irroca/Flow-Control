"""Post-test development pilot. Move the last tiny interval's evaluation into interval one."""
import os,json,shutil
from pathlib import Path
import cv2,torch
from phase2.design import load,seed_for
from phase2.run import Block,model
from phase3.core import OUT,ROOT,digest,field,condition,decode,rgb_hash,write_json
from phase3.collect import dump_arm,read_hash,version
from phase3.learner import TRAIN,load_head,correct

PLAN=Path("configs/phase3_relocate.json")

def grid(ss,arm):
    if arm not in ("hold","conv","merged","first2","move","move_conv"): raise ValueError(arm)
    early=arm in ("move","move_conv","first2")
    remove=arm in ("merged","move","move_conv")
    s=list(ss)
    if remove: s.pop(-2)
    if early: s.insert(1,(ss[0]+ss[1])/2)
    return s,(0,3+int(early)),4+int(early)

def sample(b,arm,head):
    sch=b.pipe.scheduler
    ss,refresh,corr=grid(b.ss,arm)
    sch.set_timesteps(len(ss)-1,device="cuda")
    # Keep sigmas on the scheduler device, matching its FP32 CUDA arithmetic.
    sch.sigmas=torch.tensor(ss,dtype=sch.sigmas.dtype,device=sch.sigmas.device)
    sch.timesteps=sch.sigmas[:-1]*sch.config.num_train_timesteps
    z=b.z
    for i,t in enumerate(sch.timesteps):
        if i in refresh: carry=condition(b,z,t)
        v,raw=field(b,z,t,carry)
        if i==corr and arm in ("conv","move_conv"):
            x=dict(z=z,v=v,pos=raw[1:],prev=prev,control=b.c[1:])
            v=correct(head,x).to(z.dtype)
        prev=v
        z=sch.step(v,t,z,return_dict=False)[0]
    return decode(b,z),dict(sigmas=ss,refresh=refresh)

@torch.inference_mode()
def main():
    plan=json.loads(PLAN.read_bytes())
    assert plan["split"]=="dev" and plan["replicas"]==1
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    cfg,cases=load()
    tag=[*version(cfg),digest(__file__),digest(PLAN),digest(TRAIN/"conv.safetensors"),digest("phase3/learner.py")]
    head=load_head("conv","cuda")
    pipe=model()
    calls=[0,0,0]
    def counter(k):
        def record(*unused): calls[k]+=1
        return record
    for j,module in enumerate((pipe.transformer,pipe.controlnet,head)):
        module.register_forward_pre_hook(counter(j))
    for i,c in enumerate(cases):
        if c["split"]!="dev" or i%int(os.environ["WORKERS"])!=int(os.environ["RANK"]): continue
        seed=seed_for(cfg,i)
        dest=ROOT/plan["name"]/c["id"]/str(seed)
        ref=ROOT/"oracle"/c["id"]/str(seed)
        log=OUT/plan["name"]/"trace"/(c["id"]+".json")
        dest.mkdir(parents=True,exist_ok=True)
        if log.exists():
            r=json.loads(log.read_bytes())
            assert r["tag"]==tag and all(read_hash(dest/(a+".png"))==r["rgb"][a] for a in plan["arms"])
            continue
        b=Block(pipe,cfg,c,seed)
        images,records={},{}
        for arm in plan["arms"]:
            if arm in ("split","full30"):
                old=json.loads((ref/(arm+".json")).read_bytes())
                assert all(old[k]==v for k,v in b.hashes.items()) and old["image_hash"]==read_hash(ref/(arm+".png"))
                for ext in [".json",".png"]: shutil.copyfile(ref/(arm+ext),dest/(arm+ext))
                images[arm]=old["image_hash"]
                continue
            calls[:]=[0,0,0]
            im,extra=sample(b,arm,head)
            assert calls==[len(extra["sigmas"])-1,2,int(arm in ("conv","move_conv"))]
            images[arm]=rgb_hash(im)
            if arm=="hold": assert images[arm]==read_hash(ref/"hold.png")
            records[arm]=dict(calls=calls.copy(),**extra)
            dump_arm(dest,b,arm,im,*calls[:2],tag=tag,**extra)
        write_json(log,dict(id=c["id"],seed=seed,tag=tag,rgb=images,schedules=records,**b.hashes))
        print(i,c["id"],"ok",flush=True)

if __name__=="__main__": main()

