"""Exploratory, development-only. Same additional three DiT evaluations at each single position."""
import os,json,shutil
from pathlib import Path
import torch,cv2
from phase2.design import load,seed_for
from phase2.run import model,Block
from phase3.core import REFRESH, ROOT, OUT, condition,field,average,decode,rgb_hash,digest,write_json
from phase3.collect import dump_arm,read_hash,version

PLAN=Path("configs/phase3_positions.json")

def generate(b,refine):
    sch=b.pipe.scheduler
    sch.set_timesteps(6,device="cuda")
    z=b.z
    for i,t in enumerate(sch.timesteps):
        if i in REFRESH: carry=condition(b,z,t)
        v=field(b,z,t,carry)[0]
        if i+1 in refine:
            v=average(b,z,i,v,carry,parts=4).to(z.dtype)
        z=sch.step(v,t,z,return_dict=False)[0]
    return decode(b,z)

@torch.inference_mode()
def main():
    cfg,cases=load()
    plan=json.loads(PLAN.read_bytes())
    assert plan["split"]=="dev" and plan["replicas"]==1
    pipe=model()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    tag=[*version(cfg),digest(__file__),digest(PLAN)]
    for i,c in enumerate(cases):
        if c["split"]!="dev" or i%int(os.environ["WORKERS"])!=int(os.environ["RANK"]): continue
        seed=seed_for(cfg,i)
        dest=ROOT/plan["name"]/c["id"]/str(seed)
        ref=ROOT/"oracle"/c["id"]/str(seed)
        dest.mkdir(parents=True,exist_ok=True)
        log=OUT/plan["name"]/"trace"/(c["id"]+".json")
        if log.exists():
            rec=json.loads(log.read_bytes())
            assert rec["tag"]==tag and all(read_hash(dest/(a+".png"))==rec["rgb"][a] for a in plan["arms"])
            continue
        b=Block(pipe,cfg,c,seed)
        calls=[0,0]
        def counter(k):
            def record(*unused): calls[k]+=1
            return record
        hooks=[pipe.transformer.register_forward_pre_hook(counter(0)),pipe.controlnet.register_forward_pre_hook(counter(1))]
        hashes={}
        for a in plan["arms"]:
            if a=="full30":
                old=json.loads((ref/"full30.json").read_bytes())
                assert all(old[k]==v for k,v in b.hashes.items()) and old["image_hash"]==read_hash(ref/"full30.png")
                for ext in ["json","png"]: shutil.copyfile(ref/("full30."+ext),dest/("full30."+ext))
                hashes[a]=old["image_hash"]
                continue
            refine=() if a=="hold" else tuple(range(1,7)) if a=="all4" else (int(a[-1]),)
            calls[:]=[0,0]
            im=generate(b,refine)
            assert calls==[6+3*len(refine),2]
            hashes[a]=rgb_hash(im)
            if a in ("hold","step5"):
                name="hold" if a=="hold" else "held4"
                assert hashes[a]==read_hash(ref/(name+".png"))
            dump_arm(dest,b,a,im,*calls,version=tag)
        for h in hooks: h.remove()
        write_json(log,dict(id=c["id"],seed=seed,tag=tag,rgb=hashes,**b.hashes))
        print(i,c["id"],"ok",flush=True)

if __name__=="__main__": main()

