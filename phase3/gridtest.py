"""Fresh test for a relocated time node, retaining the original locked score implementations."""
import argparse,json,os,sys
from pathlib import Path
from unittest.mock import patch
import cv2,torch
from phase2.design import load
from phase2.run import model,Block
from phase3.core import OUT,ROOT,write_json,digest,rgb_hash
from phase3.learner import load_head,TRAIN
from phase3.relocate import sample
from phase3.collect import prefix,finish,dump_arm,read_hash,version

PLAN=Path("configs/phase3_grid.json")
LOCK=PLAN.with_suffix(".lock.json")
STUDY=json.loads(PLAN.read_bytes())

def jobs(split,replicas=1):
    assert split=="test" and replicas==2
    assert digest(STUDY["manifest"])==STUDY["sha256"]
    data=json.loads(Path(STUDY["manifest"]).read_bytes())
    assert len(data)==32
    for i,c in enumerate(data):
        for j in range(replicas): yield c,STUDY["seed"]+i+j*1000

def signature():
    frozen=json.loads(Path("configs/phase3_test.lock.json").read_bytes())
    code=frozen["inference"]["code"]
    for name in ("score.py","aggregate.py","learner.py"):
        assert code[name]==digest("phase3/"+name)
    for suffix in (".json",".safetensors"):
        assert code["conv"+suffix]==digest(TRAIN/("conv"+suffix))
    assert version(load()[0])==frozen["inference"]["version"]
    return {str(p):digest(p) for p in [PLAN,"phase3/gridtest.py","phase3/relocate.py","phase3/newdata.py",
          "configs/phase3_test.lock.json","docs/phase3-grid-protocol.md",STUDY["manifest"]]}

@torch.inference_mode()
def generate():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    cfg,_=load()
    tag=digest(LOCK)
    pipe=model()
    head=load_head("conv","cuda")
    counts=[0,0,0]
    def hook(k):
        def count(*args): counts[k]+=1
        return count
    for i,module in enumerate([pipe.transformer,pipe.controlnet,head]):
        module.register_forward_pre_hook(hook(i))
    for i,(c,s) in enumerate(jobs("test",2)):
        if i%int(os.environ["WORKERS"])!=int(os.environ["RANK"]): continue
        dest=ROOT/"grid"/c["id"]/str(s)
        dest.mkdir(exist_ok=True,parents=True)
        log=OUT/"grid"/"trace"/f'{c["id"]}_{s}.json'
        if log.exists():
            r=json.loads(log.read_bytes())
            assert r["lock"]==tag and all(read_hash(dest/(a+".png"))==r["arms"][a]["rgb"] for a in STUDY["arms"])
            continue
        b=Block(pipe,cfg,c,s)
        rec={}
        for a in STUDY["arms"]:
            counts[:]=[0,0,0]
            if a=="split":
                pipe.scheduler.set_timesteps(6,device="cuda")
                x,carry=prefix(b)
                im=finish(b,x["z"],x["v"],carry,split=True)
                del carry,x
            else:
                im,_=sample(b,a,head)
            assert counts==[6,2,int(a in ("conv","move_conv"))]
            dump_arm(dest,b,a,im,6,2,lock=tag)
            rec[a]=dict(calls=counts.copy(),rgb=rgb_hash(im),sigmas=pipe.scheduler.sigmas.tolist())
        write_json(log,dict(id=c["id"],seed=s,lock=tag,arms=rec,**b.hashes))
        print(i,c["id"],s,"ok",flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["lock","generate","score","aggregate"])
    action=p.parse_args().action
    if action=="lock":
        if LOCK.exists(): raise FileExistsError(LOCK)
        write_json(LOCK,signature())
        return
    assert json.loads(LOCK.read_bytes())==signature()
    if action=="generate": return generate()
    from phase3 import aggregate,score
    module=score if action=="score" else aggregate
    # Supply only the new manifest and seeds through the same jobs(split, replicas) API.
    with patch.object(module,"jobs",jobs),patch.object(sys,"argv",["gridtest","--plan",str(PLAN)]):
        module.main()

if __name__=="__main__": main()

