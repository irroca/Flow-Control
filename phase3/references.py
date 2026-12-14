"""Independent six- and thirty-step full-control references for each locked test block."""
import json,os
from pathlib import Path
import torch,cv2
from phase2.run import Block,model
from phase2.tail import reference
from phase3.data import jobs,load
from phase3.core import OUT,ROOT,digest,write_json
from phase3.infer import run_identity
from phase3.collect import dump_arm,read_hash

LOCK=Path("configs/phase3_test.lock.json")

def identity():
    cfg,_=load()
    plan=json.loads(Path("configs/phase3_test.json").read_bytes())
    score=json.loads(Path("configs/phase3_all.json").read_bytes())
    assert score==dict(plan,arms=plan["arms"]+["full","full30"])
    return dict(protocol_sha256=digest("docs/phase3-protocol.md"),inference=run_identity(cfg,plan),
                references=digest(__file__),tail=digest("phase2/tail.py"),score=score)

@torch.inference_mode()
def main():
    lock=json.loads(LOCK.read_bytes())
    assert lock==identity()
    cfg,_=load()
    plan=lock["score"]
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    pipe=None
    key=digest(LOCK)
    for i,(case,seed) in enumerate(jobs(plan["split"],plan["replicas"])):
        if i%int(os.getenv("WORKERS","1"))!=int(os.getenv("RANK","0")): continue
        dest=ROOT/plan["name"]/case["id"]/str(seed)
        dest.mkdir(parents=True,exist_ok=True)
        log=OUT/plan["name"]/"refs"/f'{case["id"]}_{seed}.json'
        if log.exists():
            old=json.loads(log.read_bytes())
            assert old["lock"]==key
            for arm in ("full","full30"):
                assert read_hash(dest/(arm+".png"))==old["outputs"][arm]["image_hash"]
                assert digest(dest/(arm+".json"))==old["outputs"][arm]["record_hash"]
            continue
        if pipe is None: pipe=model()
        b=Block(pipe,cfg,case,seed)
        outputs={}
        for arm,n in (("full",6),("full30",30)):
            if n==6:
                im,stats=b.infer("full")
                assert stats["computed_control"]==stats["computed_dit"]==6
                b.tensors.clear()
            else:
                im,stats=reference(b)
            dump_arm(dest,b,arm,im,n,n,lock=key)
            outputs[arm]=dict(image_hash=stats["image_hash"],record_hash=digest(dest/(arm+".json")))
        write_json(log,dict(lock=key,id=case["id"],seed=seed,**b.hashes,outputs=outputs))
        print(i,case["id"],seed,"ok",flush=True)
        del b

if __name__=="__main__": main()

