"""Paired rollout. Only the prefix before any intervention is shared across arms."""
import argparse, json, os
from pathlib import Path
import cv2
import torch
from phase2.run import Block, model
from phase3.collect import prefix, finish, dump_arm, version, read_hash
from phase3.core import OUT, ROOT, CACHE, average, digest, write_json
from phase3.data import jobs, load
from phase3.learner import TRAIN, correct, load_head

def run_identity(cfg,plan):
    tag=version(cfg)
    files=[__file__,"phase3/learner.py","phase3/score.py","phase3/aggregate.py"]
    for a in plan["arms"]:
        if a in ("hold","split","held4"): continue
        path=TRAIN/(a+".json")
        meta=json.loads(path.read_bytes())
        assert meta["version"]==tag and meta["code"]["phase3/learner.py"]==digest("phase3/learner.py")
        files.extend((path,path.with_suffix(".safetensors")))
    return dict(version=tag,plan=plan,code={Path(p).name:digest(p) for p in files})

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--plan",type=Path,required=True)
    plan=json.loads(p.parse_args().plan.read_bytes())
    cfg,_=load()
    assert plan["split"] in ("val","test") and "held4" in plan["arms"]
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    tag=run_identity(cfg,plan)
    if plan["split"]=="test":
        lock=json.loads(Path("configs/phase3_test.lock.json").read_bytes())
        assert lock["inference"]==tag and digest("docs/phase3-protocol.md")==lock["protocol_sha256"]
    heads={a:load_head(a,"cuda") for a in plan["arms"] if a not in ("hold","split","held4")}
    pipe=None
    for i,(c,seed) in enumerate(jobs(plan["split"],plan["replicas"])):
        if i%int(os.getenv("WORKERS","1"))!=int(os.getenv("RANK","0")): continue
        dest=ROOT/plan["name"]/c["id"]/str(seed)
        dest.mkdir(parents=True,exist_ok=True)
        log=OUT/plan["name"]/"trace"/f'{c["id"]}_{seed}.json'
        if log.exists():
            old=json.loads(log.read_bytes())
            assert old["tag"]==tag and old["id"]==c["id"] and old["seed"]==seed
            for a in plan["arms"]:
                assert read_hash(dest/(a+".png"))==old["outputs"][a]["image_hash"]
                assert digest(dest/(a+".json"))==old["outputs"][a]["record_hash"]
            continue
        if pipe is None: pipe=model()
        b=Block(pipe,cfg,c,seed)
        x,carry=prefix(b)
        velocities={a:correct(head,x) for a,head in heads.items()}
        # Compute the more expensive ceiling independently. No target enters a head.
        target=average(b,x["z"],4,x["v"],carry,parts=4)
        if c["split"]=="val":
            from safetensors.torch import load_file
            cached=load_file(str(CACHE/"val"/c["id"]/"step.safetensors"))
            for k,v in {**x,"held4":target}.items():
                assert torch.equal(cached[k],v.float().cpu()),(k,c["id"])
        velocities.update(hold=x["v"],split=x["v"],held4=target)
        records={}
        for a in plan["arms"]:
            v=velocities[a]
            assert torch.isfinite(v).all()
            im=finish(b,x["z"],v,carry,split=a=="split")
            cost=9 if a=="held4" else 6
            dump_arm(dest,b,a,im,cost,2,tag=tag)
            meta=dest/(a+".json")
            row=json.loads(meta.read_bytes())
            # split has a different interval, so a matched-step error is undefined.
            err=None if a=="split" else (v.float()-target).square().mean().item()
            records[a]=dict(image_hash=row["image_hash"],record_hash=digest(meta),velocity_mse=err)
        write_json(log,dict(tag=tag,id=c["id"],seed=seed,**b.hashes,outputs=records))
        print(i,c["id"],seed,"ok",flush=True)
        del b,x,carry,target,velocities

if __name__=="__main__": main()

