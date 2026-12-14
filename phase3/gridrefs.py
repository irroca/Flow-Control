"""Post-study reference runs on the same 64 inputs. Never modify the locked grid outputs."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
from unittest.mock import patch
import cv2
import torch
from phase2.design import load
from phase2.run import Block, model
from phase3 import bench
from phase3.collect import dump_arm, read_hash
from phase3.core import digest, OUT, ROOT, write_json, rgb_hash
from phase3.gridtest import jobs, LOCK, signature

PLAN = Path("configs/phase3_grid_refs.json")
STUDY = json.loads(PLAN.read_bytes())
FOLDER = OUT / STUDY["name"]

def tag():
    assert json.loads(LOCK.read_bytes()) == signature()
    return {str(p):digest(p) for p in (LOCK, PLAN, Path(__file__).relative_to(Path.cwd()),
            "phase3/bench.py", "phase3/score.py", "phase3/aggregate.py", STUDY["original_results"])}

@torch.inference_mode()
def generate():
    cfg, _ = load()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    ident = tag()
    pipe = model()
    counts = [0,0]
    def counting(i):
        def hook(*args):
            counts[i] += 1
        return hook
    for i, module in enumerate((pipe.transformer, pipe.controlnet)):
        module.register_forward_pre_hook(counting(i))
    for i,(case,seed) in enumerate(jobs("test",2)):
        if i % int(os.environ["WORKERS"]) != int(os.environ["RANK"]):
            continue
        name = case["id"]
        path = Path(name)/str(seed)
        dest = ROOT/STUDY["name"]/path
        dest.mkdir(exist_ok=True,parents=True)
        previous = ROOT/"grid"/path
        tracefile = Path("trace")/f"{name}_{seed}.json"
        log = FOLDER/tracefile
        if log.exists():
            old = json.loads(log.read_bytes())
            assert old["tag"] == ident
            for a in STUDY["arms"]:
                assert read_hash(dest/(a+".png")) == old["arms"][a]["rgb"]
                assert digest(dest/(a+".json")) == old["arms"][a]["metadata"]
            continue
        trace = json.loads((OUT/"grid"/tracefile).read_bytes())
        b = Block(pipe,cfg,case,seed)
        assert trace["lock"] == digest(LOCK) and trace["id"] == name and trace["seed"] == seed
        assert all(trace[k] == v for k,v in b.hashes.items())
        arms = {}
        for a in STUDY["arms"]:
            if a in STUDY["reuse"]:
                rgb = read_hash(previous/(a+".png"))
                assert rgb == trace["arms"][a]["rgb"]
                for ext in (".json", ".png"):
                    shutil.copyfile(previous/(a+ext), dest/(a+ext))
                calls = trace["arms"][a]["calls"]
            else:
                assert a in ("full","hold")
                counts[:] = [0,0]
                im = bench.generate(b,a,{},None)
                assert counts == [6,6 if a == "full" else 2]
                calls = counts + [0]
                rgb = rgb_hash(im)
                dump_arm(dest,b,a,im,*counts,tag=ident)
            arms[a] = dict(calls=calls,rgb=rgb,metadata=digest(dest/(a+".json")))
        write_json(log,dict(tag=ident,id=name,seed=seed,arms=arms,**b.hashes))
        print(i,name,seed,"ok",flush=True)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("generate","score"))
    if ap.parse_args().action == "generate":
        generate()
    else:
        from phase3 import score
        assert len(list((FOLDER/"trace").glob("*.json"))) == 64
        with patch.object(score,"jobs",jobs), patch.object(sys,"argv",["gridrefs","--plan",str(PLAN)]):
            score.main()

if __name__ == "__main__":
    main()
