"""The same 200 photographs, seed pairs and fixed 50-photo reference panel for all stages."""
import json
from pathlib import Path
PATH=Path("data/phase4/cases.json")
RUNS=Path("runs/phase4")
OUT=Path("results/phase4")
LOCK=Path("configs/phase4.lock.json")
SEED=110721
BASE=["split","move","move_conv","full"]
CALLS={"split":[6,2,0],"move":[6,2,0],"move_conv":[6,2,1],"full":[6,6,0],"full30":[30,30,0]}

def arms(case):
    return BASE+(["full30"] if case["ref30"] else [])

def cases():
    items=json.loads(PATH.read_bytes())
    assert len(items)==200 and all(c["split"]=="test" and c["ref30"]==(i%4==0) for i,c in enumerate(items))
    assert all(len({c[k] for c in items})==200 for k in ("id","prompt","rgb_sha256","rank"))
    return items

def jobs():
    for i,c in enumerate(cases()):
        for j in range(2):
            yield c,SEED+i+1000*j

if __name__=="__main__":
    import torch
    from phase2.intervene import encode
    from phase2.design import load
    from phase2.encode import read
    torch.set_num_threads(2)
    encode([(c,s,c["prompt"]) for c,s in list(jobs())[::2]])
    read(load()[0]["negative"],"cpu")
    print("All text embeddings verified.")
