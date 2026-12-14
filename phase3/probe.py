"""Local endpoint discrepancy on the exact six-step hold trajectory, development only."""
import os, json
import torch
import cv2
from torch.nn.functional import cosine_similarity
from phase2.run import Block, model, rms
from phase2.design import load, seed_for, fingerprint
from phase3.core import (OUT, REFRESH, condition, field, average, decode, rgb_hash, write_json, digest)
from pathlib import Path

def angle(a,b):
    return cosine_similarity(a.flatten(), b.flatten(), dim=0)

def layer_change(r,s):
    a,b=r.float(),s.float()
    return torch.stack((angle(a,b),rms(a-b)/rms(a).clamp_min(1e-8)))

def probe(b):
    sch=b.pipe.scheduler
    z=b.z
    rows=[]
    for i,t in enumerate(sch.timesteps):
        h=b.ss[i]-b.ss[i+1]
        fresh=condition(b,z,t)
        if i in REFRESH: carry=fresh
        f,_=field(b,z,t,fresh)
        s=f if i in REFRESH else field(b,z,t,carry)[0]
        o,_=field(b,z,t,None)
        f2=average(b,z,i,f,fresh=True)
        s2=average(b,z,i,s,carry)
        o2=average(b,z,i,o)
        cache=h*(s.float()-f.float())
        solver=h*(f.float()-f2)
        total=h*(s.float()-f2)
        torch.testing.assert_close(total,cache+solver,rtol=1e-4,atol=2e-6)
        if i in REFRESH: assert torch.equal(f,s)
        record=dict(step=i+1,h=h,cache=rms(cache).item(),full=rms(solver).item(),
            hold=rms(h*(s.float()-s2)).item(),off=rms(h*(o.float()-o2)).item(),
            joint=rms(total).item(),cos=angle(cache,solver).item() if i not in REFRESH else None,
            layers=torch.stack([layer_change(a,c) for a,c in zip(fresh,carry,strict=True)]).tolist())
        if i in (4,5):
            f4=average(b,z,i,f,fresh=True,parts=4)
            record.update(refinement=rms(h*(f2-f4)).item(),direction=angle(solver,h*(f2-f4)).item())
        rows.append(record)
        z=sch.step(s,t,z,return_dict=False)[0]
    return rows,decode(b,z)

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    cfg,cases=load()
    version=[fingerprint(cfg),digest(__file__),digest("phase3/core.py")]
    pipe=model()
    for i,c in enumerate(cases):
        if c['split']!='dev' or i%int(os.environ["WORKERS"])!=int(os.environ["RANK"]): continue
        seed=seed_for(cfg,i)
        path=OUT/"probe"/(c["id"]+".json")
        if path.is_file():
            assert json.loads(path.read_bytes())["version"]==version
            continue
        old=json.loads((Path("runs/phase2")/c["id"]/str(seed)/"hold.json").read_bytes())
        assert old["experiment"]==version[0]
        b=Block(pipe,cfg,c,seed)
        assert all(old[k]==v for k,v in b.hashes.items())
        rows,im=probe(b)
        assert rgb_hash(im)==old["image_hash"]
        write_json(path,dict(id=c["id"],seed=seed,version=version,matched_rgb=rgb_hash(im),rows=rows))
        print(i,c["id"],[(round(r["cache"],4),round(r["full"],4)) for r in rows],flush=True)

if __name__=="__main__": main()
