"""Cross-check call counts, image identity, schedule and primary contrasts of the second test."""
import csv,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from phase3 import aggregate as agg
from phase3.gridtest import jobs,STUDY,LOCK,signature
from phase3.core import digest,OUT,write_json
from scripts.summarize import save
from scripts.grids import default_grid
from phase3.relocate import grid
from phase3.data import load

def scores(path):
    with path.open() as f: return list(csv.DictReader(f))

def summary(photos,paired,rows):
    a,b="move_conv","split"
    ref={r["metric"]:r for r in paired if r["arm_a"]==a and r["arm_b"]==b}
    results={(r["id"],r["arm"]):r for r in photos}
    ids=[r["id"] for r in photos if r["arm"]==a]
    assert len(ids)==len(set(ids))==32
    single={(r["id"],int(r["seed"]),r["arm"]):r for r in rows}
    groups=list(jobs("test",2))
    extra=[]
    metrics=agg.PRIMARY
    per_replica={}
    for k in metrics:
        v=np.array([float(single[c["id"],s,a][k])-float(single[c["id"],s,b][k]) for c,s in groups]).reshape(32,2)
        per_replica[k]=v
        d=np.array([results[i,a][k]-results[i,b][k] for i in ids])
        np.testing.assert_allclose(v.mean(axis=1),d,rtol=0,atol=1e-12)
        for i,c in enumerate(ids):
            extra.append(dict(id=c,metric=k,delta=d[i],rep0=v[i,0],rep1=v[i,1]))
        leave=(d.sum()-d)/31
        ref[k]=dict(ref[k],median=float(np.median(d)),leave_one=[leave.min(),leave.max()],
                    replicas=v.mean(0).tolist(),both_win=int((v.min(1)>0).sum()),
                    both_lose=int((v.max(1)<0).sum()),sign_flip=int(((v[:,0]*v[:,1])<0).sum()))
    ave=np.array([[results[i,a][k]-results[i,b][k] for k in metrics] for i in ids])
    x,y=ave[:,0]>0,ave[:,1]>0
    lo=ref["net_512"]["low"]
    text=ref["siglip"]["low"]
    order=np.argsort(ave[:,0],kind="stable")
    # Descriptive after-the-fact sensitivity check. The decision still uses photo means.
    simultaneous=(per_replica["net_512"]>0)&(per_replica["siglip"]>0)
    sensitivity=dict(per_replica=simultaneous.sum(axis=0).tolist(),
                     both_replicas=int(simultaneous.all(axis=1).sum()),
                     either_replica=int(simultaneous.any(axis=1).sum()),
                     neither_metric_improved=[i for i,win in zip(ids,x|y) if not win])
    return dict(lock=digest(LOCK),verified_rows=len(rows),primary=ref,posthoc_joint=sensitivity,
                joint=dict(both=int(sum(x&y)),structure_only=int(sum(x&~y)),text_only=int(sum(~x&y)),neither=int(sum(~x&~y))),
                selected=[ids[order[i]] for i in (0,15,31)],structure_and_text_preserved=bool(lo>0 and text>-.005),
                dual_improvement=bool(lo>0 and text>0)),extra

def main():
    assert json.loads(LOCK.read_bytes())==signature()
    folder=OUT/"grid"
    rows=scores(folder/"rows.csv")
    assert len(rows)==256
    with patch.object(agg,"jobs",jobs):
        means,paired,photos=agg.aggregate(rows,STUDY)
    prior=load()[1]+json.loads(Path("data/phase2/cases.json").read_bytes())
    new=[c for c,s in list(jobs("test",2))[::2]]
    for k in ("id","prompt","rgb_sha256"): assert len(set(c[k] for c in prior+new))==440
    assert len(list((folder/"trace").glob("*.json")))==len(list((folder/"sheets").glob("*.jpg")))==64
    ss=default_grid(6)
    schedules={"split":ss[:-2]+[ss[-3]/2,0.],"conv":ss}
    schedules["move"]=schedules["move_conv"]=grid(ss,"move")[0]
    for r in rows:
        key=r["id"]+"_"+r["seed"]
        assert (folder/"sheets"/(key+".jpg")).exists()
        trace=json.loads((folder/"trace"/(key+".json")).read_bytes())
        assert trace["lock"]==digest(LOCK) and trace["id"]==r["id"] and trace["seed"]==int(r["seed"])
        assert all(r[k]==trace[k] for k in agg.HASHES)
        a=r["arm"]
        x=trace["arms"][a]
        assert x["rgb"]==r["image_hash"] and x["calls"]==[6,2,int(a in ("conv","move_conv"))]
        assert (int(r["n_dit"]),int(r["n_control"]))==(6,2)
        np.testing.assert_allclose(x["sigmas"],schedules[a],atol=2e-7,rtol=0)
    for k in agg.HASHES: assert len({r[k] for r in rows})==(64 if k in agg.HASHES[:2] else 32)
    result,extra=summary(photos,paired,rows)
    for name,data in (("means",means),("paired",paired),("per_image",photos),("by_seed",extra)):
        save(folder/(name+".csv"),data)
    write_json(folder/"decision.json",result)
    print(json.dumps(result,indent=2))

if __name__=="__main__": main()

