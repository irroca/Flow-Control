"""Descriptive sensitivity and matched-position diagnostics. No model selection."""
import csv,json
from pathlib import Path
import numpy as np
from scripts.summarize import save
from phase3.aggregate import aggregate
from phase3.data import jobs

ROOT=Path("results/phase3")
KEYS=("net_512","siglip","net_f1")

def read(p):
    with p.open() as f: return list(csv.DictReader(f))

def robustness():
    folder=ROOT/"test"
    rows=read(folder/"rows.csv")
    scores={(r["id"],int(r["seed"]),r["arm"]):r for r in rows}
    pairs=list(jobs("test",2))
    def values(arm,k):
        return np.array([float(scores[c["id"],s,arm][k]) for c,s in pairs]).reshape(32,2)
    summary=[]
    counts=[]
    for k in KEYS:
        d=values("conv",k)-values("split",k)
        m=d.mean(1)
        teacher=values("held4",k)-values("split",k)
        reference=values("full30",k)-values("split",k)
        summary.append(dict(metric=k,mean=m.mean(),median=np.median(m),win_avg=m[m>0].mean(),
          loss_avg=m[m<0].mean(),both_win=int((d.min(1)>0).sum()),both_lose=int((d.max(1)<0).sum()),
          flip=int(((d[:,0]*d[:,1])<0).sum()),trimmed_3_each_side=np.sort(m)[3:-3].mean(),
          mean_less_top3=np.sort(m)[:-3].mean(),teacher_delta=teacher.mean(),reference_delta=reference.mean(),
          student_over_teacher=m.mean()/teacher.mean(),teacher_over_reference=teacher.mean()/reference.mean()))
        for i,(c,_) in enumerate(pairs[::2]):
            counts.append(dict(id=c["id"],metric=k,rep0=d[i,0],rep1=d[i,1],avg=m[i],
                teacher_delta=teacher[i].mean(),full30_delta=reference[i].mean()))
    save(folder/"sensitivity.csv",summary)
    save(folder/"by_seed.csv",counts)
    print(*summary,sep="\n")

def positions():
    plan=json.loads(Path("configs/phase3_positions.json").read_bytes())
    assert plan["split"]=="dev"
    folder=ROOT/"positions"
    rows=read(folder/"rows.csv")
    means,pairs,photos=aggregate(rows,plan)
    old={(r["id"],r["arm"]):r for r in read(ROOT/"oracle/rows.csv")}
    stats={(r["id"],r["arm"]):r for r in photos}
    ids=[r["id"] for r in photos if r["arm"]=="hold"]
    assert len(ids)==16 and len(rows)==144
    for r in rows:
        t=json.loads((folder/"trace"/(r["id"]+".json")).read_bytes())
        assert t["rgb"][r["arm"]]==r["image_hash"]
        if r["arm"] in ("hold","step5","full30"):
            a="held4" if r["arm"]=="step5" else r["arm"]
            assert r["image_hash"]==old[r["id"],a]["image_hash"]
    summary=[]
    for k in KEYS:
        score=np.array([[stats[c,"step"+str(j)][k] for j in range(1,7)] for c in ids])
        for arm in plan["arms"][1:]:
            rec=next(r for r in pairs if (r["arm_a"],r["arm_b"],r["metric"])==(arm,"hold",k))
            best=int((score[:,int(arm[-1])-1]==score.max(1)).sum()) if arm.startswith("step") else ""
            summary.append(dict(arm=arm,metric=k,mean_delta=rec["delta"],low=rec["low"],high=rec["high"],
                                wins=rec["wins"],best_of_six_including_ties=best))
    save(folder/"matched.csv",summary)
    for r in summary:
        if r["metric"]!="net_f1": print(r)

if __name__=="__main__":
    robustness()
    positions()

