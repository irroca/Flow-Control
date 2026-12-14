"""Descriptive joint changes and 30-step paired references. Never changes the primary decision."""
import csv
from pathlib import Path
import numpy as np
from phase2.design import load
from phase2.analyze import stats
from scripts.summarize import save

OUT = Path("results/phase2")


def read(name):
    with (OUT / name).open(newline="") as f:
        return list(csv.DictReader(f))


def joint(cases):
    data = [r for r in read("per_image.csv") if r["split"] == "test"]
    assert len(data) == 304 and {r["id"] for r in data} == {c["id"] for c in cases if c["split"] == "test"}
    for contrast in ("front-back_eq", "front-back", "hold-full", "hold-spread"):
        for group in ("all", "low", "mid", "high"):
            selected = [r for r in data if group=="all" or r["density_group"]==group]
            x,y = np.array([[float(r[contrast+"_"+m]) for m in ("net_f1","siglip")] for r in selected]).T
            assert np.isfinite([x,y]).all()
            yield dict(contrast=contrast, group=group, n=len(x), both_positive=((x>0)&(y>0)).sum(),
                       structure_only=((x>0)&(y<=0)).sum(), text_only=((x<=0)&(y>0)).sum(),
                       neither_positive=((x<=0)&(y<=0)).sum(), structure_ties=(x==0).sum(), text_ties=(y==0).sum())


def anchor(cfg, cases):
    ids = [c["id"] for c in cases if c["split"] == "dev"]
    tab = read("tail/rows.csv")
    rows = {(r["id"],r["arm"]): r for r in tab}
    assert len(tab) == len(rows) == 9*len(ids) == 144
    keys = ("net_f1","net_512","siglip","hf_share","fine","middle","coarse")
    idx = np.random.default_rng(cfg["bootstrap_seed"]).integers(len(ids),size=(cfg["bootstrap_reps"],len(ids)))
    for arm in ("front","front_split","hold","hold_split","full","full_split","off","off_split"):
        d = np.array([[float(rows[i,arm][k])-float(rows[i,"full30"][k]) for k in keys] for i in ids])
        assert np.isfinite(d).all()
        lo,hi = stats(d,idx)
        for j,k in enumerate(keys):
            yield dict(contrast=arm+"-full30", metric=k, n=len(ids), delta=d[:,j].mean(), low=lo[j], high=hi[j],
                       positive=(d[:,j]>0).sum(), zero=(d[:,j]==0).sum(), negative=(d[:,j]<0).sum())


if __name__ == "__main__":
    cfg,cases = load()
    save(OUT/"joint.csv", list(joint(cases)))
    save(OUT/"tail/reference.csv", list(anchor(cfg,cases)))
