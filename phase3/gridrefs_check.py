"""Offline, post-hoc contrasts to distinguish the effect of grid choice and correction."""
import csv
import json
from unittest.mock import patch
import numpy as np
from phase3 import aggregate as agg
from phase3.core import OUT, write_json
from phase3.gridrefs import STUDY, FOLDER, jobs, tag
from scripts.summarize import save

def table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def contrast(photos, ids):
    values = {(r["id"],r["arm"]): np.array([r[k] for k in agg.PRIMARY]) for r in photos}
    def scores(arm):
        return np.stack([values[i,arm] for i in ids])
    old = scores("conv") - scores("hold")
    new = scores("move_conv") - scores("move")
    d = new - old
    n = len(ids)
    idx = np.random.default_rng(agg.SEED).integers(n,size=(agg.REPS,n))
    lo,hi = np.percentile(d[idx].mean(axis=1),[2.5,97.5],axis=0)
    summary = [dict(metric=m, original_grid_gain=old[:,k].mean(), relocated_grid_gain=new[:,k].mean(),
                    difference=d[:,k].mean(),low=lo[k],high=hi[k],positive=int((d[:,k]>0).sum()),n=n)
               for k,m in enumerate(agg.PRIMARY)]
    return summary

def main():
    ident = tag()
    raw = table(FOLDER/"rows.csv")
    old = table(OUT/"grid/rows.csv")
    assert len(raw) == len(old) == 256
    def key(r):
        return r["id"], int(r["seed"]), r["arm"]
    original = {key(r):r for r in old}
    current = {key(r):r for r in raw}
    assert len(original) == len(current) == 256
    batch = list(jobs("test",2))
    assert len(list((FOLDER/"trace").glob("*.json"))) == len(batch) == 64
    max_change = 0.
    for case,seed in batch:
        name = case["id"]
        base = original[name,seed,"move_conv"]
        path = f"{name}_{seed}"
        trace = json.loads((FOLDER/"trace"/(path+".json")).read_bytes())
        assert trace["id"] == name and trace["seed"] == seed and trace["tag"] == ident
        assert (FOLDER/"sheets"/(path+".jpg")).exists()
        for a in STUDY["arms"]:
            r = current[name,seed,a]
            assert all(r[k] == base[k] == trace[k] for k in agg.HASHES)
            assert trace["arms"][a]["rgb"] == r["image_hash"]
            assert trace["arms"][a]["calls"] == [6,6 if a=="full" else 2,int(a=="move_conv")]
            assert [int(r[k]) for k in ("n_dit","n_control")] == trace["arms"][a]["calls"][:2]
            if a in STUDY["reuse"]:
                ref = original[key(r)]
                assert ref["image_hash"] == r["image_hash"]
                for k in agg.METRICS:
                    delta = abs(float(ref[k])-float(r[k]))
                    assert delta <= (1e-6 if k=="siglip" else 0), (name,seed,a,k,delta)
                    max_change = max(max_change,delta)
    env = json.loads((OUT/"bench/grid/environment.json").read_bytes())
    assert env["status"]=="complete" and env["warmup"]["full"]["image_hash"] == current[env["case"],env["seed"],"full"]["image_hash"]
    new = [r for r in raw if r["arm"] not in STUDY["reuse"]]
    all_arms = ["full","hold","split","conv","move","move_conv"]
    with patch.object(agg,"jobs",jobs):
        means,paired,photos = agg.aggregate(old+new,dict(STUDY,arms=all_arms))
    ids = [c["id"] for c,s in batch[::2]]
    interaction = contrast(photos,ids)
    for file,rows in (("means",means),("paired",paired),("per_image",photos),("interaction",interaction)):
        save(FOLDER/(file+".csv"),rows)
    primary = [r for r in paired if r["arm_a"]=="move_conv" and r["arm_b"]=="full"]
    f = {(r["id"],r["arm"]):r for r in photos}
    wins = np.array([[f[i,"move_conv"][k]>f[i,"full"][k] for k in agg.PRIMARY] for i in ids])
    record = dict(exploratory=True, new_images=len(new), repeated_images=len(raw)-len(new),
                  combined_scores=len(old+new), max_repeat_difference=max_change,
                  compared_to_full=primary, both_vs_full=int(wins[:,:2].all(1).sum()),
                  interaction=interaction, timing_full_matches=True)
    write_json(FOLDER/"audit.json",record)
    print(json.dumps(record,indent=2))

if __name__ == "__main__":
    main()
