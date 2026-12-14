"""Recompute paired estimates from CSV directly by indexing resamples, without the study aggregator."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path("results/phase4")
METRICS = ("net_512", "siglip", "net_f1")
METHODS = ("split", "move", "move_conv", "full", "full30")


def table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_numbers(actual, target):
    np.testing.assert_allclose(np.asarray(actual, dtype=float), np.asarray(target, dtype=float),
                               atol=2e-12, rtol=0, equal_nan=False)


def recheck(root=ROOT):
    cases = json.loads(Path("data/phase4/cases.json").read_bytes())
    report = json.loads((root / "decision.json").read_bytes())
    rows = table(root / "rows.csv")
    scores = {(r["id"], int(r["seed"]), r["arm"]): [float(r[k]) for k in METRICS] for r in rows}
    assert len(rows) == len(scores) == 1700
    answer = {}
    for prefix, count in [("", 200), ("ref_", 50)]:
        ids = [i for i in range(200) if not prefix or i % 4 == 0]
        assert len(ids) == count
        arms = METHODS if prefix else METHODS[:-1]
        values = {arm: np.array([[scores[cases[i]["id"], base + i, arm]
                                  for base in (110721, 111721)] for i in ids]) for arm in arms}
        means = {a: x.mean(1) for a, x in values.items()}
        published = table(root / (prefix + "means.csv"))
        assert len(published) == len(arms)
        for row in published:
            verify_numbers([row[k] for k in METRICS], means[row["arm"]].mean(0))
        boot = np.random.default_rng(971).integers(0, count, size=(20_000, count))
        paired = table(root / (prefix + "paired.csv"))
        assert len(paired) == len(arms) * (len(arms)-1) * len(METRICS)
        for row in paired:
            a, b, k = row["arm_a"], row["arm_b"], row["metric"]
            diffs = (means[a] - means[b])[:, METRICS.index(k)]
            lo, hi = np.quantile(diffs[boot].mean(axis=1), [.025, .975])
            verify_numbers([row["delta"], row["low"], row["high"]], [diffs.mean(), lo, hi])
            verify_numbers([row["wins"], row["losses"], row["ties"]], [(diffs>0).sum(), (diffs<0).sum(), (diffs==0).sum()])
        acc = {"n_photos": count, "verified_contrasts": len(paired)}
        chosen = "full30" if prefix else "split"
        d = means["move_conv"] - means[chosen]
        raw = values["move_conv"] - values[chosen]
        success = (raw[:, :, :2] > 0).all(axis=2)
        acc["joint_wins_by_seed"] = success.sum(0).tolist()
        acc["joint_wins_both_seeds"] = int(success.all(1).sum())
        acc["joint_wins_photo"] = int((d[:, :2] > 0).all(1).sum())
        acc["joint_losses_photo"] = int((d[:, :2] < 0).all(1).sum())
        acc["sign_table"] = {f"{a}/{b}": int(((np.sign(d[:,0])==a)&(np.sign(d[:,1])==b)).sum())
                            for a in (-1,0,1) for b in (-1,0,1)}
        acc["comparisons"] = {}
        for j,k in enumerate(METRICS):
            v = d[:,j]
            loo = (v.sum()-v)/(count-1)
            flip = int((raw[:,0,j] * raw[:,1,j] < 0).sum())
            acc["comparisons"][k] = dict(mean=float(v.mean()), median=float(np.median(v)),
                leave_one_out=[float(loo.min()),float(loo.max())],
                seed_means=raw[:,:,j].mean(0).tolist(), reversals=flip)
            if not prefix:
                assert flip == report["consistency"]["sign_reversals"][k]
                verify_numbers(report["primary"][k]["delta"], v.mean())
            else:
                den = (means["full30"]-means["split"])[:,j]
                num = (means["move_conv"]-means["split"])[:,j]
                res = report["ref30_gap_recovery"][k]
                sampled = den[boot].mean(1)
                if np.quantile(sampled,.025)>0 and np.all(sampled!=0):
                    interval = np.quantile(num[boot].mean(1)/sampled,[.025,.975])
                    verify_numbers([res["ratio"],res["low"],res["high"]],[num.mean()/den.mean(),*interval])
                else: assert res["ratio"] is None
        if not prefix:
            for key in ("joint_wins_by_seed","joint_wins_both_seeds"):
                assert report["consistency"][key] == acc[key]
            assert report["consistency"]["joint_wins"] == acc["joint_wins_photo"]
            assert report["primary_pass"] == all(np.quantile(d[:,j][boot].mean(1),.025)>0 for j in [0,1])
        order = np.argsort(d[:,0], kind="stable")
        acc["examples"] = []
        for rank in [1, count//2, count]:
            i = int(order[rank-1])
            idx = ids[i]
            acc["examples"].append(dict(rank=rank, id=cases[idx]["id"], seed=110721+idx,
                prompt=cases[idx]["prompt"], photo_delta=d[i].tolist(), first_delta=raw[i,0].tolist(),
                second_delta=raw[i,1].tolist()))
        answer["reference" if prefix else "main"] = acc
    return answer


if __name__=="__main__":
    data = recheck()
    out = ROOT / "sensitivity.json"
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
    print("Checked 96 contrasts, joint counts and gap ratios from 1700 rows.", out)
