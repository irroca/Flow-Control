"""Average seeds per photo, then bootstrap paired photo differences (arm_a minus arm_b)."""
import argparse
import csv
from itertools import permutations
import json
from pathlib import Path

import numpy as np

from phase2.design import load, seed_for
from phase3.data import jobs
from scripts.summarize import save

PRIMARY = ("net_512", "siglip", "net_f1")
METRICS = (*PRIMARY, "f1", "pred_density", "hf_share", "fine", "middle", "coarse")
HASHES = ("noise_hash", "condition_hash", "text_hash", "pooled_hash")
SEED, REPS = 971, 20_000


def expected_jobs(plan):
    split, reps = plan["split"], plan["replicas"]
    if split not in ("dev", "val", "test") or type(reps) is not int or reps < 1:
        raise ValueError("Invalid split or replica count")
    if split == "dev":
        cfg, cases = load()
        return [(c["id"], seed_for(cfg, i)) for i, c in enumerate(cases) if c["split"] == split]
    return [(case["id"], seed) for case, seed in jobs(split, reps)]


def aggregate(rows, plan):
    arms, split = plan["arms"], plan["split"]
    if len(arms) < 2 or len(set(arms)) != len(arms):
        raise ValueError("Need at least two distinct arms with no duplicates")
    expected = expected_jobs(plan)
    blocks = {key: {} for key in expected}
    inputs, calls, seeds = {}, {}, {}
    for name, seed in expected:
        seeds.setdefault(name, []).append(seed)
    if not blocks or len(blocks) != len(expected) or len({len(v) for v in seeds.values()}) != 1:
        raise ValueError("Invalid or unbalanced evaluation jobs")
    for row in rows:
        key, arm = (row["id"], int(row["seed"])), row["arm"]
        if row["split"] != split or key not in blocks or arm not in arms or arm in blocks[key]:
            raise ValueError(f"Unexpected or duplicate record: {key} {arm}")
        hashes = tuple(row[k] for k in HASHES)
        if not row["image_hash"] or not all(hashes) or inputs.setdefault(key, hashes) != hashes:
            raise ValueError(f"Missing hash or mismatched inputs: {key} {arm}")
        cost = int(row["n_dit"]), int(row["n_control"])
        if cost[0] < 1 or cost[1] < 0 or calls.setdefault(arm, cost) != cost:
            raise ValueError(f"Invalid or inconsistent model call counts: {key} {arm}")
        values = np.array([row[k] for k in METRICS], dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite metric: {key} {arm}")
        blocks[key][arm] = values
    for key, block in blocks.items():
        if len(block) != len(arms):
            raise ValueError(f"Missing arms for {key}: {set(arms).difference(block)}")

    # Keep the manifest order regardless of CSV order. Each row below is one photo.
    n = len(seeds)
    means, paired, per_image, values = [], [], [], {}
    for arm in arms:
        matrix = np.stack([np.mean([blocks[name, seed][arm] for seed in group], axis=0)
                           for name, group in seeds.items()])
        values[arm] = matrix[:, :len(PRIMARY)]
        common = dict(n_seeds=len(expected) // n, n_dit=calls[arm][0], n_control=calls[arm][1])
        means.append(dict(split=split, arm=arm, n_images=n, **common, **dict(zip(METRICS, matrix.mean(axis=0)))))
        for name, vector in zip(seeds, matrix):
            per_image.append(dict(split=split, id=name, arm=arm, **common, **dict(zip(METRICS, vector))))

    # Reuse the same paired resamples for all contrasts. Counts avoid copying a
    # (replicates, photos, metrics) array once per ordered arm pair.
    idx = np.random.default_rng(SEED).integers(n, size=(REPS, n))
    counts = np.zeros((REPS, n), dtype=np.float64)
    np.add.at(counts, (np.arange(REPS)[:, None], idx), 1)
    for a, b in permutations(arms, 2):
        diff = values[a] - values[b]
        boot = np.einsum("bi,im->bm", counts, diff) / n
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        for j, metric in enumerate(PRIMARY):
            d = diff[:, j]
            paired.append(dict(split=split, arm_a=a, arm_b=b, metric=metric, n_images=n,
                               delta=d.mean(), low=lo[j], high=hi[j], wins=int((d > 0).sum()),
                               ties=int((d == 0).sum()), losses=int((d < 0).sum())))
    return means, paired, per_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    plan = json.loads(parser.parse_args().plan.read_bytes())
    out = Path("results/phase3") / plan["name"]
    with (out / "rows.csv").open(newline="", encoding="utf-8") as f:
        tables = aggregate(csv.DictReader(f), plan)
    for filename, rows in zip(("means.csv", "paired.csv", "per_image.csv"), tables):
        save(out / filename, rows)
        print(filename, len(rows), ",".join(rows[0]))


if __name__ == "__main__":
    main()
