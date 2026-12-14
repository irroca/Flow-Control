"""Offline, paired photo bootstrap for the fixed Phase 4 test and its full30 subset."""
import argparse
import csv
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from phase3 import aggregate as prior
from phase3.aggregate import HASHES, METRICS, PRIMARY, REPS, SEED
from phase4 import design
from scripts.summarize import save

ARMS = tuple(design.BASE)
REF_ARMS = (*ARMS, "full30")
FIELDS = {"id", "seed", "arm", "split", "image_hash", *HASHES, "n_dit", "n_control", *METRICS}
TEXT_MARGIN = -0.005


def validate(rows, jobs):
    """Index the complete table before taking either subset. Preserve manifest order."""
    seeds, references = {}, set()
    for case, seed in jobs:
        name = case["id"]
        seeds.setdefault(name, []).append(seed)
        if case["split"] != "test" or type(case["ref30"]) is not bool:
            raise ValueError(f"Invalid manifest entry for {name}")
        if case["ref30"]:
            references.add((name, seed))
    if len(seeds) != 200 or any(len(v) != 2 or len(set(v)) != 2 for v in seeds.values()):
        raise ValueError("Expected 200 distinct photos with two distinct seeds each")
    expected = {(name, seed) for i, (name, group) in enumerate(seeds.items())
                if i % 4 == 0 for seed in group}
    if references != expected:
        raise ValueError("full30 must cover both seeds on every fourth photo starting at index 0")

    blocks = {(name, seed): {} for name, group in seeds.items() for seed in group}
    for row in rows:
        if row.keys() != FIELDS or any(v is None or not str(v).strip() for v in row.values()):
            raise ValueError("Malformed score row or missing values")
        key, arm = (row["id"], int(row["seed"])), row["arm"]
        allowed = REF_ARMS if key in references else ARMS
        if key not in blocks or arm not in allowed or arm in blocks[key] or row["split"] != "test":
            raise ValueError(f"Unexpected or duplicate record: {key} {arm}")
        if [int(row["n_dit"]), int(row["n_control"])] != design.CALLS[arm][:2]:
            raise ValueError(f"Incorrect call counts: {key} {arm}")
        blocks[key][arm] = row
    for key, block in blocks.items():
        missing = set(REF_ARMS if key in references else ARMS).difference(block)
        if missing:
            raise ValueError(f"Missing arms for {key}: {missing}")
    for name, (first, second) in seeds.items():
        a, b = blocks[name, first]["split"], blocks[name, second]["split"]
        # The control VAE samples its posterior afresh with each replica.
        if (any(a[k] == b[k] for k in ("noise_hash", "condition_hash")) or
                any(a[k] != b[k] for k in ("text_hash", "pooled_hash"))):
            raise ValueError(f"Expected different latent draws and fixed text for {name}")
    return blocks, references


def tables_for(blocks, keys, arms):
    """Supply only the job list to the locked Phase 3 aggregator, including its hash checks."""
    plan = dict(split="test", replicas=2, arms=arms)
    rows = (blocks[key][arm] for key in keys for arm in arms)
    with patch.object(prior, "expected_jobs", return_value=keys):
        return prior.aggregate(rows, plan)


def contrast(paired, a, b):
    return {r["metric"]: {k: r[k] for k in ("n_images", "delta", "low", "high", "wins", "ties", "losses")}
            for r in paired if (r["arm_a"], r["arm_b"]) == (a, b)}


def consistency(blocks):
    """Strict wins and reversals. A tie at either seed is never a reversal."""
    def scores(arm):
        return np.array([[float(block[arm][m]) for m in PRIMARY]
                         for block in blocks.values()]).reshape(-1, 2, len(PRIMARY))

    a, b = scores("move_conv"), scores("split")
    diff = a - b
    avg = a.mean(axis=1) - b.mean(axis=1)
    both = (diff[:, :, :2] > 0).all(axis=2)
    return dict(
        joint_wins=int((avg[:, :2] > 0).all(axis=1).sum()),
        all_three_wins=int((avg > 0).all(axis=1).sum()),
        joint_wins_by_seed=both.sum(axis=0).tolist(),
        joint_wins_both_seeds=int(both.all(axis=1).sum()),
        sign_reversals=dict(zip(PRIMARY, ((diff[:, 0] * diff[:, 1]) < 0).sum(axis=0).tolist())),
    )


def gap_recovery(per_image, paired):
    """Ratio of paired mean gains on the SAME 50 photos. No per-photo division."""
    def scores(arm):
        return np.array([[row[m] for m in PRIMARY] for row in per_image if row["arm"] == arm])

    base = scores("split")
    gain, gap = scores("move_conv") - base, scores("full30") - base
    idx = np.random.default_rng(SEED).integers(len(base), size=(REPS, len(base)))
    denominator = contrast(paired, "full30", "split")
    result = {}
    for j, metric in enumerate(PRIMARY):
        info = dict(gain=gain[:, j].mean(), gap=denominator[metric], ratio=None, low=None, high=None)
        den = gap[:, j][idx].mean(axis=1)
        if denominator[metric]["low"] <= 0:
            info["status"] = "no_confirmed_positive_gap"
        elif (den == 0).any():
            info["status"] = "undefined_bootstrap_ratio"
        else:
            boot = gain[:, j][idx].mean(axis=1) / den
            lo, hi = np.percentile(boot, [2.5, 97.5])
            info.update(status="ok", ratio=info["gain"] / denominator[metric]["delta"], low=lo, high=hi)
        result[metric] = info
    return result


def analyze(rows, jobs):
    blocks, references = validate(rows, jobs)
    main = tables_for(blocks, list(blocks), ARMS)
    ref = tables_for(blocks, [key for key in blocks if key in references], REF_ARMS)
    primary = contrast(main[1], "move_conv", "split")
    structure = primary["net_512"]["low"] > 0
    text = primary["siglip"]["low"]
    report = dict(
        bootstrap=dict(unit="photo", seeds_per_photo=2, seed=SEED, reps=REPS, percentiles=[2.5, 97.5]),
        primary_contrast="move_conv-split", primary_metrics=["net_512", "siglip"],
        primary=primary, consistency=consistency(blocks),
        primary_pass=bool(structure and text > 0),
        text_noninferiority_margin=TEXT_MARGIN,
        structure_up_text_noninferior=bool(structure and text > TEXT_MARGIN),
        descriptive={
            "move_conv-full": contrast(main[1], "move_conv", "full"),
            "move_conv-move": contrast(main[1], "move_conv", "move"),
            "move-split": contrast(main[1], "move", "split"),
            "move_conv-full30": contrast(ref[1], "move_conv", "full30"),
        },
        ref30_gap_recovery=gap_recovery(ref[2], ref[1]),
    )
    return main, ref, report


def run(out, jobs):
    with (out / "rows.csv").open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or len(reader.fieldnames) != len(FIELDS) or set(reader.fieldnames) != FIELDS:
            raise ValueError("Missing, duplicate or unknown score columns")
        main, ref, report = analyze(reader, jobs)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    for prefix, tables in (("", main), ("ref_", ref)):
        for name, rows in zip(("means", "paired", "per_image"), tables, strict=True):
            save(out / f"{prefix}{name}.csv", rows)
    (out / "decision.json").write_text(payload, encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=design.OUT, help="Directory containing rows.csv")
    args = parser.parse_args()
    print(json.dumps(run(args.out, design.jobs()), indent=2))


if __name__ == "__main__":
    main()
