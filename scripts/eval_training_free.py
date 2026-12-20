"""CUDA_VISIBLE_DEVICES=3 .venv/bin/python -Bu scripts/eval_training_free.py"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import step3_common as common
from scripts.eval_phase4_standard import CALLS, OUT, generated, source_photo
from flow_control import metrics, stats
from flow_control.pipeline import FlowControlPipeline

ARMS = {
    "move_ab2": dict(solver="ab2"),
    "move_ab2_damped": dict(solver="ab2", ab2_alpha=.5),
    "move_dpm2m": dict(solver="dpm2m"),
    "default_dpm2m": dict(solver="dpm2m", grid="default"),
    "heun3": dict(solver="heun3"),
    "move_last_low_cfg": dict(cfg_schedule="last_low"),
    "move_ab2_cfg": dict(solver="ab2", ab2_alpha=.5, cfg_schedule="last_low"),
    "uniform_hold": dict(grid="uniform"),
    "full_move": dict(policy="full"),
}
ALL = (*CALLS, *ARMS)
RUN = common.RUN / "training_free"


def generate(jobs):
    pipe = FlowControlPipeline()
    for i, (case, seed) in enumerate(jobs, 1):
        p = common.paired(pipe, case, seed)
        folder = RUN / case["id"] / str(seed)
        for arm, kwargs in ARMS.items():
            common.render(pipe, p, folder, arm, kwargs)
        print(f"Generated {i}/{len(jobs)} {case['id']} {seed}", flush=True)


def score(jobs, old):
    scorer = common.scorer()
    rows, pools = [], defaultdict(list)
    for i, (case, seed) in enumerate(jobs):
        name = case["id"]
        folder = RUN / name / str(seed)
        source = source_photo(case)
        images = [generated((common.REF if a in CALLS else RUN) / name / str(seed), a) for a in ALL]
        scores, pool = scorer.score(case["prompt"], source, images, ALL.index("full30"))
        if i % 2 == 0:
            pools["source"].append(pool[0].cpu())
        for j, (arm, im, values) in enumerate(zip(ALL, images, scores, strict=True)):
            pools[arm].append(pool[j + 1].cpu())
            if arm in CALLS:
                row = old[name, seed, arm]
                if any(abs(float(row[m]) - values[m]) > tol
                       for m, tol in (("net_512", 1e-12), ("siglip", 1e-5))):
                    raise ValueError(f"Historical score mismatch {name} {seed} {arm}")
            else:
                meta = json.loads((folder / f"{arm}.json").read_bytes())
                row = dict(id=name, seed=seed, replica=i % 2, arm=arm, split="test", ref30=True,
                           n_dit=meta["n_dit"], n_control=meta["n_control"],
                           image_hash=meta["image_hash"], **values)
            if common.digest(im) != row["image_hash"]:
                raise ValueError(f"RGB mismatch {name} {seed} {arm}")
            rows.append(row)
        print(f"Scored {i+1}/{len(jobs)}", flush=True)
    return rows, {a: torch.stack(v) for a, v in pools.items()}


def summarize(jobs, rows, pools):
    panel = stats.bootstrap(rows, metrics.MAIN + metrics.REFERENCE, arms=ALL,
                            jobs=[(c["id"], s) for c, s in jobs], lower_is_better=["lpips_ref"])
    common.table("training_free_rows", rows)
    common.table("training_free_summary", panel.means)
    common.table("training_free_paired", panel.paired)
    dist = dict(extractor="torch-fidelity inception-v3-compat pool3 2048",
                kid="Unscaled unbiased polynomial MMD squared",
                bootstrap=dict(unit="photo", reps=stats.REPS, seed=stats.SEED),
                arms=ARMS, paired_input_checks=len(jobs))
    for mode, ref in (("all_vs_source", "source"), ("seed0_vs_source", "source"),
                      ("ref_vs_full30", "full30")):
        dist[mode] = {}
        for arm in ALL:
            if arm == ref:
                continue
            x = pools[arm][::2] if mode == "seed0_vs_source" else pools[arm]
            y = pools[ref]
            dist[mode][arm] = dict(n_generated=len(x), n_reference=len(y), **metrics.distribution(x, y))
    common.write_json(OUT / "step3_training_free_dist.json", dist)
    print("| Arm | net_512 | SigLIP | DINO ref | LPIPS ref |\n|---|---:|---:|---:|---:|")
    for row in panel.means:
        print("| {arm} | {net_512:.5f} | {siglip:.5f} | {dino_ref:.5f} | {lpips_ref:.5f} |".format(**row))


if __name__ == "__main__":
    common.setup()
    jobs = common.ref_jobs()
    old = common.baseline(jobs)
    generate(jobs)
    torch.cuda.empty_cache()
    summarize(jobs, *score(jobs, old))
