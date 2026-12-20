"""Evaluate five fixed checkpoints on the paired ref30 panel."""

import csv
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import step3_common as common
from scripts.eval_phase4_standard import CALLS, OUT, generated, key, source_photo
from scripts.train_move_heads import ARMS, HEADS
from flow_control import metrics, stats
from flow_control.heads import load_head
from flow_control.pipeline import FlowControlPipeline

DAMPED = "move_ab2_damped"
ALL = (*CALLS, DAMPED, *ARMS)
OPTIONS = {arm: dict(head_steps=steps) for arm, (_, steps) in ARMS.items()}
OPTIONS["move_ab2_conv"].update(solver="ab2", ab2_alpha=.5, ab2_on_head=False)


def generate(jobs, roots):
    pipe = FlowControlPipeline()
    heads = {a: load_head(HEADS / (a+".safetensors"), "cuda") for a in ARMS}
    for i, (case, seed) in enumerate(jobs, 1):
        p = common.paired(pipe, case, seed)
        for a, head in heads.items():
            folder = roots[a] / case["id"] / str(seed)
            common.render(pipe, p, folder, a, dict(head=head, **OPTIONS[a]))
        print(f"Rendered {i}/{len(jobs)}", flush=True)


def score(jobs, roots):
    old = common.baseline(jobs)
    with (OUT / "step3_training_free_rows.csv").open() as f:
        damped = [r for r in csv.DictReader(f) if r["arm"] == DAMPED]
    if len(damped) != len(jobs) or set(map(key, damped)) != {(c["id"], s, DAMPED) for c, s in jobs}:
        raise ValueError("Invalid damped panel")
    old.update({key(r): r for r in damped})
    scorer = common.scorer()
    rows, pools = [], defaultdict(list)
    for i, (case, seed) in enumerate(jobs):
        name = case["id"]
        folders = {a: roots[a] / name / str(seed) for a in ALL}
        images = [generated(folders[a], a) for a in ALL]
        scores, pool = scorer.score(case["prompt"], source_photo(case), images, ALL.index("full30"))
        if i % 2 == 0:
            pools["source"].append(pool[0].cpu())
        for j, (a, im, values) in enumerate(zip(ALL, images, scores, strict=True)):
            pools[a].append(pool[j+1].cpu())
            if a in ARMS:
                meta = json.loads((folders[a] / f"{a}.json").read_bytes())
                row = dict(id=name, seed=seed, replica=i % 2, arm=a, split="test", ref30=True,
                           n_dit=meta["n_dit"], n_control=meta["n_control"],
                           image_hash=meta["image_hash"], **values)
            else:
                row = old[name, seed, a]
                if any(abs(float(row[m]) - values[m]) > tol
                       for m, tol in (("net_512", 1e-12), ("siglip", 1e-5))):
                    raise ValueError(f"Historical score mismatch {name} {seed} {a}")
            if common.digest(im) != row["image_hash"]:
                raise ValueError(f"RGB mismatch {name} {seed} {a}")
            rows.append(row)
        print(f"Scored {i+1}/{len(jobs)}", flush=True)
    return rows, {a: torch.stack(v) for a, v in pools.items()}


def summarize(jobs, rows, pools):
    panel = stats.bootstrap(rows, metrics.MAIN + metrics.REFERENCE, arms=ALL,
                            jobs=[(c["id"], s) for c, s in jobs], lower_is_better=["lpips_ref"])
    for name, data in (("rows", rows), ("summary", panel.means), ("paired", panel.paired)):
        with (OUT / f"step4a_heads_{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    dist = dict(extractor="torch-fidelity inception-v3-compat pool3 2048",
                kid="Unscaled unbiased polynomial MMD squared",
                bootstrap=dict(unit="photo", reps=stats.REPS, seed=stats.SEED),
                arms=OPTIONS, paired_input_checks=len(jobs))
    for mode, ref in (("all_vs_source", "source"), ("seed0_vs_source", "source"),
                      ("ref_vs_full30", "full30")):
        dist[mode] = {}
        for arm in ALL:
            if arm != ref:
                x = pools[arm][::2] if mode == "seed0_vs_source" else pools[arm]
                y = pools[ref]
                dist[mode][arm] = dict(n_generated=len(x), n_reference=len(y),
                                       **metrics.distribution(x, y))
    common.write_json(OUT / "step4a_heads_dist.json", dist)


if __name__ == "__main__":
    common.setup()
    jobs = common.ref_jobs()
    roots = dict.fromkeys(CALLS, common.REF)
    roots[DAMPED] = common.RUN / "training_free"
    for arm in ARMS:
        digest = sha256((HEADS / (arm+".safetensors")).read_bytes()).hexdigest()
        roots[arm] = Path("runs/step4/heads") / digest
    generate(jobs, roots)
    torch.cuda.empty_cache()
    summarize(jobs, *score(jobs, roots))
