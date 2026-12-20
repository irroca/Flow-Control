"""CUDA_VISIBLE_DEVICES=3 .venv/bin/python -Bu scripts/diag_control_mechanism.py"""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import step3_common as common
from scripts.eval_phase4_standard import OUT, generated, source_photo
from flow_control import metrics, stats
from flow_control.heads import load_head
from flow_control.pipeline import FlowControlPipeline

DEV = dict(
    full=dict(grid="default", policy="full"),
    full_move=dict(policy="full"),
    hold_default=dict(grid="default"),
    move={},
    move_ctrl_decay=dict(policy="full", control_schedule=[.8, .8, .8, .8, .4, 0.]),
)
COMPARE = ("split", "move_conv")
DEV_RUN = common.RUN / "dev"
VAE_RUN = common.RUN / "vae"
REPORT = OUT / "step3_mechanism.json"


def parity(pipe, head, job, old):
    case, seed = job
    if (case["id"], seed) != ("coco000000134722", 110721):
        raise ValueError("Unexpected Phase 4 preflight job")
    p = common.paired(pipe, case, seed)
    folder = common.REF / case["id"] / str(seed)
    records = {}
    for arm, kwargs in dict(split=dict(grid="split"), move={}, move_conv=dict(head=head),
                            full=DEV["full"]).items():
        im = pipe.sample(p, **kwargs)
        rgb = common.digest(im)
        ref = generated(folder, arm)
        if im.tobytes() != ref.tobytes() or rgb != old[case["id"], seed, arm]["image_hash"]:
            raise ValueError(f"Phase 4 pixel mismatch {arm}")
        records[arm] = dict(rgb=rgb, counts=pipe.last_counts, exact=True)
        print("Exact RGB", arm, rgb, pipe.last_counts, flush=True)
    return dict(id=case["id"], seed=seed, inputs=p.hashes(), arms=records)


def dev_jobs():
    cases = json.loads(Path("data/phase2/dev.json").read_bytes())
    cfg = json.loads(Path("configs/phase2.json").read_bytes())
    if len(cases) != 16 or cases != json.loads(Path(cfg["manifest"]).read_bytes())[:16]:
        raise ValueError("Expected Phase 2 dev order")
    return [(c, cfg["seed_start"] + i) for i, c in enumerate(cases)]


def generate_dev(pipe, jobs):
    for case, seed in jobs:
        p = pipe.prepare(case, seed)
        for arm, opts in DEV.items():
            common.render(pipe, p, DEV_RUN / case["id"], arm, opts, diagnostics=True)
        print("Dev", case["id"], seed, flush=True)


def score_dev(scorer, jobs):
    rows = []
    for case, seed in jobs:
        folder = DEV_RUN / case["id"]
        images = [generated(folder, a) for a in DEV]
        scores, _ = scorer.score(case["prompt"], source_photo(case), images)
        for arm, score in zip(DEV, scores, strict=True):
            meta = json.loads((folder / f"{arm}.json").read_bytes())
            rows.append(dict(id=case["id"], seed=seed, split="dev", arm=arm, **score,
                             **{k: meta[k] for k in ("steps", "counts", "probe_counts", "image_hash",
                                                      "n_dit", "n_control")}))
    panel = stats.bootstrap(rows, metrics.MAIN, jobs=[(c["id"], s) for c, s in jobs])
    curves = {}
    for arm in DEV:
        curves[arm] = []
        for i in range(6):
            steps = [r["steps"][i] for r in rows if r["arm"] == arm]
            averages = {}
            for k in ("sigma", "residual_l2", "fresh_l2", "held_l2", "cosine", "velocity_delta_l2"):
                vals = [s[k] for s in steps if s[k] is not None]
                averages[k] = float(np.mean(vals)) if vals else None
            curves[arm].append(averages)
    print("| Arm | net_512 | SigLIP | CLIP | Pick | DINO |\n|---|---:|---:|---:|---:|---:|")
    for r in panel.means:
        print("| {arm} | {net_512:.4f} | {siglip:.4f} | {clip_score:.3f} | {pick_score:.3f} | {dino_src:.4f} |".format(**r))
    return dict(rows=rows, means=panel.means, paired=panel.paired, step_means=curves, arms=DEV,
                diagnostic="Both CFG branches and all residual blocks. Hold refreshed on this trajectory. "
                "Velocity delta is the L2 distance of guided velocities at the same state. "
                "Cosine is null for zero norm. Probe counts are extra [DiT, ControlNet] calls.")


def generate_vae(pipe, head, jobs):
    """Complete the crossed 2x2 panel using the historical diagonal and new off-diagonal."""
    for i in range(0, len(jobs), 2):
        pair = jobs[i:i+2]
        a, b = [common.paired(pipe, case, seed) for case, seed in pair]
        case, seed = pair[0]
        mode = pipe.prepare(case, seed, control_vae="mode")
        for (case, seed), p, other in zip(pair, [a, b], [b, a], strict=True):
            for kind, control in (("mode", mode.control), ("cross", other.control)):
                folder = VAE_RUN / case["id"] / str(seed) / kind
                sample = replace(p, control=control)
                for arm, opts in zip(COMPARE, [dict(grid="split"), dict(head=head)], strict=True):
                    common.render(pipe, sample, folder, arm, opts)
        print(f"VAE photo {i//2+1}/50", flush=True)


def score_vae(scorer, jobs, old):
    rows = []
    for i, (case, seed) in enumerate(jobs):
        name = case["id"]
        folder = VAE_RUN / name / str(seed)
        images = [generated(folder / kind, a) for kind in ("mode", "cross") for a in COMPARE]
        scores, _ = scorer.score(case["prompt"], source_photo(case), images)
        for j, arm in enumerate(COMPARE):
            base = old[name, seed, arm]
            for kind, cs, rgb, values in (
                ("sample", seed, base["image_hash"], base),
                ("mode", None, common.digest(images[j]), scores[j]),
                ("cross", jobs[i ^ 1][1], common.digest(images[j+2]), scores[j+2]),
            ):
                rows.append(dict(id=name, seed=seed, replica=i % 2, arm=arm, variant=kind,
                                 control_vae="mode" if kind == "mode" else "sample",
                                 control_seed=None if cs is None else 100000+cs,
                                 image_hash=rgb, **{m: float(values[m]) for m in metrics.MAIN}))
    common.table("vae_ablation", rows)
    return rows


def variation(x):
    """Mean within-photo variance of a balanced [photo,noise,control] array."""
    center = x - x.mean(axis=(1, 2), keepdims=True)
    noise = center.mean(axis=2, keepdims=True)
    control = center.mean(axis=1, keepdims=True)
    return {k: float(np.mean(v**2)) for k, v in
            (("noise", noise), ("control", control), ("interaction", center-noise-control))}


def analyze_vae(rows, jobs):
    keys = [(c["id"], s) for c, s in jobs]
    variants = {}
    diffs = {}
    for variant in ("sample", "mode", "cross"):
        panel = stats.bootstrap([r for r in rows if r["variant"] == variant],
                                ("net_512", "siglip"), jobs=keys)
        d = panel.values["move_conv"] - panel.values["split"]
        diffs[variant] = d
        variants[variant] = dict(
            means=panel.means, contrast=panel.contrast("move_conv", "split"),
            consistency=panel.consistency("move_conv", "split"),
            mean_within_photo_variance=dict(zip(panel.metrics, d.var(axis=1).mean(axis=0).tolist())),
        )
    components = {}
    for j, metric in enumerate(("net_512", "siglip")):
        diag, cross = diffs["sample"][:, :, j], diffs["cross"][:, :, j]
        matrix = np.stack([diag, cross], axis=2)
        matrix[:, 1, :] = matrix[:, 1, ::-1].copy()
        parts = variation(matrix)
        components[metric] = dict(variance=parts, share={k: v/sum(parts.values()) for k, v in parts.items()})
    return dict(variants=variants, components=components,
                estimand="Move_conv minus split. Joint wins require positive net_512 and SigLIP. "
                "Sample uses historical draws. Cross swaps the two VAE draws per photo. "
                "Variance shares describe the balanced 2x2 sample panel, excluding mode.")


def main():
    common.setup()
    jobs = common.ref_jobs()
    old = common.baseline(jobs)
    dev = dev_jobs()
    pipe = FlowControlPipeline()
    head = load_head("results_ref/phase3/train/conv.safetensors", "cuda")
    report = dict(parity=parity(pipe, head, jobs[0], old))
    generate_dev(pipe, dev)
    generate_vae(pipe, head, jobs)
    del pipe, head
    torch.cuda.empty_cache()
    scorer = common.scorer()
    report["dev"] = score_dev(scorer, dev)
    report["vae"] = analyze_vae(score_vae(scorer, jobs, old), jobs)
    common.write_json(REPORT, report)
    print(json.dumps(report["vae"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
