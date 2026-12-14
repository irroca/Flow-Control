"""Development-only stage-wise cache intervention. Each worker runs one policy at a time."""
import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import random
from unittest.mock import patch
from phase2.design import load, seed_for, fingerprint, schedule

ROOT = Path("runs/phase2-factorial")
OUT = Path("results/phase2/factorial")
FORWARD = {"early": (1, 4, 5, 6), "late": (1, 2, 3, 4)}
GRIDS = ("default", "split")


def identity(cfg):
    h = sha256(fingerprint(cfg).encode())
    for source in (__file__, "phase2/tail.py", "docs/phase2-cache.md"):
        h.update(Path(source).read_bytes())
    return h.hexdigest()


def policy(sigmas, arm, scale):
    # Leave per-step application weights and area equal to full.
    full = schedule(sigmas, "full", scale)
    steps = FORWARD[arm]
    return dict(full, reuse=True, n_control=len(steps),
                weights=[scale if i in steps else 0.0 for i in range(1, 7)])


def generate(rank, workers):
    import cv2
    import torch
    from phase2 import run, tail
    assert 0 <= rank < workers
    cfg, cases = load()
    exp = identity(cfg)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with torch.inference_mode():
        pipe = run.model()
        for i, case in enumerate(cases):
            if case["split"] != "dev" or i % workers != rank:
                continue
            seed = seed_for(cfg, i)
            rel = Path(case["id"]) / str(seed)
            output = ROOT / rel
            output.mkdir(exist_ok=True, parents=True)
            block = run.Block(pipe, cfg, case, seed)
            jobs = [(g, a) for g in GRIDS for a in FORWARD]
            random.Random(seed).shuffle(jobs)
            for grid, arm in jobs:
                dest = output / f"{grid}_{arm}.json"
                if dest.exists() and dest.with_suffix(".png").exists():
                    if json.loads(dest.read_bytes())["experiment"] != exp:
                        raise ValueError(f"Experiment changed at {dest}")
                    continue
                old = run.ROOT if grid == "default" else tail.ROOT
                ref = "hold" if arm == "early" else "full"
                base = json.loads((old / rel / (ref + ".json")).read_bytes())
                assert base["experiment"] == (fingerprint(cfg) if grid == "default" else tail.identity(cfg))
                assert all(base[k] == v for k, v in block.hashes.items())
                block.tensors.clear()
                ctx = tail.split_last(block) if grid == "split" else nullcontext()
                # Isolate the new schedule without changing the sealed production loop.
                with ctx, patch.object(run, "schedule", policy):
                    im, r = block.infer(arm)
                assert r["sigmas"] == base["sigmas"] and r["applied"] == base["applied"]
                assert r["area"] == base["area"] and r["update_norms"][:4] == base["update_norms"][:4]
                assert (r["computed_dit"], r["computed_control"]) == (6, 4)
                r.update(experiment=exp, grid=grid)
                im.save(dest.with_suffix(".png"), compress_level=1)
                temp = dest.with_suffix(".tmp")
                temp.write_text(json.dumps(r, allow_nan=False) + "\n")
                temp.replace(dest)
                print(i, case["id"], grid, arm, r["excess_f1"], flush=True)
            del block


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rank", type=int, default=0)
    args = parser.parse_args()
    generate(args.rank, args.workers)
