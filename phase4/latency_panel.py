"""Paired latency on five fixed photographs, one seed and one round per photo.

CUDA_VISIBLE_DEVICES=0 python -m phase4.latency_panel --tag panel
python -m phase4.latency_panel --tag panel --check

All four arms warm up once on the first photo. The panel is separate from
the five repeats on a single photo in phase4.latency. Summaries are over photos.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess

import cv2
import numpy as np
import torch

from phase4 import latency as lt
from phase4.latency import ARMS, SEED, require, digest, write_json

INDICES = (20, 60, 100, 140, 180)
FILES = ("raw.csv", "summary.csv")


def inputs():
    require(lt.signature() == json.loads(lt.LOCK.read_bytes()), "P0 lock mismatch")
    lock = digest(lt.LOCK)
    cases = list(lt.jobs())[::2]  # P0 emits two consecutive seeds per photograph.
    groups, panel = [], []
    for index in INDICES:
        case, seed = cases[index]
        path = lt.OUT/"trace"/f'{case["id"]}_{seed}.json'
        trace = json.loads(path.read_bytes())
        require(case["ref30"] and (trace["id"], trace["seed"], trace["lock"]) ==
                (case["id"], seed, lock), f"Unexpected benchmark group at {index}")
        for key in lt.HASHES:
            require(re.fullmatch("[0-9a-f]{64}", trace[key]), f"Invalid {key} at {index}")
        for arm in ARMS:
            ref = trace["arms"][arm]
            require(ref["calls"] == lt.CALLS[arm] and re.fullmatch("[0-9a-f]{64}", ref["rgb"]),
                    f"Invalid counts or RGB reference for {arm} at {index}")
            grid = ref["sigmas"]
            require(len(grid) == lt.CALLS[arm][0]+1 and grid[0] == 1 and grid[-1] == 0
                    and all(x > y for x,y in zip(grid, grid[1:])), f"Invalid grid for {arm} at {index}")
        groups.append((case, seed, trace))
        panel.append(dict(index=index, id=case["id"], seed=seed, trace_sha256=digest(path),
                          **{key: trace[key] for key in lt.HASHES}))
    source = dict(panel=panel, lock=lock, script=digest(__file__), latency=digest(lt.__file__),
                  bench=digest(lt.bench.__file__), weights=digest(lt.TRAIN/"conv.safetensors"),
                  arms=list(ARMS), rounds=len(INDICES), order_seed=SEED, unit="photograph")
    return groups, source


def stats(rows, groups):
    order = [(int(r["round"]), int(r["order"]), r["arm"]) for r in rows]
    require(order == list(lt.bench.orders(ARMS, len(INDICES), SEED)), "Incomplete or reordered panel")
    for row in rows:
        j = int(row["round"])-1
        require(int(row["index"]) == INDICES[j], "Wrong photograph index")
        lt.validate(row, groups[j][2])
    # Each arm's vector follows the same photograph order, regardless of run order within blocks.
    times = {a: np.array([float(r["seconds"]) for r in rows if r["arm"] == a]) for a in ARMS}
    result = []
    for arm, x in times.items():
        peak = max(float(r["peak_gib"]) for r in rows if r["arm"] == arm)
        result.append(dict(arm=arm, n=len(x), median_s=np.median(x), min_s=x.min(), max_s=x.max(),
                           peak_gib=peak, speedup_vs_full30=np.median(times["full30"])/np.median(x),
                           paired_saving_vs_full30=np.median(1-x/times["full30"]),
                           paired_saving_vs_full=np.median(1-x/times["full"]),
                           paired_delta_vs_split_ms=1000*np.median(x-times["split"])))
    return result


def check(dest):
    """Rebuild the source manifest, input group assignments and summary without using CUDA."""
    groups, source = inputs()
    env = json.loads((dest/"environment.json").read_bytes())
    require(env["status"] == "complete" and all(env[k] == v for k,v in source.items()), "Wrong provenance")
    require(env["files"] == {name: digest(dest/name) for name in FILES}, "CSV hash mismatch")
    require([r["arm"] for r in env["warmup"]] == list(ARMS), "Missing or repeated warmup")
    for row in env["warmup"]:
        lt.validate(row, groups[0][2])
    with (dest/"raw.csv").open(newline="") as f:
        summary = stats(list(csv.DictReader(f)), groups)
    with (dest/"summary.csv").open(newline="") as f:
        for got, expected in zip(csv.DictReader(f), summary, strict=True):
            require(got.keys() == expected.keys() and got["arm"] == expected["arm"], "Invalid summary schema")
            for key, value in expected.items():
                if key != "arm":
                    np.testing.assert_allclose(float(got[key]), value, atol=1e-12, rtol=1e-12, equal_nan=False)
            print(got)
    print(f"Verified {len(groups)*len(ARMS)} timings against {len(groups)} P0 traces.")


@torch.inference_mode()
def benchmark(dest):
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    require(gpu.isdigit() and lt.gpu_clients() == 0, "Select an idle physical GPU via CUDA_VISIBLE_DEVICES")
    groups, source = inputs()
    dest.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    cfg, _ = lt.load()
    head = lt.load_head("conv", "cuda")
    pipe = lt.model()
    driver = subprocess.check_output(["nvidia-smi", "-i", gpu, "--query-gpu=driver_version",
                                      "--format=csv,noheader,nounits"], text=True).strip()
    env = dict(**source, status="incomplete", start_utc=datetime.now(timezone.utc).isoformat(),
               driver=driver, device=torch.cuda.get_device_name(), gpu=gpu, pytorch=str(torch.__version__),
               cuda=torch.version.cuda, cpu_threads=2, batch=1, cfg=cfg["cfg"], control=cfg["control"],
               timed="Scheduler reset to PIL with CUDA synchronization and forward counters. "
                     "Inputs prepared once per photograph. Conv head resident. One warmup per arm on photo 1.",
               warmup=[])
    write_json(dest/"environment.json", env)
    counters = [0, 0, 0]

    def count(i):
        def hook(*_):
            counters[i] += 1
        return hook

    modules = (pipe.transformer, pipe.controlnet, head)
    hooks = [m.register_forward_pre_hook(count(j)) for j,m in enumerate(modules)]
    rows = []
    try:
        with (dest/"raw.csv").open("x", newline="") as f:
            for j, pos, arm in lt.bench.orders(ARMS, len(groups), SEED):
                index = INDICES[j-1]
                if pos == 1:
                    case, seed, trace = groups[j-1]
                    b = lt.Block(pipe, cfg, case, seed)
                    lt.check_input_tensors(b, trace)
                    if j == 1:
                        env.update(dtype=str(b.z.dtype), resolution=b.size)
                        for a in ARMS:
                            env["warmup"].append(lt.measure(b, a, head, trace, counters))
                            print("Warmup matched", a, flush=True)
                        write_json(dest/"environment.json", env)
                row = dict(round=j, order=pos, index=index, **lt.measure(b, arm, head, trace, counters))
                lt.bench.append(f, row)
                rows.append(row)
                print(f"{j}/{len(groups)}  {case['id']}  {arm}  {row['seconds']:.4f} s  "
                      f"{row['peak_gib']:.2f} GiB", flush=True)
                if pos == len(ARMS):
                    del b
    finally:
        for h in hooks:
            h.remove()
    with (dest/"summary.csv").open("x", newline="") as f:
        for row in stats(rows, groups):
            lt.bench.append(f, row)
    env.update(status="complete", end_utc=datetime.now(timezone.utc).isoformat(),
               files={name: digest(dest/name) for name in FILES})
    write_json(dest/"environment.json", env)
    check(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="panel")
    parser.add_argument("--check", action="store_true", help="Verify a completed panel locally, without CUDA")
    args = parser.parse_args()
    if not args.tag or Path(args.tag).name != args.tag or args.tag in (".", "..", "p0"):
        parser.error("Use a single new directory name separate from p0")
    target = lt.OUT/"latency"/args.tag
    if args.check:
        check(target)
    else:
        benchmark(target)
