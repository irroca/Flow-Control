"""Supplementary latency test after the locked grid study. No additional quality comparisons."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np
import torch

from phase2.design import load
from phase2.run import Block, model
from phase3 import bench
from phase3.core import OUT, digest, rgb_hash, write_json
from phase3.gridtest import LOCK, jobs, signature
from phase3.learner import TRAIN, load_head
from phase3.relocate import sample
from scripts.latency import gpu_clients

ARMS = ("split", "move", "move_conv", "full")
ROUNDS, SEED = 7, 3578

def inputs():
    assert json.loads(LOCK.read_bytes()) == signature()
    case, seed = next(jobs("test", 2))
    trace = json.loads((OUT / "grid/trace" / f'{case["id"]}_{seed}.json').read_bytes())
    assert trace["lock"] == digest(LOCK) and trace["id"] == case["id"] and trace["seed"] == seed
    return case, seed, trace

def run_arm(b, arm, head):
    if arm in ("split", "full"):
        return bench.generate(b, arm, {}, None)
    return sample(b, arm, head)[0]

def warmup(b, head, trace):
    ref = {}
    calls = [0, 0, 0]
    def count(i):
        def hook(*args):
            calls[i] += 1
        return hook
    hooks = [m.register_forward_pre_hook(count(i)) for i, m in
             enumerate((b.pipe.transformer, b.pipe.controlnet, head))]
    try:
        for a in ARMS:
            calls[:] = [0, 0, 0]
            im = run_arm(b, a, head)
            assert im.size == (b.size, b.size) and im.mode == "RGB" and np.asarray(im).std() > 1
            assert calls == [6, 6 if a == "full" else 2, int(a == "move_conv")]
            ref[a] = dict(n_dit=calls[0], n_control=calls[1], n_head=calls[2], image_hash=rgb_hash(im))
            if a != "full":
                assert ref[a]["image_hash"] == trace["arms"][a]["rgb"]
    finally:
        for h in hooks:
            h.remove()
    return ref

def stats(rows):
    order = list(bench.orders(ARMS, ROUNDS, SEED))
    assert [(int(r["round"]), int(r["order"]), r["arm"]) for r in rows] == order
    for r in rows:
        assert int(r["clients_before"]) == int(r["clients_after"]) == 1
        assert [int(r[k]) for k in ("n_dit","n_control","n_head")] == [
            6, 6 if r["arm"] == "full" else 2, int(r["arm"] == "move_conv")]
    values = {a: np.array([float(r["seconds"]) for r in rows if r["arm"] == a]) for a in ARMS}
    result = []
    for a,x in values.items():
        assert np.isfinite(x).all() and x.min() > 0
        peaks = [float(r["peak_gib"]) for r in rows if r["arm"] == a]
        assert np.isfinite(peaks).all() and min(peaks) > 0
        result.append(dict(arm=a, n=ROUNDS, median_s=np.median(x), min_s=x.min(), max_s=x.max(),
                    peak_gib=max(peaks), saving_vs_full=1-np.median(x)/np.median(values["full"]),
                    paired_saving_vs_full=np.median(1-x/values["full"]),
                    paired_delta_vs_split_ms=1000*np.median(x-values["split"]),
                    faster_than_full=int((x<values["full"]).sum())))
    return result

def check(dest):
    case, seed, trace = inputs()
    env = json.loads((dest/"environment.json").read_bytes())
    assert env["status"] == "complete" and env["lock"] == digest(LOCK)
    assert env["case"] == case["id"] and env["seed"] == seed
    assert all(env[k] == trace[k] for k in ("noise_hash","condition_hash","text_hash","pooled_hash"))
    assert env["script"] == digest(__file__) and env["bench"] == digest(bench.__file__)
    assert env["weights"] == digest(TRAIN/"conv.safetensors")
    assert all(digest(dest/f) == h for f,h in env["files"].items())
    with (dest/"raw.csv").open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        assert r["id"] == case["id"] and int(r["seed"]) == seed
        assert r["image_hash"] == env["warmup"][r["arm"]]["image_hash"]
        if r["arm"] != "full":
            assert r["image_hash"] == trace["arms"][r["arm"]]["rgb"]
    with (dest/"summary.csv").open() as f:
        for got, expected in zip(csv.DictReader(f), stats(rows), strict=True):
            assert got["arm"] == expected["arm"]
            for k,v in expected.items():
                if k != "arm":
                    np.testing.assert_allclose(float(got[k]), v, rtol=1e-12, atol=1e-12)
            print(got)

@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", default="grid")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if Path(args.tag).name != args.tag or args.tag in ("",".",".."):
        p.error("Use a single directory name")
    dest = OUT/"bench"/args.tag
    if args.check:
        check(dest)
        return
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not gpu.isdigit() or gpu_clients():
        p.error("Select one idle physical GPU")
    case, seed, trace = inputs()
    dest.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    cfg,_ = load()
    head = load_head("conv", "cuda")
    b = Block(model(), cfg, case, seed)
    assert all(trace[k] == v for k,v in b.hashes.items())
    driver = subprocess.check_output(["nvidia-smi","-i",gpu,"--query-gpu=driver_version",
                                      "--format=csv,noheader,nounits"],text=True).strip()
    env = dict(status="incomplete", start_utc=datetime.now(timezone.utc).isoformat(),
               lock=digest(LOCK), script=digest(__file__), bench=digest(bench.__file__),
               weights=digest(TRAIN/"conv.safetensors"), device=torch.cuda.get_device_name(), gpu=gpu,
               pytorch=str(torch.__version__), cuda=torch.version.cuda, driver=driver, cpu_threads=2,
               dtype=str(b.z.dtype), resolution=b.size, batch=1, cfg=cfg["cfg"], control=cfg["control"],
               case=case["id"], seed=seed, **b.hashes, arms=ARMS, rounds=ROUNDS, order_seed=SEED,
               timed="Schedule reset, all forwards, VAE decode, PIL. Inputs precomputed. Conv head resident.")
    write_json(dest/"environment.json", env)
    env["warmup"] = warmup(b, head, trace)
    write_json(dest/"environment.json", env)
    rows = []
    with (dest/"raw.csv").open("x",newline="") as f:
        for j,pos,a in bench.orders(ARMS, ROUNDS, SEED):
            before = gpu_clients()
            bench.validate_clients(before,before,False)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            im = run_arm(b, a, head)
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-start
            peak = torch.cuda.max_memory_allocated()/2**30
            after = gpu_clients()
            ref = env["warmup"][a]
            assert rgb_hash(im) == ref["image_hash"]
            row = dict(round=j, order=pos, arm=a, id=case["id"], seed=seed, seconds=elapsed,
                       peak_gib=peak, clients_before=before, clients_after=after, **ref)
            bench.append(f,row)
            bench.validate_clients(before,after,False)
            rows.append(row)
            print(j, a, elapsed, flush=True)
    with (dest/"summary.csv").open("x",newline="") as f:
        for row in stats(rows):
            bench.append(f,row)
    env.update(status="complete", end_utc=datetime.now(timezone.utc).isoformat(),
               files={p.name:digest(p) for p in dest.glob("*.csv")})
    write_json(dest/"environment.json", env)
    check(dest)

if __name__ == "__main__":
    main()
