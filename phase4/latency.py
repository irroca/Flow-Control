"""Single-GPU P0 latency supplement. No stage-four lock or model updates.

CUDA_VISIBLE_DEVICES=0 python -m phase4.latency --tag p0
python -m phase4.latency --tag p0 --check  # local, requires the copied trace and timing directory
"""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import time

import cv2
import numpy as np
import torch

from phase2.design import load
from phase2.run import Block, model
from phase3 import bench
from phase3.core import condition, field, decode, digest, rgb_hash, write_json
from phase3.learner import TRAIN, load_head
from phase3.relocate import sample
from phase4.design import jobs, OUT, LOCK, CALLS
from phase4.run import signature
from scripts.generate import sha
from scripts.latency import gpu_clients

ARMS = ("split", "move_conv", "full", "full30")
ROUNDS, SEED = 5, 3578
HASHES = ("noise_hash", "condition_hash", "text_hash", "pooled_hash")
COUNTS = ("n_dit", "n_control", "n_head")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def inputs():
    require(signature() == json.loads(LOCK.read_bytes()), "P0 lock mismatch")
    case, seed = next(jobs())
    path = OUT/"trace"/f'{case["id"]}_{seed}.json'
    trace = json.loads(path.read_bytes())
    require(case["ref30"] and (trace["id"], trace["seed"], trace["lock"]) ==
            (case["id"], seed, digest(LOCK)), "Unexpected benchmark group")
    for k in HASHES:
        require(re.fullmatch("[0-9a-f]{64}", trace[k]), f"Invalid {k}")
    for arm in ARMS:
        ref = trace["arms"][arm]
        require(ref["calls"]==CALLS[arm] and re.fullmatch("[0-9a-f]{64}", ref["rgb"]),
                f"Invalid counts or RGB reference for {arm}")
        grid = ref["sigmas"]
        require(len(grid)==CALLS[arm][0]+1 and grid[0]==1 and grid[-1]==0
                and all(x>y for x,y in zip(grid,grid[1:])), f"Invalid sigma grid for {arm}")
    source = dict(case=case["id"], seed=seed, lock=digest(LOCK), trace_sha256=digest(path),
                  script=digest(__file__), bench=digest(bench.__file__), weights=digest(TRAIN/"conv.safetensors"),
                  arms=list(ARMS), rounds=ROUNDS, order_seed=SEED, **{k:trace[k] for k in HASHES})
    return case, seed, trace, source


def full30(b):
    """Same cached tensors and CFG as full, but a fresh default 30-step Euler grid."""
    sch = b.pipe.scheduler
    sch.set_timesteps(30, device="cuda")
    z = b.z
    for t in sch.timesteps:
        residual = condition(b, z, t)
        velocity = field(b, z, t, residual)[0]
        z = sch.step(velocity, t, z, return_dict=False)[0]
        del residual
    return decode(b, z)


def run_arm(b, arm, head):
    if arm in ("split", "full"):
        return bench.generate(b, arm, {}, None)
    if arm=="move_conv":
        return sample(b, arm, head)[0]
    if arm=="full30":
        return full30(b)
    raise ValueError(f"Unknown arm {arm}")


def check_input_tensors(b, trace):
    actual = (sha(b.z), sha(b.c), sha(b.tokens), sha(b.pooled))
    for key, value in zip(HASHES, actual, strict=True):
        require(value==trace[key]==b.hashes[key], f"Changed {key}")


def measure(b, arm, head, trace, counters):
    b.tensors.clear()
    counters[:] = [0,0,0]
    before = gpu_clients()
    require(before==1, f"{arm}: expected a single GPU client before timing, got {before}")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    image = run_arm(b, arm, head)
    torch.cuda.synchronize()
    seconds = time.perf_counter()-start
    peak = torch.cuda.max_memory_allocated()/2**30
    after = gpu_clients()
    require(after==1, f"{arm}: expected a single GPU client after timing, got {after}")
    ref = trace["arms"][arm]
    require(counters==ref["calls"]==CALLS[arm], f"{arm}: unexpected network forwards {counters}")
    require(b.pipe.scheduler.sigmas.tolist()==ref["sigmas"], f"{arm}: changed scheduler grid")
    require(image.mode=="RGB" and image.size==(b.size,b.size), f"{arm}: invalid output shape")
    actual = rgb_hash(image)
    require(actual==ref["rgb"], f"{arm}: RGB mismatch against P0 reference")
    check_input_tensors(b, trace)
    return dict(arm=arm, id=b.case["id"], seed=b.seed, seconds=seconds, peak_gib=peak,
                clients_before=before, clients_after=after, image_hash=actual, **dict(zip(COUNTS,counters)))


def validate(row, trace):
    arm = row["arm"]
    require(row["id"]==trace["id"] and int(row["seed"])==trace["seed"], f"{arm}: wrong group")
    require(int(row["clients_before"])==int(row["clients_after"])==1, f"{arm}: concurrent GPU user")
    require([int(row[k]) for k in COUNTS]==CALLS[arm], f"{arm}: incorrect number of forwards")
    require(row["image_hash"]==trace["arms"][arm]["rgb"], f"{arm}: pixel hash mismatch")
    for k in ("seconds","peak_gib"):
        require(0<float(row[k])<float("inf"), f"{arm}: invalid {k}")


def stats(rows, trace):
    order = [(int(r["round"]),int(r["order"]),r["arm"]) for r in rows]
    require(order==list(bench.orders(ARMS, ROUNDS, SEED)), "Incomplete or reordered timing rounds")
    for r in rows:
        validate(r,trace)
    times = {a:np.array([float(r["seconds"]) for r in rows if r["arm"]==a]) for a in ARMS}
    result = []
    for arm,x in times.items():
        peak = max(float(r["peak_gib"]) for r in rows if r["arm"]==arm)
        result.append(dict(arm=arm, n=ROUNDS, median_s=np.median(x), min_s=x.min(), max_s=x.max(),
                           peak_gib=peak, speedup_vs_full30=np.median(times["full30"])/np.median(x),
                           paired_saving_vs_full30=np.median(1-x/times["full30"]),
                           paired_saving_vs_full=np.median(1-x/times["full"]),
                           paired_delta_vs_split_ms=1000*np.median(x-times["split"])))
    return result


def check(dest):
    """Recompute all summaries using the copied timings and the original P0 hashes, without CUDA."""
    _,_,trace,source = inputs()
    env = json.loads((dest/"environment.json").read_bytes())
    require(env["status"]=="complete" and all(env[k]==v for k,v in source.items()), "Wrong provenance")
    require(env["files"]=={name:digest(dest/name) for name in ("raw.csv","summary.csv")}, "CSV hash mismatch")
    require([r["arm"] for r in env["warmup"]]==list(ARMS), "Missing warmup")
    for row in env["warmup"]:
        validate(row,trace)
    with (dest/"raw.csv").open(newline="") as f:
        summary = stats(list(csv.DictReader(f)),trace)
    with (dest/"summary.csv").open(newline="") as f:
        for got,expected in zip(csv.DictReader(f),summary,strict=True):
            require(got.keys()==expected.keys() and got["arm"]==expected["arm"], "Invalid summary schema")
            for k,v in expected.items():
                if k!="arm":
                    np.testing.assert_allclose(float(got[k]), v, atol=1e-12, rtol=1e-12, equal_nan=False)
            print(got)
    print(f"Verified {ROUNDS*len(ARMS)} timings against the P0 trace.")


@torch.inference_mode()
def benchmark(dest):
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES","")
    require(gpu.isdigit() and gpu_clients()==0, "Select an idle physical GPU via CUDA_VISIBLE_DEVICES")
    case,seed,trace,source = inputs()
    dest.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    cfg,_ = load()
    head = load_head("conv","cuda")
    b = Block(model(),cfg,case,seed)
    check_input_tensors(b,trace)
    driver = subprocess.check_output(["nvidia-smi","-i",gpu,"--query-gpu=driver_version",
                                      "--format=csv,noheader,nounits"],text=True).strip()
    env = dict(**source, status="incomplete", start_utc=datetime.now(timezone.utc).isoformat(),
               driver=driver, device=torch.cuda.get_device_name(), gpu=gpu, pytorch=str(torch.__version__),
               cuda=torch.version.cuda, dtype=str(b.z.dtype), resolution=b.size, cpu_threads=2,
               batch=1, cfg=cfg["cfg"], control=cfg["control"],
               timed="Scheduler reset to PIL with CUDA synchronization and forward counters. "
                     "Initial noise, control latent and text prepared once. Conv head resident.",
               warmup=[])
    write_json(dest/"environment.json",env)
    counters = [0,0,0]

    def count(i):
        def hook(*_):
            counters[i] += 1
        return hook

    modules = (b.pipe.transformer,b.pipe.controlnet,head)
    hooks = [m.register_forward_pre_hook(count(j)) for j,m in enumerate(modules)]
    rows = []
    try:
        for arm in ARMS:
            env["warmup"].append(measure(b,arm,head,trace,counters))
            print("Warmup matched",arm,flush=True)
        write_json(dest/"environment.json",env)
        with (dest/"raw.csv").open("x",newline="") as f:
            for j,pos,arm in bench.orders(ARMS,ROUNDS,SEED):
                row = dict(round=j,order=pos,**measure(b,arm,head,trace,counters))
                bench.append(f,row)
                rows.append(row)
                print(f"{j}/{ROUNDS}  {arm}  {row['seconds']:.4f} s  {row['peak_gib']:.2f} GiB",flush=True)
    finally:
        for h in hooks:
            h.remove()
    with (dest/"summary.csv").open("x",newline="") as f:
        for row in stats(rows,trace):
            bench.append(f,row)
    env.update(status="complete", end_utc=datetime.now(timezone.utc).isoformat(),
               files={name:digest(dest/name) for name in ("raw.csv","summary.csv")})
    write_json(dest/"environment.json",env)
    check(dest)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag",default="p0")
    parser.add_argument("--check",action="store_true",help="Check completed measurements locally, without generation")
    args = parser.parse_args()
    if not args.tag or Path(args.tag).name!=args.tag or args.tag in (".",".."):
        parser.error("Use a single new directory name")
    target = OUT/"latency"/args.tag
    if args.check:
        check(target)
    else:
        benchmark(target)
