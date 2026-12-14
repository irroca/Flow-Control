"""Benchmark one validation image, batch one, on one GPU after both heads are trained.

From the project root: CUDA_VISIBLE_DEVICES=0 python -m phase3.bench
The original timing excludes input preparation, loading, I/O and quality scoring.
CUDA events measure correct(head, x) in a separate experiment after generation.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
from hashlib import sha256
import os
from pathlib import Path
import platform
import random
import subprocess
import time

import cv2
import numpy as np
import torch

from phase2.run import Block, model
from phase3.collect import prefix, finish, version
from phase3.core import OUT, condition, field, decode, rgb_hash, digest, write_json
from phase3.data import jobs, load
from scripts.latency import gpu_clients

ARMS = ("hold", "split", "linear", "conv", "full")
HEADS = ("linear", "conv")
ORDER_SEED = 3578


def orders(arms, rounds, seed):
    rng = random.Random(seed)
    for j in range(1, rounds+1):
        for pos, arm in enumerate(rng.sample(arms, len(arms)), 1):
            yield j, pos, arm


def reset(b):
    b.tensors.clear()
    b.pipe.scheduler.set_timesteps(6, device="cuda")


def generate(b, arm, heads, correct):
    """Always start with the initial latent and a fresh scheduler. No cross-arm prefix reuse."""
    reset(b)
    if arm == "full":
        scheduler = b.pipe.scheduler
        z = b.z
        for t in scheduler.timesteps:
            residual = condition(b, z, t)
            velocity = field(b, z, t, residual)[0]
            z = scheduler.step(velocity, t, z, return_dict=False)[0]
            del residual
        return decode(b, z)
    x, carry = prefix(b)
    velocity = correct(heads[arm], x) if arm in HEADS else x["v"]
    return finish(b, x["z"], velocity, carry, split=arm=="split")


def warmup(b, heads, correct):
    """Count actual forwards on untimed passes, then remove instrumentation."""
    calls = Counter()

    def count(name):
        def hook(module, inputs):
            calls[name] += 1
        return hook

    hooks = [b.pipe.transformer.register_forward_pre_hook(count("n_dit")),
             b.pipe.controlnet.register_forward_pre_hook(count("n_control"))]
    reference = {}
    try:
        for arm in ARMS:
            calls.clear()
            im = generate(b, arm, heads, correct)
            if calls != Counter(n_dit=6, n_control=6 if arm=="full" else 2):
                raise ValueError(f"Unexpected {arm} network counts {calls}")
            if im.size != (b.size, b.size) or im.mode != "RGB" or np.asarray(im).std() < 1.:
                raise ValueError(f"Invalid warmup image for {arm}")
            reference[arm] = dict(calls, image_hash=rgb_hash(im))
    finally:
        for hook in hooks:
            hook.remove()
    return reference


def append(stream, row):
    writer = csv.DictWriter(stream, list(row))
    if stream.tell()==0:
        writer.writeheader()
    writer.writerow(row)
    stream.flush()


def validate_clients(before, after, shared):
    if min(before,after)<1 or (not shared and max(before,after)>1):
        raise RuntimeError(f"Unexpected GPU clients ({before}, {after}), no completed report")


def clock_generations(b, heads, correct, reference, dest, args):
    rows = []
    with (dest/"raw.csv").open("x", newline="") as f:
        for j, pos, arm in orders(ARMS, args.rounds, ORDER_SEED):
            before = gpu_clients()
            validate_clients(before,before,args.shared)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            im = generate(b, arm, heads, correct)
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-start
            peak = torch.cuda.max_memory_allocated()/2**30
            after = gpu_clients()
            if rgb_hash(im) != reference[arm]["image_hash"]:
                raise ValueError(f"Repeated image differs from warmup in round {j}, arm {arm}")
            row = dict(round=j, order=pos, arm=arm, id=b.case["id"], seed=b.seed,
                       seconds=elapsed, peak_gib=peak, clients_before=before, clients_after=after,
                       **reference[arm])
            append(f,row)
            validate_clients(before,after,args.shared)
            rows.append(row)
            print(f"Round {j}  {arm:<6s}  {elapsed:.4f} s  {peak:.2f} GiB", flush=True)
    return rows


def clock_heads(b, heads, correct, dest, args):
    """Event intervals include feature processing, head inference and velocity addition only."""
    reset(b)
    x, carry = prefix(b)
    del carry
    snapshot = {k:v.clone() for k,v in x.items()}
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for arm in HEADS:
        for _ in range(10):
            correct(heads[arm], x)
    # Materialize the CUDA events before any measured interval.
    start.record()
    stop.record()
    stop.synchronize()
    rows = []
    with (dest/"heads.csv").open("x",newline="") as f:
        for j,pos,arm in orders(HEADS, args.head_rounds, ORDER_SEED+1):
            before = gpu_clients()
            validate_clients(before,before,args.shared)
            torch.cuda.synchronize()
            start.record()
            for _ in range(args.repeats):
                v = correct(heads[arm], x)
            stop.record()
            stop.synchronize()
            total = start.elapsed_time(stop)
            after = gpu_clients()
            if not torch.isfinite(v).all() or v.shape != x["v"].shape or not (0 < total < float("inf")):
                raise ValueError("Invalid correction output or duration")
            row = dict(round=j, order=pos, arm=arm, repeats=args.repeats, total_ms=total,
                       ms_per_call=total/args.repeats, clients_before=before, clients_after=after)
            append(f,row)
            validate_clients(before,after,args.shared)
            rows.append(row)
    if any(not torch.equal(x[k],original) for k,original in snapshot.items()):
        raise ValueError("The correction modified the input features")
    return rows


def aggregate(rows, arms, rounds, metric):
    table = {(r["round"],r["arm"]):r for r in rows}
    expected = {(j,a) for j in range(1,rounds+1) for a in arms}
    if len(rows)!=len(expected) or set(table)!=expected:
        raise ValueError(f"Incomplete or repeated {metric} measurements")
    values = {a:np.array([table[j,a][metric] for j in range(1,rounds+1)]) for a in arms}
    result = []
    for a,x in values.items():
        if not np.isfinite(x).all() or x.min()<=0:
            raise ValueError(f"Invalid time for {a}")
        clients = [int(r[k]) for r in rows if r["arm"]==a for k in ("clients_before","clients_after")]
        row = dict(arm=a,n=rounds,unit=metric,median=np.median(x),p90=np.quantile(x,.9),
                   min=x.min(),max=x.max(),clients_min=min(clients),clients_max=max(clients))
        if metric=="seconds":
            row.update(peak_gib=max(r["peak_gib"] for r in rows if r["arm"]==a),
                       median_paired_saving_vs_full=np.median(1-x/values["full"]),
                       median_paired_delta_vs_hold_ms=np.median(x-values["hold"])*1000,
                       faster_than_full=int((x<values["full"]).sum()))
        result.append(row)
    return result


def head_info(head):
    info = {"type":type(head).__name__}
    if isinstance(head, torch.nn.Module):
        head.eval()
        info["parameters"] = sum(p.numel() for p in head.parameters())
        h = sha256()
        for key,t in sorted(head.state_dict().items()):
            h.update(str((key,tuple(t.shape),str(t.dtype))).encode())
            h.update(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        info["state_sha256"] = h.hexdigest()
    return info


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rounds",type=int,default=7)
    ap.add_argument("--head-rounds",type=int,default=15)
    ap.add_argument("--repeats",type=int,default=20,help="Corrections per CUDA event interval")
    ap.add_argument("--shared",action="store_true",help="Allow and label concurrent GPU use")
    ap.add_argument("--tag",help="Optional new subdirectory under results/phase3/bench for a repeat run")
    args = ap.parse_args()
    if min(args.rounds,args.head_rounds,args.repeats)<1:
        ap.error("Measurement counts must be positive")
    dest = OUT/"bench"
    if args.tag:
        if Path(args.tag).name!=args.tag or args.tag in (".",".."):
            ap.error("Use a single subdirectory name for --tag")
        dest = dest/args.tag
    if any((dest/name).exists() for name in ("environment.json","raw.csv","heads.csv","summary.csv","heads_summary.csv")):
        ap.error("Benchmark output already exists. Use --tag to keep repeated measurements separate.")
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES","")
    if not gpu.isdigit():
        ap.error("Set CUDA_VISIBLE_DEVICES to one physical GPU number")
    if not args.shared and gpu_clients():
        raise SystemExit("GPU already in use. Choose an idle device or use --shared.")
    from phase3.learner import TRAIN, load_head, correct

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    cfg,_ = load()
    case,seed = next(jobs("val"))
    heads = {a:load_head(a,device="cuda") for a in HEADS}
    metadata = {name:head_info(head) for name,head in heads.items()}
    for name, info in metadata.items():
        info["weights_sha256"] = digest(TRAIN/(name+".safetensors"))
        info["checkpoint_metadata_sha256"] = digest(TRAIN/(name+".json"))
    b = Block(model(),cfg,case,seed)
    driver = subprocess.check_output(["nvidia-smi","-i",gpu,"--query-gpu=driver_version",
                                      "--format=csv,noheader,nounits"],text=True).strip()
    env = dict(status="incomplete", start_utc=datetime.now(timezone.utc).isoformat(), args=vars(args),
               gpu=gpu, device=torch.cuda.get_device_name(), driver=driver, pytorch=str(torch.__version__),
               cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), python=platform.python_version(),
               cpu_threads=torch.get_num_threads(), dtype=str(b.z.dtype), resolution=b.size, batch=1,
               cfg=cfg["cfg"], control=cfg["control"], sigmas=b.ss, case=case["id"], seed=seed, **b.hashes,
               arms=ARMS, order_seed=ORDER_SEED, version=version(cfg), heads=metadata,
               bench_sha256=digest(__file__), learner_sha256=digest("phase3/learner.py"),
               generation="Synchronized wall seconds including schedule reset, all six evaluations, VAE decode and PIL. "
                          "Text, control latent and noise prepared once. Both heads stay resident.",
               correction="Separate CUDA event groups of repeated correct(head,x) on fixed step-5 features, ms per call.")
    write_json(dest/"environment.json",env)
    reference = warmup(b,heads,correct)
    raw = clock_generations(b,heads,correct,reference,dest,args)
    micro = clock_heads(b,heads,correct,dest,args)
    timings = aggregate(raw,ARMS,args.rounds,"seconds")
    micro_timings = aggregate(micro,HEADS,args.head_rounds,"ms_per_call")
    for file,rows in (("summary.csv",timings),("heads_summary.csv",micro_timings)):
        with (dest/file).open("x",newline="") as f:
            for row in rows:
                append(f,row)
                print(row)
    env.update(status="complete", end_utc=datetime.now(timezone.utc).isoformat(), warmup=reference,
               files={p.name:digest(p) for p in dest.glob("*.csv")})
    write_json(dest/"environment.json",env)


if __name__=="__main__":
    main()
