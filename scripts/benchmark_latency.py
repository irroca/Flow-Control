"""GPU 3, one resident FP16 model and one prepared image per timed call."""
import csv
import gc
import json
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import step3_common as common
from scripts.eval_lora_val import AB2, ADAPTER, EULER, fingerprint, merged
from scripts.eval_move_heads import DAMPED, HEADS, OPTIONS
from scripts.eval_phase4_standard import CALLS, OUT, key
from flow_control.distill import control, field
from flow_control.heads import load_head
from flow_control.pipeline import FlowControlPipeline, Prepared

WARMUP, ROUNDS, SEED = 5, 20, 3578
ARMS = dict(split=dict(grid="split"), full=dict(grid="default", policy="full"),
            move={}, move_conv_retrain=OPTIONS["move_conv_retrain"],
            move_ab2_damped=dict(AB2, ab2_alpha=.5), move_ab2_conv=OPTIONS["move_ab2_conv"],
            move_lora=EULER, move_lora_ab2=AB2, full30={})
SMI = ["nvidia-smi", "-i", "3"]


def clients(expected):
    raw = subprocess.check_output(SMI + ["--query-compute-apps=pid", "--format=csv,noheader"], text=True)
    if len(raw.split()) != expected:
        raise RuntimeError(f"Expected {expected} GPU clients, got {raw!r}")


def monitor():
    fields = ["timestamp", "temperature.gpu", "clocks.current.sm", "clocks.current.graphics",
              "power.draw", "clocks_event_reasons.hw_thermal_slowdown",
              "clocks_event_reasons.sw_thermal_slowdown"]
    available = []
    for name in fields:
        for candidate in dict.fromkeys([name, name.replace("event", "throttle")]):
            if not subprocess.run(SMI + ["--query-gpu="+candidate, "--format=csv"],
                                  stdout=subprocess.DEVNULL).returncode:
                available.append(candidate)
                break
    return SMI + ["--query-gpu="+",".join(available), "--format=csv", "-l", "2"]


def full30(pipe, p):
    model = pipe.pipe
    scheduler = model.scheduler
    scheduler.set_timesteps(30, device=pipe.device)
    z = p.z0
    for t in scheduler.timesteps:
        v, _ = field(pipe, p, z, t, control(pipe, p, z, t))
        z = scheduler.step(v, t, z, return_dict=False)[0]
    vae = model.vae
    rgb = vae.decode(z / vae.config.scaling_factor + vae.config.shift_factor, return_dict=False)[0]
    if not (torch.isfinite(z).all() and torch.isfinite(rgb).all()):
        raise FloatingPointError("Nonfinite full30")
    return model.image_processor.postprocess(rgb, output_type="pil")[0]


def write(name, rows):
    with (OUT / f"latency_{name}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stats(x):
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return dict(median_ms=med, iqr_ms=q3-q1, mean_ms=np.mean(x), std_ms=np.std(x, ddof=1))


def thermal_counters():
    raw = subprocess.check_output(SMI + ["-q", "-d", "PERFORMANCE"], text=True)
    return {k: int(v) for k, v in re.findall(r"(SW|HW) Thermal Slowdown\s*:\s*(\d+) us", raw)}


def cool(arm):
    """Allow more thermal headroom for the long uninterrupted 30-step call."""
    limit = 62 if arm == "full30" else 69
    while True:
        temp = int(subprocess.check_output(SMI + ["--query-gpu=temperature.gpu",
                                                  "--format=csv,noheader,nounits"]))
        if temp <= limit:
            return temp
        time.sleep(1)


def measure(pipe, p, arm, kwargs):
    counts = [0, 0, 0]
    def counter(i):
        def count(*args):
            counts[i] += 1
        return count

    modules = [pipe.pipe.transformer, pipe.pipe.controlnet, kwargs.get("head")]
    hooks = [m.register_forward_pre_hook(counter(i)) for i, m in enumerate(modules) if m is not None]
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    try:
        start_c = cool(arm)
        clients(1)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = time.perf_counter()
        start.record()
        image = full30(pipe, p) if arm == "full30" else pipe.sample(p, **kwargs)
        end.record()
        torch.cuda.synchronize()
        ms = 1000 * (time.perf_counter()-before)
        peak = torch.cuda.max_memory_allocated()
        clients(1)
    finally:
        for hook in hooks:
            hook.remove()
    if counts != [*CALLS.get(arm, (6, 2)), len(kwargs.get("head_steps", []))]:
        raise ValueError((arm, counts))
    if image.mode != "RGB" or image.size != (pipe.config["resolution"],)*2:
        raise ValueError("Invalid image")
    return dict(ms=ms, start_c=start_c, cuda_ms=start.elapsed_time(end), peak_mib=peak/2**20, peak_gib=peak/2**30,
                n_dit=counts[0], n_control=counts[1], n_head=counts[2], image_hash=common.digest(image))


def transfer(p, device):
    return Prepared(*(x.to(device) for x in (p.z0, p.control, p.tokens, p.pooled)))


@torch.inference_mode()
def run():
    selection = json.loads((OUT / "step4b_selection.json").read_bytes())
    if fingerprint(ADAPTER) != selection["digest"]:
        raise ValueError("Wrong adapter")
    with (OUT / "final_phase4_rows.csv").open() as f:
        reference = {key(r): r["image_hash"] for r in csv.DictReader(f) if r["ref30"] == "True"}
    pipe = FlowControlPipeline()
    base = pipe.pipe.transformer
    lora = merged(ADAPTER).pipe.transformer.cpu()
    gc.collect()
    heads = {a: load_head(HEADS / (a+".safetensors"), "cpu") for a in ARMS if a in OPTIONS}
    if any(m.dtype != torch.float16 for m in (base, lora, pipe.pipe.controlnet, pipe.pipe.vae)):
        raise ValueError("Expected FP16")
    jobs = random.Random(SEED).sample(common.ref_jobs()[::2], WARMUP+ROUNDS)
    cache = []
    for case, seed in jobs:
        torch.cuda.synchronize()
        t = time.perf_counter()
        p = pipe.prepare(case, seed)
        torch.cuda.synchronize()
        elapsed = 1000*(time.perf_counter()-t)
        hashes = p.hashes()
        ref = json.loads((common.REF / case["id"] / str(seed) / "full30.json").read_bytes())
        if any(ref[k] != v for k, v in hashes.items()):
            raise ValueError("Unpaired input")
        cache.append((case["id"], seed, transfer(p, "cpu"), elapsed, hashes))
        del p

    rng = random.Random(SEED)
    rows = []
    for j, (name, seed, cached, prep, hashes) in enumerate(cache, 1-WARMUP):
        p = transfer(cached, "cuda")
        for pos, arm in enumerate(rng.sample(list(ARMS), len(ARMS)), 1):
            target = lora if arm.startswith("move_lora") else base
            if pipe.pipe.transformer is not target:
                pipe.pipe.transformer.cpu()
                pipe.pipe.transformer = target.cuda()
            kwargs = ARMS[arm].copy()
            if arm in heads:
                kwargs["head"] = heads[arm].cuda()
            data = measure(pipe, p, arm, kwargs)
            if arm in heads:
                heads[arm].cpu()
            expected = reference.get((name, seed, arm))
            if (arm != "move_lora_ab2" or expected) and data["image_hash"] != expected:
                raise ValueError(f"RGB mismatch {name} {seed} {arm}")
            if p.hashes() != hashes:
                raise ValueError("Input changed")
            row = dict(round=j, order=pos, id=name, seed=seed, arm=arm, prepare_ms=prep, **data)
            print(j, arm, round(data["ms"], 2), data["peak_gib"], flush=True)
            if j > 0:
                rows.append(row)
        del p
    write("samples", rows)
    baseline = np.median([r["ms"] for r in rows if r["arm"] == "full30"])
    summary = []
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        s = stats([r["ms"] for r in group])
        peak = max(r["peak_mib"] for r in group)
        summary.append(dict(arm=arm, n=len(group), **s, peak_mib=peak, peak_gib=peak/1024,
                            speedup_vs_full30=baseline/s["median_ms"]))
    write("summary", summary)
    return stats([item[3] for item in cache[WARMUP:]])


if __name__ == "__main__":
    clients(0)
    common.setup()
    backend = torch.backends.cuda
    env = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
               matmul_tf32=backend.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32,
               flash=backend.flash_sdp_enabled(), efficient=backend.mem_efficient_sdp_enabled(),
               math=backend.math_sdp_enabled(), warmup=WARMUP, rounds=ROUNDS, seed=SEED)
    env["thermal_before_us"] = thermal_counters()
    print(env, flush=True)
    path = OUT / "latency_thermal.csv"
    with path.open("w") as f:
        proc = subprocess.Popen(monitor(), stdout=f)
        try:
            env["prepare"] = run()
            if proc.poll() is not None:
                raise RuntimeError("Telemetry stopped")
        finally:
            proc.terminate()
            proc.wait()
    with path.open() as f:
        samples = list(csv.DictReader(f, skipinitialspace=True))
    thermal = [k for k in samples[0] if "thermal" in k]
    env["thermal_after_us"] = thermal_counters()
    env["thermal_samples"] = len(samples)
    env["thermal_exceptions"] = [r for r in samples if not thermal or any(r[k] != "Not Active" for k in thermal)]
    common.write_json(OUT / "latency_environment.json", env)
    if env["thermal_exceptions"] or env["thermal_before_us"] != env["thermal_after_us"]:
        raise RuntimeError("Check thermal exceptions in latency_environment.json")
    print(env)
