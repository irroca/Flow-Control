"""Train move/hold LoRA from cached full30 trajectories, with an optional smoke run."""

import argparse
import gc
import math
import random
import time
from pathlib import Path
import sys

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import step3_common as common
from flow_control.distill import LOSS_WEIGHTS, prefix_schedule, attach_lora, move_nodes, teacher_jobs, trajectory_loss
from flow_control.pipeline import FlowControlPipeline, Prepared


def inputs(pipe, job):
    _, case, seed, path = job
    p = pipe.prepare(case, seed)
    with safe_open(path, framework="pt", device="cuda") as f:
        target = f.get_tensor("target")
        if (f.metadata() != p.hashes() or not torch.equal(f.get_tensor("nodes"), move_nodes(pipe))
                or not torch.equal(target[0], p.z0) or not torch.equal(target[6], f.get_tensor("final"))):
            raise ValueError(f"Unpaired teacher {path}")
    # Inference tensors cannot be saved for backward by checkpointed layers.
    return Prepared(p.z0.clone(), p.control.clone(), p.tokens.clone(), p.pooled.clone()), target


def update_lr(base, update, total, warmup):
    if update <= warmup:
        return base * update / warmup
    progress = (update - warmup) / max(1, total - warmup)
    return base * (.55 + .45 * math.cos(math.pi * progress))


def prepared_on(p, device):
    return Prepared(*(t.to(device) for t in (p.z0, p.control, p.tokens, p.pooled)))


def train(args, jobs):
    import lpips

    rng = random.Random(6717)
    torch.manual_seed(6717)
    pipe = FlowControlPipeline()
    params = attach_lora(pipe)
    perceptual = lpips.LPIPS(net="vgg").cuda().requires_grad_(False).eval()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=.01)
    history = []
    calls = []
    hook = pipe.pipe.controlnet.register_forward_pre_hook(
        lambda module, a, kw: calls.append(float(kw["timestep"][0])), with_kwargs=True)
    expected = (move_nodes(pipe)[[0, 4]]*1000).tolist()
    torch.cuda.reset_peak_memory_stats()
    schedule = prefix_schedule(random.Random(6718))
    cache = []
    for job in jobs[:min(len(jobs), args.steps)]:
        p, target = inputs(pipe, job)
        cache.append((prepared_on(p, "cpu"), target.cpu()))
    print("Cached", len(cache), flush=True)
    for i in range(args.steps):
        torch.cuda.synchronize()
        start = time.perf_counter()
        if i % len(cache) == 0:
            rng.shuffle(cache)
        cpu_p, cpu_target = cache[i % len(cache)]
        p, target = prepared_on(cpu_p, "cuda"), cpu_target.cuda()
        k = next(schedule)
        if i % args.grad_accum == 0:
            opt.zero_grad(set_to_none=True)
            update = i // args.grad_accum + 1
            lr = update_lr(args.lr, update, args.steps // args.grad_accum, args.warmup_updates)
            for group in opt.param_groups:
                group["lr"] = lr
        origin = tuple(rng.randrange(d-63) for d in target.shape[-2:])
        if i == 0:
            probe = k, origin
        calls.clear()
        parts = trajectory_loss(pipe, p, target, perceptual, k, origin)
        loss = sum(parts.values())
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite loss")
        (loss / args.grad_accum).backward()
        if calls != expected or any(param.grad is None for param in params):
            raise RuntimeError(f"Invalid gradients or refreshes: {calls}")
        norm = None
        if (i+1) % args.grad_accum == 0:
            norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True).item()
            opt.step()
        if (i+1) % args.save_every == 0:
            pipe.pipe.transformer.save_pretrained(args.output / f"ckpt_{i+1:04d}", safe_serialization=True)
        torch.cuda.synchronize()
        row = dict(step=i+1, seconds=time.perf_counter()-start, grad_norm=norm, update=update, lr=lr,
                   loss=loss.item(), k=k, origin=origin, control_times=list(calls),
                   parts={name: v.item() for name, v in parts.items()})
        history.append(row)
        print(row, flush=True)
    hook.remove()
    report = dict(history=history, weights=LOSS_WEIGHTS, lr=args.lr, parameters=sum(x.numel() for x in params),
                  peak_gib=torch.cuda.max_memory_allocated()/2**30,
                  reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                  seconds_per_step=sum(r["seconds"] for r in history)/len(history))
    if args.smoke:
        with torch.no_grad():
            after = trajectory_loss(pipe, p, target, perceptual, *probe)
            report.update(photo=jobs[0][1]["id"], before=history[0]["loss"],
                          after=sum(after.values()).item())
    pipe.pipe.transformer.save_pretrained(args.output, safe_serialization=True)
    common.write_json(args.output / "telemetry.json", report)
    return report


def main(args):
    jobs = [job for job in teacher_jobs(train_count=args.train_count) if job[0] == "train"]
    if args.grad_accum <= 0 or args.grad_accum % 4 or args.steps <= 0 or args.steps % args.grad_accum:
        raise ValueError("Require complete accumulation windows of 4 or a multiple of 4")
    if args.save_every <= 0 or args.save_every % args.grad_accum or args.warmup_updates < 0:
        raise ValueError("Invalid checkpoint interval or warmup")
    report = train(args, jobs[:1] if args.smoke else jobs)
    if args.smoke:
        gc.collect()
        torch.cuda.empty_cache()
        pipe = FlowControlPipeline(adapter_path=args.output)
        _, case, seed, _ = jobs[0]
        image = pipe.sample(pipe.prepare(case, seed))
        if pipe.pipe.transformer.dtype != torch.float16 or pipe.last_counts != (6, 2):
            raise RuntimeError("Invalid merged sample")
        image.save(args.output / "merged.png")
        report.update(merged_hash=common.digest(image), counts=pipe.last_counts, dtype="float16")
        common.write_json(args.output / "telemetry.json", report)
        print("Merged FP16", report["merged_hash"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=576)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--warmup-updates", type=int, default=12)
    parser.add_argument("--save-every", type=int, default=144)
    parser.add_argument("--train-count", type=int, default=192)
    parser.add_argument("--smoke", action="store_true", help="Overfit one photo and verify merged inference")
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--output", type=Path, required=True)
    common.setup()
    main(parser.parse_args())
