"""Disjoint supervision and SD3 move-grid distillation."""

import json
import random
from pathlib import Path

import torch

from .schedules import refresh_indices


def load_disjoint_splits(root):
    def cases(name, split=None):
        rows = json.loads((Path(root) / "data" / name / "cases.json").read_bytes())
        return [r for r in rows if split is None or r["split"] == split]

    groups = [cases("phase2", "test"), cases("phase3", "train"),
              cases("phase2", "dev"), cases("phase3", "val"),
              cases("phase3", "test"), cases("phase3_grid"), cases("phase4")]
    if list(map(len, groups)) != [304, 48, 16, 8, 32, 32, 200]:
        raise ValueError("Unexpected manifest sizes")
    train, val = groups[0] + groups[1], groups[2] + groups[3]
    for key in ("id", "rgb_sha256", "prompt"):
        a, b, held = ({c[key] for c in rows} for rows in (train, val, sum(groups[4:], [])))
        if a & b or (a | b) & held:
            raise ValueError(f"Split overlap in {key}")
    random.Random(93821).shuffle(train)
    return train, val


def move_nodes(pipe):
    nodes = torch.tensor(pipe._grid("move", "euler"), device=pipe.device)
    if refresh_indices(nodes.tolist()) != (0, 4):
        raise ValueError("Unexpected move refresh schedule")
    return nodes


@torch.no_grad()
def control(pipe, p, z, t):
    cn = pipe.pipe.controlnet
    return cn(hidden_states=torch.cat([z, z]), timestep=t.expand(2),
              encoder_hidden_states=None if cn.config.joint_attention_dim is None else p.tokens,
              pooled_projections=(torch.zeros_like(p.pooled)
                                  if cn.config.force_zeros_for_pooled_projection else p.pooled),
              controlnet_cond=p.control, conditioning_scale=.8, return_dict=False)[0]


def field(pipe, p, z, t, carry):
    model = pipe.pipe.transformer
    dtype = model.pos_embed.proj.weight.dtype
    raw = model(hidden_states=torch.cat([z, z]).to(dtype), timestep=t.expand(2),
                encoder_hidden_states=p.tokens.to(dtype), pooled_projections=p.pooled.to(dtype),
                block_controlnet_hidden_states=[r.to(dtype) for r in carry], return_dict=False)[0]
    neg, pos = raw.chunk(2)
    return neg + 4.5 * (pos - neg), pos


def teacher_jobs(root=".", train_count=192):
    if not 48 <= train_count <= 352:
        raise ValueError("Need all 48 Phase 3 training photos")
    train, val = load_disjoint_splits(root)
    seeds = {}
    phase3 = set()
    for name, offset in (("phase2", 61453), ("phase3", 93821)):
        cases = json.loads((Path(root) / "data" / name / "cases.json").read_bytes())
        for i, case in enumerate(cases):
            seeds[case["id"]] = offset + i
            if name == "phase3":
                phase3.add(case["id"])
    subset = [c for c in train if c["id"] in phase3]
    subset += [c for c in train if c["id"] not in phase3][:train_count-48]
    random.Random(6717).shuffle(subset)
    for split, cases in (("train", subset), ("val", val)):
        for case in cases:
            seed = seeds[case["id"]]
            path = Path(root) / "runs/step4/teacher_cache" / split / f"{case['id']}_{seed}.safetensors"
            yield split, case, seed, path


def interpolate(sigmas, states, nodes):
    """Linear interpolation in shifted sigma, preserving both endpoints exactly."""
    from .schedules import validate_grid

    validate_grid(sigmas)
    validate_grid(nodes)
    if len(states) != len(sigmas):
        raise ValueError("Missing teacher states")
    out = [states[0].float()]
    i = 0
    for node in nodes[1:-1]:
        while sigmas[i+1] > node:
            i += 1
        weight = (sigmas[i] - node) / (sigmas[i] - sigmas[i+1])
        out.append(torch.lerp(states[i].float(), states[i+1].float(), weight))
    return torch.stack([*out, states[-1].float()])


@torch.inference_mode()
def full30(pipe, p):
    scheduler = pipe.pipe.scheduler
    scheduler.set_timesteps(30, device=pipe.device)
    states = [p.z0]
    for t in scheduler.timesteps:
        z = states[-1]
        v, _ = field(pipe, p, z, t, control(pipe, p, z, t))
        states.append(scheduler.step(v, t, z, return_dict=False)[0])
    nodes = move_nodes(pipe)
    target = interpolate(scheduler.sigmas.tolist(), states, nodes.tolist())
    if not (torch.equal(target[0], p.z0) and torch.equal(target[6], states[30])
            and torch.isfinite(target).all()):
        raise FloatingPointError("Invalid teacher trajectory")
    return dict(target=target, nodes=nodes, final=states[-1])


def attach_lora(pipe):
    """Keep the frozen DiT BF16 and train only FP32 low-rank projections."""
    from functools import partial

    from peft import LoraConfig, get_peft_model
    from torch.utils.checkpoint import checkpoint

    model = pipe.pipe.transformer.to(torch.bfloat16).requires_grad_(False)
    targets = []
    for i, block in enumerate(model.transformer_blocks):
        names = {name for name, m in block.named_modules() if isinstance(m, torch.nn.Linear)}
        expected = {"attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0",
                    "ff.net.0.proj", "ff.net.2"}
        if i in model.config.dual_attention_layers:
            expected.update({"attn2.to_q", "attn2.to_k", "attn2.to_v", "attn2.to_out.0"})
        actual = {n for n in names if n.startswith(("attn.", "attn2.", "ff."))}
        selected = {n for n in actual if n.startswith(("attn.to_q", "attn.to_k", "attn.to_v",
                                                        "attn.to_out.", "attn2.", "ff."))}
        if selected != expected:
            raise ValueError(f"Unexpected projections in block {i}: {selected}")
        targets.extend(f"transformer_blocks.{i}.{n}" for n in sorted(selected))
    if len(targets) != 196:
        raise ValueError("Expected 24 SD3.5M blocks and 13 dual-attention blocks")
    model.enable_gradient_checkpointing(gradient_checkpointing_func=partial(checkpoint, use_reentrant=False))
    adapter = get_peft_model(model, LoraConfig(r=16, lora_alpha=16, target_modules=targets))
    pipe.pipe.transformer = adapter
    params = []
    for name, param in adapter.named_parameters():
        if param.requires_grad:
            if "lora_" not in name or param.dtype != torch.float32:
                raise ValueError(f"Unexpected trainable parameter {name}, {param.dtype}")
            params.append(param)
    if len(params) != 2 * len(targets) or not model.gradient_checkpointing:
        raise RuntimeError("Adapter or checkpointing incomplete")
    adapter.train()
    return params


def differences(x):
    return x.diff(dim=-1), x.diff(dim=-2)


def sobel(x):
    import torch.nn.functional as F

    kernel = x.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8
    weights = torch.stack([kernel, kernel.T])[:, None]
    return F.conv2d(x.flatten(0, 1)[:, None], weights)


def crop_losses(vae, perceptual, pred, target, origin):
    import torch.nn.functional as F

    top, left = origin

    def decode(z):
        crop = z[:, :, top:top+64, left:left+64]
        z = crop.to(vae.dtype) / vae.config.scaling_factor + vae.config.shift_factor
        return vae.decode(z, return_dict=False)[0].float().clamp(-1, 1)

    with torch.no_grad():
        reference = decode(target)
    rgb = decode(pred)
    if rgb.shape[-2:] != (512, 512):
        raise ValueError("Expected a 512px crop")
    return dict(lpips=perceptual(rgb, reference).mean(), pixel=F.l1_loss(rgb, reference),
                sobel=F.l1_loss(sobel(rgb), sobel(reference)))


# Sobel responses are small after the /8 kernel normalization.
LOSS_WEIGHTS = dict(prefix=.35, intermediate=.35, endpoint=.80, gradient=.40,
                    lpips=.80, pixel=.25, sobel=1.5)


def velocity_loss(start, predicted, target, h):
    pred_v = (start.float() - predicted.float()) / h
    tgt_v = (start.float() - target.float()) / h
    return ((pred_v - tgt_v).square() + 1e-4).sqrt().mean()


def prefix_schedule(rng):
    while True:
        yield from rng.sample(range(4), 4)


def trajectory_loss(pipe, p, target, perceptual, k, origin, weights=LOSS_WEIGHTS):
    """One sampled prefix recomputation and a differentiable two-step tail."""
    import torch.nn.functional as F

    nodes = move_nodes(pipe)
    h = nodes[:-1] - nodes[1:]

    def step(z, i, carry):
        v, _ = field(pipe, p, z, nodes[i]*1000, carry)
        return (z.float() - h[i] * v.to(p.z0.dtype)).to(p.z0.dtype)

    with torch.no_grad():
        z = p.z0
        c0 = control(pipe, p, z, nodes[0]*1000)
        for i in range(4):
            if i == k:
                prefix = z
            z = step(z, i, c0)
        c4 = control(pipe, p, z, nodes[4]*1000)
    next_z = step(prefix, k, c0)
    z5 = step(z, 4, c4)
    z6 = step(z5, 5, c4).float()
    end = target[6]
    losses = dict(prefix=velocity_loss(prefix, next_z, target[k+1], h[k]),
                  intermediate=velocity_loss(z, z5, target[5], h[4]),
                  endpoint=((z6-end).square()+1e-6).sqrt().mean(),
                  gradient=sum(F.l1_loss(x, y) for x, y in zip(differences(z6), differences(end))))
    losses.update(crop_losses(pipe.pipe.vae, perceptual, z6, end, origin))
    return {name: weights[name] * value for name, value in losses.items()}
