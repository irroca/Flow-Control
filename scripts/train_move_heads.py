"""Collect move-grid held4 targets and fit residual velocity heads."""

import json
from pathlib import Path
import sys

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import step3_common as common
from flow_control.distill import control, field, load_disjoint_splits, move_nodes
from flow_control.heads import VelocityHead, features, save_head
from flow_control.pipeline import FlowControlPipeline, ab2_velocity

CACHE = Path("runs/step4/head_cache")
HEADS = common.OUT / "heads"
ARMS = {
    "move_linear_retrain": ("scalar", [5]),
    "move_point_retrain": ("point", [5]),
    "move_conv_retrain": ("spatial", [5]),
    "move_spatial_t": ("spatial_t", [3, 4, 5]),
    "move_ab2_conv": ("spatial", [5]),
}


@torch.inference_mode()
def rollout(pipe, p, nodes, damped):
    z, prev = p.z0, None
    ss = nodes.tolist()
    data = {}
    for i in range(6):
        h = ss[i] - ss[i+1]
        t = nodes[i] * 1000
        if i in (0, 4):
            carry = control(pipe, p, z, t)
        v, pos = field(pipe, p, z, t, carry)
        if i >= (5 if damped else 3):
            total = v.float()
            for j in range(1, 4):
                u = (z.float() - total * (h / 4)).to(z.dtype)
                sub = nodes.new_tensor((ss[i] - h * j / 4) * 1000)
                total = total + field(pipe, p, u, sub, carry)[0].float()
            prefix = "ab2" if damped else str(i)
            data[prefix+"x"] = features(dict(z=z, v=v, pos=pos, prev=prev, control=p.control[1:]))
            data[prefix+"y"] = total / 4 - v.float()
        if damped and prev is not None:
            z = (z.float() - h * ab2_velocity(v, prev, h, prev_h, .5)).to(z.dtype)
        else:
            z = (z.float() + (nodes[i+1] - nodes[i]) * v).to(v.dtype)
        prev, prev_h = v, h
    return data


def collect():
    load_disjoint_splits(".")
    cases = json.loads(Path("data/phase3/cases.json").read_bytes())
    pipe = FlowControlPipeline()
    nodes = move_nodes(pipe)
    paths = {"train": [], "val": []}
    for i, c in enumerate(cases):
        if c["split"] not in paths:
            continue
        seed = 93821 + i
        path = CACHE / c["split"] / f"{c['id']}_{seed}.safetensors"
        paths[c["split"]].append(path)
        if not path.exists():
            p = pipe.prepare(c, seed)
            data = rollout(pipe, p, nodes, False) | rollout(pipe, p, nodes, True)
            if not all(torch.isfinite(t).all() for t in data.values()):
                raise FloatingPointError(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            save_file(data, str(tmp))
            tmp.replace(path)
            print(i, path, flush=True)
    return paths, nodes.tolist()


@torch.no_grad()
def least_squares(net, x, y):
    if net.kind == "scalar":
        a = x.unflatten(1, (5, 16)).transpose(0, 1).reshape(5, -1).double()
        b = y.reshape(1, -1).double()
        net.coeff.copy_(torch.linalg.solve(a @ a.T, a @ b.T).flatten())
    else:
        a = x.transpose(0, 1).reshape(80, -1).double()
        a = torch.cat([a, torch.ones_like(a[:1])])
        b = y.transpose(0, 1).reshape(16, -1).double()
        beta = torch.linalg.solve(a @ a.T, a @ b.T).T
        net.net[0].weight.copy_(beta[:, :-1, None, None])
        net.net[0].bias.copy_(beta[:, -1])


def fit(arm, paths, nodes):
    kind, steps = ARMS[arm]
    torch.manual_seed(6717)
    net = VelocityHead(kind, width=48).cuda()
    path = HEADS / (arm + ".safetensors")

    def dataset(files):
        rows = [load_file(str(f)) for f in files]
        return [torch.stack([torch.cat([r[("ab2" if arm == "move_ab2_conv" else str(i))+k]
                                        for r in rows]) for i in steps]).cuda() for k in "xy"]

    x, y = dataset(paths["train"])
    u, w = dataset(paths["val"])
    history = []
    best = float("inf")

    def mse(j, a, b):
        i = steps[j]
        return (net(a, nodes[i], nodes[i]-nodes[i+1]) - b).square().mean()

    @torch.no_grad()
    def check(n):
        nonlocal best
        losses = torch.stack([mse(j, a, b) for j, (a, b) in enumerate(zip(u, w))])
        loss = losses.mean().item()
        fractions = (losses / w.square().mean((1, 2, 3, 4))).tolist()
        row = dict(step=n, val_mse=loss, val_mse_fraction=dict(zip(steps, fractions)))
        history.append(row)
        if loss < best:
            best = loss
            save_head(net, path)
        print(arm, row, flush=True)

    if kind in ("scalar", "point"):
        least_squares(net, x[0], y[0])
        check(1)
    else:
        dims = (0, 1, 3, 4)
        for buffer, data in ((net.scale, x), (net.out_scale, y)):
            buffer.copy_(data.square().mean(dims).sqrt().clamp_min(1e-6)[None, :, None, None])
        norm = y.square().mean()
        count = 1800 if len(steps) == 3 else 1200
        opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.01)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, count, eta_min=.0001)
        check(0)
        for n in range(1, count+1):
            j = (n-1) % len(steps)
            idx = torch.randint(x.size(1), (4,), device=x.device)
            opt.zero_grad(set_to_none=True)
            (mse(j, x[j, idx], y[j, idx]) / norm).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            schedule.step()
            if n % 40 == 0:
                check(n)
    sidecar = path.with_suffix(".json")
    meta = json.loads(sidecar.read_bytes())
    chosen = min(history, key=lambda r: r["val_mse"])
    meta.update(target="held4", steps=steps, best_step=chosen["step"], history=history,
                val_mse_fraction=chosen["val_mse_fraction"], nodes=nodes,
                sources={k: list(map(str, v)) for k, v in paths.items()})
    if kind == "scalar":
        meta["coefficients"] = net.coeff.tolist()
    common.write_json(sidecar, meta)


if __name__ == "__main__":
    common.setup()
    paths, nodes = collect()
    for arm in ARMS:
        fit(arm, paths, nodes)
