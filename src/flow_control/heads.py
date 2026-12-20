"""Zero-initialized residuals for the guided SD3.5 velocity."""

import json
import math
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
from typing import Literal

import torch
from safetensors.torch import load, save
from torch import Tensor, nn

Kind = Literal["scalar", "point", "spatial", "spatial_t"]
Time = Tensor | float | None


def features(x: Mapping[str, Tensor]) -> Tensor:
    """Phase 3 input order, with no teacher or future velocities."""
    z, v, pos, prev, control = (x[k].float() for k in ("z", "v", "pos", "prev", "control"))
    if v.ndim != 4 or v.size(1) != 16 or any(t.shape != v.shape for t in (z, pos, prev, control)):
        raise ValueError("Five matching [B,16,H,W] tensors required")
    return torch.cat((z, v, v - pos, v - prev, control), dim=1)


class _Residual(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1), nn.SiLU(), nn.Conv2d(width, width, 3, padding=1)
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.block(x)


def _embedding(value: Time, x: Tensor) -> Tensor:
    if value is None:
        raise ValueError("spatial_t requires sigma and h")
    times = torch.as_tensor(value, device=x.device, dtype=torch.float32).flatten()
    if times.numel() not in (1, len(x)):
        raise ValueError("Expected a scalar or one time per sample")
    frequencies = torch.logspace(0, 2, 16, device=x.device)
    phase = times.expand(len(x))[:, None]
    angles = phase * frequencies * math.pi
    return torch.cat((angles.sin(), angles.cos()), dim=1).to(x.dtype)


class VelocityHead(nn.Module):
    """Predict a velocity increment from [B,80,H,W]. Use correct for v + increment."""

    def __init__(self, kind: Kind, width: int = 48):
        super().__init__()
        if type(width) is not int or width < 1:
            raise ValueError("width must be a positive integer")
        self.kind, self.width = kind, width
        self.register_buffer("scale", torch.ones(1, 80, 1, 1))
        self.register_buffer("out_scale", torch.ones(1, 16, 1, 1))
        if kind == "scalar":
            self.coeff = nn.Parameter(torch.zeros(5))
            return
        # Keep the sequential layer names used by Phase 3 state dictionaries.
        if kind == "point":
            self.net = nn.Sequential(nn.Conv2d(80, 16, 1))
        elif kind in ("spatial", "spatial_t"):
            self.net = nn.Sequential(
                nn.Conv2d(80, width, 1),
                nn.SiLU(),
                _Residual(width),
                _Residual(width),
                nn.SiLU(),
                nn.Conv2d(width, 16, 1),
            )
            if kind == "spatial_t":
                self.film = nn.Sequential(nn.Linear(64, 96), nn.SiLU(), nn.Linear(96, 2 * width))
        else:
            raise ValueError(f"Unknown head {kind!r}")
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, f: Tensor, sigma: Time = None, h: Time = None) -> Tensor:
        """For spatial_t pass sigma and Euler step size h as scalars or per sample."""
        if f.ndim != 4 or f.size(1) != 80:
            raise ValueError("Expected [B,80,H,W] features")
        if self.kind == "scalar":
            return (f.unflatten(1, (5, 16)) * self.coeff.view(1, 5, 1, 1, 1)).sum(1)
        x = f / self.scale
        if self.kind != "spatial_t":
            return self.net(x) * self.out_scale
        time = torch.cat((_embedding(sigma, x), _embedding(h, x)), dim=1)
        scale, bias = self.film(time)[:, :, None, None].chunk(2, dim=1)
        for i, layer in enumerate(self.net):
            x = layer(x)
            if i == 2:
                x = x * (1 + scale) + bias
        return x * self.out_scale


def correct(head: VelocityHead, x: Mapping[str, Tensor], sigma: Time = None, h: Time = None) -> Tensor:
    """Apply the predicted residual in FP32."""
    f = features(x).to(dtype=head.scale.dtype)
    return x["v"].float() + head(f, sigma, h).float()


def save_head(head: VelocityHead, path: str | Path) -> None:
    """Write a safetensors checkpoint with a digest-checked JSON sidecar."""
    path = Path(path)
    if path.suffix != ".safetensors":
        raise ValueError("Expected a .safetensors path")
    path.parent.mkdir(parents=True, exist_ok=True)
    data = save(head.state_dict())
    meta = dict(
        arm=path.stem, kind=head.kind, width=head.width, weights_sha256=sha256(data).hexdigest()
    )
    path.write_bytes(data)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")


def load_head(path: str | Path, device: str | torch.device = "cpu") -> VelocityHead:
    """Load a new or legacy checkpoint, e.g. results/phase3/train/conv.safetensors."""
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_bytes())
    data = path.read_bytes()
    if meta["arm"] != path.stem or sha256(data).hexdigest() != meta["weights_sha256"]:
        raise ValueError(f"Checkpoint metadata mismatch for {path}")
    head = VelocityHead(meta["kind"], meta["width"])
    head.load_state_dict(load(data))
    return head.to(device).eval()
