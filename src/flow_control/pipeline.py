"""Single-image SD3.5 flow sampling. All grids use post-shift sigma coordinates."""

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from safetensors.torch import load_file, save_file
from torch import Tensor

from .heads import VelocityHead, correct
from .schedules import Grid, Policy, control_sources, refresh_indices, sigma_grid

Solver = Literal["euler", "ab2", "dpm2m", "heun3"]
CFG = Literal["constant", "last_low", "linear_decay"]
VAE = Literal["sample", "mode"]
Heads = VelocityHead | Sequence[VelocityHead] | Mapping[int, VelocityHead]
OPTIONS = dict(local_files_only=True, use_safetensors=True, torch_dtype=torch.float16)


@dataclass(frozen=True)
class Prepared:
    """Reusable inputs. Control and text have negative and positive CFG branches."""

    z0: Tensor
    control: Tensor
    tokens: Tensor
    pooled: Tensor

    def hashes(self) -> dict[str, str]:
        return {
            name: sha256(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()
            for name, t in (
                ("noise_hash", self.z0), ("condition_hash", self.control),
                ("text_hash", self.tokens), ("pooled_hash", self.pooled),
            )
        }


def text_key(prompt: str, root: Path = Path(".")) -> Path:
    """Preserve the frozen text-cache namespace from the original encoder contract."""
    digest = sha256((root / "configs/base.lock.json").read_bytes())
    digest.update((root / "configs/text_cache_encode.py").read_bytes())
    digest.update(prompt.encode())
    return root / "cache/phase2_text" / (digest.hexdigest() + ".safetensors")


def ab2_velocity(v: Tensor, prev: Tensor, h: float, prev_h: float, alpha: float = 1.) -> Tensor:
    return v.float() + alpha * (h / (2 * prev_h)) * (v.float() - prev.float())


def _dpm(sigmas: Tensor):
    from diffusers import DPMSolverMultistepScheduler

    scheduler = DPMSolverMultistepScheduler(
        prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=3.,
        solver_order=2, lower_order_final=True,
    )
    # 0.36 has no custom sigmas argument. Initialize history/cursors first, then
    # replace BOTH arrays. Never re-shift or send the terminal zero to the model.
    scheduler.set_timesteps(len(sigmas) - 1, device=sigmas.device)
    scheduler.sigmas = sigmas.cpu()
    scheduler.timesteps = sigmas[:-1] * 1000
    return scheduler


def _heads(head: Heads | None, steps: Sequence[int] | None) -> dict[int, VelocityHead]:
    if isinstance(head, Mapping):
        if steps is not None:
            raise ValueError("Use either a mapping or head_steps")
        result = dict(head)
    elif head is None:
        if steps is not None:
            raise ValueError("head_steps requires a head")
        return {}
    else:
        indices = [5] if steps is None else list(steps)
        if not indices or len(set(indices)) != len(indices):
            raise ValueError("Expected distinct head steps")
        modules = [head] * len(indices) if isinstance(head, VelocityHead) else list(head)
        result = dict(zip(indices, modules, strict=True))
    if any(type(i) is not int or not 0 <= i < 6 or not isinstance(m, VelocityHead)
           for i, m in result.items()):
        raise ValueError("Expected VelocityHead modules at zero-based evaluations 0..5")
    return result


def _norm(residual: Sequence[Tensor] | None) -> float:
    if residual is None:
        return 0.
    return float(torch.stack([torch.linalg.vector_norm(r.float()) for r in residual]).norm())


def _comparison(fresh: Sequence[Tensor], held: Sequence[Tensor]) -> dict[str, float | None]:
    a, b = _norm(fresh), _norm(held)
    cosine = None
    if a and b:
        dot = sum((x.float() * y.float()).sum() for x, y in zip(fresh, held, strict=True))
        cosine = float((dot / (a * b)).clamp(-1, 1))
    return dict(fresh_l2=a, held_l2=b, cosine=cosine)


class FlowControlPipeline:
    """Run from the project root or pass root explicitly. Model loading is lazy for text."""

    def __init__(
        self, root: str | Path = ".", *, device: str | torch.device = "cuda",
        control_vae: VAE = "sample", adapter_path: str | Path | None = None, pipe: Any = None,
    ):
        if control_vae not in ("sample", "mode"):
            raise ValueError("Invalid control VAE mode")
        self.root, self.device = Path(root), torch.device(device)
        self.control_vae = control_vae
        self.config = json.loads((self.root / "configs/phase2.json").read_bytes())
        self.last_counts = (0, 0)
        if pipe is None:
            from diffusers import SD3ControlNetModel, StableDiffusion3ControlNetPipeline

            cn = SD3ControlNetModel.from_pretrained(self.root / "models/control", **OPTIONS)
            empty = {k + s: None for k in ("text_encoder", "tokenizer") for s in ("", "_2", "_3")}
            pipe = StableDiffusion3ControlNetPipeline.from_pretrained(
                self.root / "models/base", controlnet=cn, **empty, **OPTIONS
            ).to(self.device)
            pipe.set_progress_bar_config(disable=True)
            for module in pipe.components.values():
                if isinstance(module, torch.nn.Module):
                    module.eval().requires_grad_(False)
        if adapter_path is not None:
            from peft import PeftModel

            peft = PeftModel.from_pretrained(pipe.transformer, str(adapter_path), is_trainable=False)
            pipe.transformer = peft.merge_and_unload(safe_merge=True).eval().requires_grad_(False)
        self.pipe = pipe
        if pipe.scheduler.config.shift != 3 or pipe.scheduler.config.use_dynamic_shifting:
            raise ValueError("Requires the fixed shift-3 FlowMatch scheduler")
        pipe.scheduler.set_timesteps(6, device=self.device)
        self.default = pipe.scheduler.sigmas.tolist()

    def _text(self, prompt: str) -> tuple[Tensor, Tensor]:
        path = text_key(prompt, self.root)
        if path.exists():
            data = load_file(str(path))
            a, b = data["tokens"], data["pooled"]
        else:
            from diffusers import StableDiffusion3Pipeline

            encoder = StableDiffusion3Pipeline.from_pretrained(
                self.root / "models/base", transformer=None, vae=None, **OPTIONS
            ).to(self.device)
            a, _, b, _ = encoder.encode_prompt(
                prompt=prompt, prompt_2=None, prompt_3=None, device=self.device,
                do_classifier_free_guidance=False,
            )
            if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
                raise FloatingPointError("Nonfinite embeddings")
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            save_file(dict(tokens=a.cpu().contiguous(), pooled=b.cpu().contiguous()), str(tmp))
            tmp.replace(path)
        if a.shape != (1, 333, 4096) or b.shape != (1, 2048):
            raise ValueError("Invalid SD3.5 embedding shapes")
        return a.to(self.device), b.to(self.device)

    @torch.inference_mode()
    def prepare(
        self, case: Mapping[str, Any], seed: int, *, control_vae: VAE | None = None,
        control_seed: int | None = None,
    ) -> Prepared:
        """control_seed is the replica seed before the historical 100000 offset."""
        mode = self.control_vae if control_vae is None else control_vae
        if mode not in ("sample", "mode"):
            raise ValueError("Invalid control VAE mode")
        pipe, size = self.pipe, self.config["resolution"]
        path = self.root / case["image"]
        if "sha256" in case and sha256(path.read_bytes()).hexdigest() != case["sha256"]:
            raise ValueError(f"Source hash mismatch for {path}")
        with Image.open(path) as im:
            rgb = ImageOps.fit(im.convert("RGB"), (size, size), Image.Resampling.LANCZOS)
        edges = cv2.Canny(cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2GRAY), 100, 200)
        a, b = self._text(case["prompt"])
        na, nb = self._text(self.config["negative"])
        ctrl = pipe.prepare_image(
            image=Image.fromarray(edges).convert("RGB"), width=size, height=size, batch_size=1,
            num_images_per_prompt=1, device=self.device, dtype=a.dtype,
            do_classifier_free_guidance=True, guess_mode=False,
        )
        dist = pipe.vae.encode(ctrl).latent_dist
        # Sample the entire CFG pair in one draw, independently of the noise RNG.
        rng = torch.Generator(device=self.device)
        rng.manual_seed(100000 + (seed if control_seed is None else control_seed))
        latent = dist.sample(generator=rng) if mode == "sample" else dist.mode()
        shift = 0 if pipe.controlnet.config.force_zeros_for_pooled_projection else pipe.vae.config.shift_factor
        control = (latent - shift) * pipe.vae.config.scaling_factor
        z = pipe.prepare_latents(
            1, pipe.transformer.config.in_channels, size, size, a.dtype, self.device,
            torch.Generator(device=self.device).manual_seed(seed), None,
        )
        return Prepared(z, control, torch.cat([na, a]), torch.cat([nb, b]))

    def _grid(self, grid: Grid, solver: Solver) -> list[float]:
        # Use the stock scheduler's rounded nodes before inserting the midpoint.
        if grid == "uniform":
            nodes = sigma_grid(grid=grid)
        else:
            nodes = self.default.copy()
            if grid == "move":
                nodes.pop(-2)
                nodes.insert(1, (1 + nodes[1]) / 2)
            elif grid == "split":
                nodes[-2] = nodes[-3] / 2
            elif grid != "default":
                raise ValueError(f"Invalid grid {grid}")
        if solver == "heun3":
            return [self.default[i] for i in (0, 2, 4, 6)]
        return nodes

    @torch.inference_mode()
    def sample(
        self, prepared: Prepared, *, grid: Grid = "move", policy: Policy = "hold",
        solver: Solver = "euler", cfg_scale: float = 4.5, cfg_schedule: CFG = "constant",
        control_scale: float = .8, control_schedule: Sequence[float] | None = None,
        head: Heads | None = None, head_steps: Sequence[int] | None = None,
        ab2_alpha: float = 1., ab2_on_head: bool = True,
        collect_steps: bool = False, return_diagnostics: bool = False,
    ) -> Image.Image | tuple[Image.Image, dict[str, Any]]:
        """Return RGB, or (RGB, trace) with either flag. Head steps index DiT calls.

        Heun uses fixed macro nodes and refreshes at predictors 0 and 1. Control
        schedules are absolute scales per evaluation. Diagnostics compare fresh
        and hold on the same state, counting counterfactual forwards separately.
        """
        if solver not in ("euler", "ab2", "dpm2m", "heun3"):
            raise ValueError(f"Invalid solver {solver}")
        if cfg_schedule not in ("constant", "last_low", "linear_decay"):
            raise ValueError(f"Invalid CFG schedule {cfg_schedule}")
        weights = [control_scale] * 6 if control_schedule is None else list(control_schedule)
        if len(weights) != 6 or not all(math.isfinite(x) and x >= 0 for x in
                                       [cfg_scale, ab2_alpha, control_scale, *weights]):
            raise ValueError("Expected six control scales and finite nonnegative parameters")
        heads = _heads(head, head_steps)
        nodes = self._grid(grid, solver)
        heun = solver == "heun3"
        if heun and policy != "hold":
            raise ValueError("heun3 uses hold with two predictor refreshes")
        sources = (0, 0, 2, 2, 2, 2) if heun else control_sources(nodes, policy)
        refresh = (0, 2) if heun else refresh_indices(nodes)
        pipe, p = self.pipe, prepared
        sigmas = torch.tensor(nodes, dtype=torch.float32, device=p.z0.device)
        nodes = sigmas.tolist()
        dpm = _dpm(sigmas) if solver == "dpm2m" else None
        cn = pipe.controlnet.config
        ctext = None if cn.joint_attention_dim is None else p.tokens
        cpool = torch.zeros_like(p.pooled) if cn.force_zeros_for_pooled_projection else p.pooled
        counts, probes = [0, 0], [0, 0]
        probing = False

        def counter(index: int):
            def record(*_):
                (probes if probing else counts)[index] += 1
            return record

        steps = []
        held = carry = prev = None
        prev_h = 0.
        z = p.z0

        def evaluate(x: Tensor, i: int, node: int, h: float) -> Tensor:
            nonlocal held, carry, probing
            cfg = cfg_scale
            if cfg_schedule == "last_low" and i == 5:
                cfg = 2.75
            if cfg_schedule == "linear_decay":
                cfg += (2. - cfg_scale) * i / 5
            t = sigmas[node] * 1000
            common = dict(hidden_states=torch.cat((x, x)), timestep=t.expand(2),
                          joint_attention_kwargs=None, return_dict=False)

            def control(scale):
                return pipe.controlnet(
                    **common, encoder_hidden_states=ctext, pooled_projections=cpool,
                    controlnet_cond=p.control, conditioning_scale=scale,
                )[0]

            def field(r):
                raw = pipe.transformer(
                    **common, encoder_hidden_states=p.tokens, pooled_projections=p.pooled,
                    block_controlnet_hidden_states=r,
                )[0]
                neg, pos = raw.chunk(2)
                return neg + cfg * (pos - neg), pos

            source = sources[i]
            fresh = None
            if source == i:
                carry = fresh = control(weights[i])
            applied = carry if source is not None else None
            if source is not None and weights[i] != weights[source]:
                if weights[source] == 0:
                    raise ValueError("Cannot rescale a zero cached control")
                applied = [r * (weights[i] / weights[source]) for r in carry]
            v, pos = field(applied)
            row = dict(i=i, sigma=nodes[node], h=h, cfg=cfg, source=source, scale=weights[i])
            if return_diagnostics:
                probing = True
                if fresh is None:
                    fresh = control(weights[i])
                if i in refresh:
                    held = fresh
                fv = v if applied is fresh else field(fresh)[0]
                hv = v if applied is held else fv if fresh is held else field(held)[0]
                row.update(_comparison(fresh, held), residual_l2=_norm(applied),
                           velocity_delta_l2=float((fv.float() - hv.float()).norm()))
                probing = False
            if i in heads:
                state = dict(z=x, v=v, pos=pos, prev=v if prev is None else prev, control=p.control[1:])
                v = correct(heads[i], state, nodes[node], h).to(x.dtype)
            if collect_steps:
                row.update(z=x, v=v, pos=pos, prev=v if prev is None else prev, control=p.control[1:])
            if collect_steps or return_diagnostics:
                steps.append(row)
            return v

        hooks = [m.register_forward_pre_hook(counter(i))
                 for i, m in enumerate((pipe.transformer, pipe.controlnet))]
        try:
            for i, (a, b) in enumerate(zip(nodes, nodes[1:])):
                h = a - b
                v = evaluate(z, 2*i if heun else i, i, h)
                if heun:
                    predictor = (z.float() - h * v.float()).to(z.dtype)
                    prev = v
                    end = evaluate(predictor, 2*i+1, i+1, h)
                    z = (z.float() - .5 * h * (v.float() + end.float())).to(z.dtype)
                    prev = end
                elif dpm is not None:
                    z = dpm.step(v, dpm.timesteps[i], z, return_dict=False)[0]
                elif solver == "ab2" and prev is not None and (ab2_on_head or i not in heads):
                    z = (z.float() - h * ab2_velocity(v, prev, h, prev_h, ab2_alpha)).to(z.dtype)
                else:
                    # Match FlowMatchEulerDiscreteScheduler's FP16 product and FP32 sum.
                    z = (z.float() + (sigmas[i+1] - sigmas[i]) * v).to(v.dtype)
                if not heun:
                    prev = v
                prev_h = h
        finally:
            for hook in hooks:
                hook.remove()
        self.last_counts = tuple(counts)
        expected = (6, sum(i == source for i, source in enumerate(sources)))
        if self.last_counts != expected:
            raise RuntimeError(f"Unexpected DiT and ControlNet calls {counts}, expected {expected}")
        vae = pipe.vae
        rgb = vae.decode(z / vae.config.scaling_factor + vae.config.shift_factor, return_dict=False)[0]
        if not (torch.isfinite(z).all() and torch.isfinite(rgb).all()):
            raise FloatingPointError("Nonfinite sample")
        image = pipe.image_processor.postprocess(rgb, output_type="pil")[0]
        if collect_steps or return_diagnostics:
            return image, dict(steps=steps, counts=self.last_counts, probe_counts=tuple(probes))
        return image

    @torch.inference_mode()
    def sample_teacher30(self, prepared: Prepared, *, cfg_scale=4.5, control_scale=.8):
        """Thirty fresh Euler updates, leaving the six-step scheduler untouched."""
        from copy import deepcopy

        if not all(math.isfinite(x) and x >= 0 for x in (cfg_scale, control_scale)):
            raise ValueError("Expected finite nonnegative scales")
        pipe, p = self.pipe, prepared
        scheduler = deepcopy(pipe.scheduler)
        scheduler.set_timesteps(30, device=self.device)
        cn = pipe.controlnet.config
        pooled = torch.zeros_like(p.pooled) if cn.force_zeros_for_pooled_projection else p.pooled
        counts = [0, 0]

        def counter(index):
            def record(*_):
                counts[index] += 1
            return record

        hooks = [m.register_forward_pre_hook(counter(i))
                 for i, m in enumerate((pipe.transformer, pipe.controlnet))]
        z = p.z0
        try:
            for t in scheduler.timesteps:
                common = dict(hidden_states=torch.cat((z, z)), timestep=t.expand(2),
                              joint_attention_kwargs=None, return_dict=False)
                residual = pipe.controlnet(
                    **common, encoder_hidden_states=None if cn.joint_attention_dim is None else p.tokens,
                    pooled_projections=pooled, controlnet_cond=p.control, conditioning_scale=control_scale,
                )[0]
                neg, pos = pipe.transformer(
                    **common, encoder_hidden_states=p.tokens, pooled_projections=p.pooled,
                    block_controlnet_hidden_states=residual,
                )[0].chunk(2)
                z = scheduler.step(neg + cfg_scale * (pos - neg), t, z, return_dict=False)[0]
        finally:
            for hook in hooks:
                hook.remove()
        self.last_counts = tuple(counts)
        if self.last_counts != (30, 30):
            raise RuntimeError(f"Unexpected teacher counts {counts}")
        vae = pipe.vae
        rgb = vae.decode(z / vae.config.scaling_factor + vae.config.shift_factor, return_dict=False)[0]
        if not (torch.isfinite(z).all() and torch.isfinite(rgb).all()):
            raise FloatingPointError("Nonfinite teacher sample")
        return pipe.image_processor.postprocess(rgb, output_type="pil")[0]
