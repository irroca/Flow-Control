"""Phase 4 image metrics. Model dependencies load only when constructing a scorer.

clip_cos is raw cosine, clip_score is 100 times that cosine. pick_score is
PickScore's learned logit scale times cosine, before any set-dependent softmax.
DINO scores use the normalized final CLS token. LPIPS uses RGB in [-1, 1].
"""

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from torch import Tensor

MAIN = (
    "net_512",
    "net_1024",
    "f1",
    "pred_density",
    "hf_share",
    "siglip",
    "clip_cos",
    "clip_score",
    "pick_score",
    "dino_src",
)
REFERENCE = ("dino_ref", "lpips_ref")
CLIP = "openai/clip-vit-base-patch32"
PICK = "yuvalkirstain/PickScore_v1"
PROCESSOR = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
DINO = "facebook/dinov2-base"


def _alignment(target: np.ndarray, pred: np.ndarray, radius: int) -> tuple[float, float]:
    """Bidirectional disk tolerance F1 and excess over four circular shifts."""
    nt, npred = cv2.countNonZero(target), cv2.countNonZero(pred)
    if not nt or not npred:
        return 0.0, 0.0
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    disk = (x * x + y * y <= radius**2).astype(np.uint8)
    near = cv2.dilate(target, disk)

    def f1(candidate: np.ndarray) -> float:
        precision = cv2.countNonZero(candidate & near) / npred
        recall = cv2.countNonZero(target & cv2.dilate(candidate, disk)) / nt
        total = precision + recall
        return 2 * precision * recall / total if total else 0.0

    d = target.shape[0] // 4
    shifts = ((0, d), (d, 0), (-d, -d), (d, d))
    raw = f1(pred)
    return raw, raw - sum(f1(np.roll(pred, s, axis=(0, 1))) for s in shifts) / 4


def _maps(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if rgb.shape != (1024, 1024, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected 1024-square uint8 RGB")
    # Phase 4 downsamples RGB before quantizing luminance.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_AREA)
    return gray, cv2.Canny(gray, 100, 200), cv2.Canny(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), 100, 200)


def _structure(target: tuple, pred: np.ndarray) -> dict[str, float]:
    gray, large, small = _maps(pred)
    f1, net = _alignment(target[1], large, 2)
    _, half = _alignment(target[2], small, 1)
    y = gray.astype(np.float32)
    previous = y
    energy = []
    for sigma in (1, 2, 4):
        smooth = cv2.GaussianBlur(y, (8 * sigma + 1,) * 2, sigma, borderType=cv2.BORDER_REFLECT_101)
        energy.append(cv2.norm(previous, smooth, cv2.NORM_L2SQR) / y.size)
        previous = smooth
    if not sum(energy) or not np.ptp(gray):
        raise ValueError("Undefined high frequency share for constant image")
    return dict(
        net_512=half,
        net_1024=net,
        f1=f1,
        pred_density=cv2.countNonZero(large) / large.size,
        hf_share=energy[0] / sum(energy),
    )


def structural(source: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """Frozen Canny and Gaussian difference measures on two 1024-square RGB arrays."""
    return _structure(_maps(source), pred)


def distribution(generated: "Tensor", reference: "Tensor") -> dict[str, float]:
    """FID and unbiased all-pairs polynomial KID on Inception pool3 features.

    For centered, sample-normalized factors X and Y the covariance geometric
    mean trace is the sum of singular values of XYᵀ. This is exact even for
    rank-deficient 2048-dimensional covariances and small panels.
    """
    import torch

    x, y = generated.double(), reference.double()
    if x.ndim != 2 or y.ndim != 2 or x.size(1) != y.size(1) or min(len(x), len(y)) < 2:
        raise ValueError("Expected matching features with at least two observations per group")
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("Nonfinite features")
    mx, my = x.mean(0), y.mean(0)
    a = (x - mx) / (len(x) - 1) ** 0.5
    b = (y - my) / (len(y) - 1) ** 0.5
    trace = torch.linalg.svdvals(a @ b.T).sum()
    fid = (mx - my).square().sum() + a.square().sum() + b.square().sum() - 2 * trace

    def kernel(u, v):
        return (u @ v.T / u.size(1) + 1).pow(3)

    def within(u):
        gram = kernel(u, u)
        return (gram.sum() - gram.trace()) / (len(u) * (len(u) - 1))

    kid = within(x) + within(y) - 2 * kernel(x, y).mean()
    return dict(fid=max(float(fid), 0.0), kid=float(kid))


class Scorer:
    """Score one seed's ordered arms together and return reusable pool3 features."""

    def __init__(self, siglip: Path = Path("models/siglip"), device: str = "cuda"):
        import lpips
        from torch_fidelity.feature_extractor_inceptionv3 import (
            FeatureExtractorInceptionV3,
        )
        from transformers import (
            AutoImageProcessor,
            AutoModel,
            CLIPProcessor,
            SiglipModel,
            SiglipProcessor,
        )

        self.device = device

        def ready(model):
            return model.eval().requires_grad_(False).to(device)

        self.sig_proc = SiglipProcessor.from_pretrained(siglip, local_files_only=True, use_fast=False)
        self.sig = ready(
            SiglipModel.from_pretrained(siglip, local_files_only=True, use_safetensors=True)
        )
        self.clip_proc = CLIPProcessor.from_pretrained(CLIP, use_fast=False)
        self.clip = ready(AutoModel.from_pretrained(CLIP))
        self.pick_proc = CLIPProcessor.from_pretrained(PROCESSOR, use_fast=False)
        self.pick = ready(AutoModel.from_pretrained(PICK))
        self.dino_proc = AutoImageProcessor.from_pretrained(DINO, use_fast=False)
        self.dino = ready(AutoModel.from_pretrained(DINO))
        self.lpips = ready(lpips.LPIPS(net="vgg"))
        self.inception = ready(FeatureExtractorInceptionV3("inception-v3-compat", ["2048"]))

    def score(
        self,
        prompt: str,
        source: Image.Image,
        images: Sequence[Image.Image],
        ref_index: int | None = None,
    ) -> tuple[list[dict[str, float]], "Tensor"]:
        """Pool3 rows follow [source, *images]. ref_index addresses images alone."""
        import torch
        from torch.nn.functional import normalize

        def cosine(processor, model, text, length):
            batch = processor(
                images=list(images),
                text=[text],
                padding="max_length",
                max_length=length,
                truncation=True,
                return_tensors="pt",
            )
            out = model(**batch.to(self.device))
            return normalize(out.image_embeds.float()) @ normalize(out.text_embeds.float())[0]

        with torch.inference_mode():
            sig = cosine(self.sig_proc, self.sig, prompt.lower(), 64)
            clip = cosine(self.clip_proc, self.clip, prompt, 77)
            pick = cosine(self.pick_proc, self.pick, prompt, 77) * self.pick.logit_scale.exp()
            all_images = [source, *images]
            inputs = self.dino_proc(images=all_images, return_tensors="pt").to(self.device)
            cls = normalize(self.dino(**inputs).last_hidden_state[:, 0].float())
            scores = dict(
                siglip=sig,
                clip_cos=clip,
                clip_score=100 * clip,
                pick_score=pick,
                dino_src=cls[1:] @ cls[0],
            )
            rgb = (
                torch.from_numpy(np.stack(all_images)).permute(0, 3, 1, 2).contiguous().to(self.device)
            )
            pool = self.inception(rgb)[0].flatten(1)
            if ref_index is not None:
                if not 0 <= ref_index < len(images):
                    raise ValueError("Invalid full30 index")
                scores["dino_ref"] = cls[1:] @ cls[ref_index + 1]
                scaled = rgb[1:].float().div_(127.5).sub_(1)
                ref = scaled[ref_index : ref_index + 1]
                scores["lpips_ref"] = torch.cat(
                    [self.lpips(part, ref.expand_as(part)).flatten() for part in scaled.split(2)]
                )
            target = _maps(np.asarray(source))
            rows = [_structure(target, np.asarray(im)) for im in images]
            for metric, vector in scores.items():
                if not torch.isfinite(vector).all():
                    raise ValueError(f"Nonfinite {metric}")
                for row, score in zip(rows, vector.tolist(), strict=True):
                    row[metric] = score
            return rows, pool
