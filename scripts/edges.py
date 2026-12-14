"""Canny edge extraction and bidirectional, tolerance-based control metrics."""

from numbers import Integral

import cv2
import numpy as np


def edges(rgb: np.ndarray) -> np.ndarray:
    """Extract a 0/255 edge map from an H x W x 3 uint8 RGB image."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or not rgb.size:
        raise ValueError("Expected a nonempty H x W x 3 uint8 RGB image")
    return cv2.Canny(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 100, 200)


def compare(target: np.ndarray, pred: np.ndarray, radius: int = 2) -> dict[str, float]:
    """Score nonzero pixels within Euclidean distance <= radius, in pixels.

    Each pixel may match any neighbor, so correspondences are not one-to-one.
    If either map has no edges, all match scores are zero, even for two blanks.
    Density is the fraction of all pixels marked as edges. The average score of
    four circular shifts estimates incidental alignment on dense textures.
    Only the shift wraps. Matching never wraps at image borders.
    """
    if target.ndim != 2 or target.shape != pred.shape or not target.size:
        raise ValueError("Expected two nonempty, equally sized 2D edge maps")
    if not isinstance(radius, Integral) or radius < 0:
        raise ValueError("radius must be a nonnegative integer")
    radius = int(radius)
    ref = (target != 0).astype(np.uint8)
    generated = (pred != 0).astype(np.uint8)
    nref = int(np.count_nonzero(ref))
    ngen = int(np.count_nonzero(generated))
    precision = recall = f1 = shift_f1 = 0.0
    if nref and ngen:
        height, width = ref.shape
        # An exact disk keeps diagonal offsets outside the radius from matching.
        y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
        disk = (x * x + y * y <= radius * radius).astype(np.uint8)
        near_ref = cv2.dilate(ref, disk, borderType=cv2.BORDER_CONSTANT, borderValue=0)

        def score(candidate):
            near = cv2.dilate(candidate, disk, borderType=cv2.BORDER_CONSTANT, borderValue=0)
            p = int(np.count_nonzero(candidate & near_ref)) / ngen
            r = int(np.count_nonzero(ref & near)) / nref
            return p, r, (2 * p * r / (p + r) if p + r else 0.0)

        precision, recall, f1 = score(generated)
        dy, dx = max(1, round(height / 4)), max(1, round(width / 4))
        shifts = ((0, dx), (dy, 0), (-dy, -dx), (dy, dx))
        shift_f1 = sum(score(np.roll(generated, s, axis=(0, 1)))[2] for s in shifts) / len(shifts)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "target_density": nref / int(ref.size),
        "pred_density": ngen / int(generated.size),
        "shift_f1": shift_f1,
        "excess_f1": f1 - shift_f1,
    }
