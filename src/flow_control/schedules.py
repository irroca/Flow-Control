"""Non-dynamic SD3.5 FlowMatch schedules in post-shift sigma coordinates."""

import math
from collections.abc import Sequence
from itertools import pairwise
from numbers import Real
from typing import Literal

Grid = Literal["default", "split", "move", "uniform"]
Policy = Literal["hold", "full", "front", "spread", "off"]


def _finite(value: Real) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def shift(sigma: float, k: float = 3.0) -> float:
    """Map a unit-interval sigma to the shifted schedule. Invert with 1/k."""
    if not _finite(k) or k <= 0 or not _finite(sigma) or not 0 <= sigma <= 1:
        raise ValueError("Expected a positive finite shift and sigma in [0, 1]")
    return 1.0 if sigma == 1 else k * sigma / (1 + (k - 1) * sigma)


def validate_grid(sigmas: Sequence[float]) -> None:
    """Require at least two Euler evaluations and an explicit zero endpoint."""
    if (
        len(sigmas) < 3
        or not all(map(_finite, sigmas))
        or sigmas[0] != 1
        or sigmas[-1] != 0
        or any(a <= b for a, b in pairwise(sigmas))
    ):
        raise ValueError("Expected strictly decreasing finite sigmas from 1 to 0")


def sigma_grid(
    n: int = 6, grid: Grid = "default", k: float = 3.0, train_steps: int = 1000
) -> list[float]:
    """Return n evaluation nodes plus zero, ready for Euler integration.

    The scheduler shifts the training minimum before interpolating, then shifts
    again. Split bisects the merged tail. Move relocates the last evaluation to
    the first interval. Uniform spaces the final sigmas evenly for every k.
    """
    if grid not in ("default", "split", "move", "uniform"):
        raise ValueError(f"Unknown grid {grid!r}")
    minimum = 3 if grid in ("split", "move") else 2
    if type(n) is not int or n < minimum or type(train_steps) is not int or train_steps < 2:
        raise ValueError(f"Expected integer n >= {minimum} and train_steps >= 2")
    lower = shift(1 / train_steps, k)
    if grid == "uniform":
        return [1 - i / n for i in range(n + 1)]
    nodes = [shift(1 - i * (1 - lower) / (n - 1), k) for i in range(n)]
    if grid == "split":
        nodes[-1] = nodes[-2] / 2
    elif grid == "move":
        nodes.pop()
        nodes.insert(1, (nodes[0] + nodes[1]) / 2)
    nodes.append(0.0)
    validate_grid(nodes)
    return nodes


def default_grid(n: int, k: float = 3.0, train_steps: int = 1000) -> list[float]:
    """Default scheduler, including the terminal zero."""
    return sigma_grid(n, "default", k, train_steps)


HOLD_SIGMA = default_grid(6)[3]


def refresh_indices(sigmas: Sequence[float], policy: Policy = "hold") -> tuple[int, ...]:
    """Zero-based calls. Hold tracks the closest noninitial node to 0.66833."""
    validate_grid(sigmas)
    n = len(sigmas) - 1
    if policy == "hold":
        return (0, min(range(1, n), key=lambda i: abs(sigmas[i] - HOLD_SIGMA)))
    if policy == "full":
        return tuple(range(n))
    if policy == "front":
        return (0, 1)
    if policy == "spread":
        return (0, n // 2)
    if policy == "off":
        return ()
    raise ValueError(f"Unknown policy {policy!r}")


def control_sources(sigmas: Sequence[float], policy: Policy = "hold") -> tuple[int | None, ...]:
    """For each update, give the cached/fresh residual index or None to skip."""
    refresh = set(refresh_indices(sigmas, policy))
    current = None
    sources = []
    for i in range(len(sigmas) - 1):
        if i in refresh:
            current = i
        elif policy != "hold":
            current = None
        sources.append(current)
    return tuple(sources)
