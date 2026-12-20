"""Paired inference with the photograph as the independent sampling unit."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import permutations
from typing import Any

import numpy as np

Row = dict[str, Any]
PRIMARY = ("net_512", "siglip", "net_f1")
METRICS = (*PRIMARY, "f1", "pred_density", "hf_share", "fine", "middle", "coarse")
ARMS = ("split", "move", "move_conv", "full")
SEED, REPS = 971, 20_000


@dataclass
class Panel:
    """Scores by arm in [photo, seed, metric] order, plus summary tables."""

    metrics: tuple[str, ...]
    values: dict[str, np.ndarray]
    direction: np.ndarray
    means: list[Row]
    paired: list[Row]
    counts: np.ndarray

    def contrast(self, a: str, b: str, metrics: Sequence[str] | None = None) -> Row:
        fields = ("n_images", "delta", "low", "high", "wins", "ties", "losses")
        return {
            r["metric"]: {k: r[k] for k in fields}
            for r in self.paired
            if r["arm_a"] == a and r["arm_b"] == b and (metrics is None or r["metric"] in metrics)
        }

    def consistency(self, a: str, b: str, metrics: Sequence[str] | None = None) -> Row:
        """Strict joint wins on the first two metrics. Ties do not reverse sign."""
        names = self.metrics if metrics is None else metrics
        idx = [self.metrics.index(m) for m in names]
        left, right = self.values[a][:, :, idx], self.values[b][:, :, idx]
        diff = (left - right) * self.direction[idx]
        avg = (left.mean(1) - right.mean(1)) * self.direction[idx]
        joint = (diff[:, :, :2] > 0).all(2)
        flips = ((diff.min(1) < 0) & (diff.max(1) > 0)).sum(0)
        return dict(
            joint_wins=int((avg[:, :2] > 0).all(1).sum()),
            **{"all_three_wins" if len(names) == 3 else "all_metric_wins": int((avg > 0).all(1).sum())},
            joint_wins_by_seed=joint.sum(0).tolist(),
            joint_wins_both_seeds=int(joint.all(1).sum()),
            sign_reversals=dict(zip(names, flips.tolist(), strict=True)),
        )

    def gap_recovery(
        self,
        a: str = "move_conv",
        base: str = "split",
        ref: str = "full30",
        metrics: Sequence[str] | None = None,
    ) -> Row:
        """Ratio of mean paired gains, only for a confirmed beneficial reference gap."""
        baseline = self.values[base].mean(1)
        gain = self.values[a].mean(1) - baseline
        gap = self.values[ref].mean(1) - baseline
        result = {}
        for name, interval in self.contrast(ref, base, metrics).items():
            j = self.metrics.index(name)
            info = dict(gain=float(gain[:, j].mean()), gap=interval, ratio=None, low=None, high=None)
            bound = interval["low"] if self.direction[j] > 0 else -interval["high"]
            den = np.einsum("bi,i->b", self.counts, gap[:, j])
            if bound <= 0:
                info["status"] = "no_confirmed_positive_gap"
            elif (den == 0).any():
                info["status"] = "undefined_bootstrap_ratio"
            else:
                ratios = np.einsum("bi,i->b", self.counts, gain[:, j]) / den
                low, high = np.percentile(ratios, [2.5, 97.5])
                info.update(status="ok", ratio=info["gain"] / interval["delta"], low=low, high=high)
            result[name] = info
        return result


def bootstrap(
    rows: Iterable[Mapping[str, Any]],
    metrics: Sequence[str],
    *,
    jobs: Iterable[tuple[str, int]] | None = None,
    arms: Sequence[str] | None = None,
    lower_is_better: Sequence[str] = (),
    seed: int = SEED,
    reps: int = REPS,
) -> Panel:
    """Average seeds first, then resample matched photos for all ordered contrasts.

    jobs fixes photo and replica order independently of row order. Without jobs,
    first occurrence determines the photo order and seeds are sorted within photo.
    Deltas and CIs always use raw A minus B. Only wins use metric direction.
    """
    names = tuple(metrics)
    if not names or len(set(names)) != len(names) or set(lower_is_better) - set(names):
        raise ValueError("Expected unique metrics and known lower-is-better names")
    if type(reps) is not int or reps < 1:
        raise ValueError("Expected a positive integer replicate count")
    blocks, costs, splits, inputs = {}, {}, set(), {}
    for r in rows:
        key, arm = (r["id"], int(r["seed"])), r["arm"]
        block = blocks.setdefault(key, {})
        if arm in block:
            raise ValueError(f"Duplicate {key} {arm}")
        splits.add(r.get("split", "test"))
        cost = {k: int(r[k]) for k in ("n_dit", "n_control") if k in r}
        hashes = tuple(r.get(k) for k in ("noise_hash", "condition_hash", "text_hash", "pooled_hash"))
        if costs.setdefault(arm, cost) != cost or inputs.setdefault(key, hashes) != hashes:
            raise ValueError(f"Inconsistent calls or unpaired inputs for {key} {arm}")
        values = np.asarray([r[m] for m in names], dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite scores for {key} {arm}")
        block[arm] = values
    arms = tuple(costs if arms is None else arms)
    if len(splits) != 1 or len(arms) < 2 or len(set(arms)) != len(arms):
        raise ValueError("Expected one split and at least two distinct arms")
    split = splits.pop()
    groups: dict[str, list[int]] = {}
    for photo, replica in blocks if jobs is None else jobs:
        group = groups.setdefault(photo, [])
        if replica in group:
            raise ValueError("Duplicate job")
        group.append(replica)
    if jobs is None:
        for group in groups.values():
            group.sort()
    expected = {(photo, s) for photo, group in groups.items() for s in group}
    if (
        expected != blocks.keys()
        or len({len(g) for g in groups.values()}) != 1
        or any(block.keys() != set(arms) for block in blocks.values())
    ):
        raise ValueError("Missing or unexpected photo, seed or arm")
    n = len(groups)
    values, averages, means = {}, {}, []
    for arm in arms:
        matrix = np.array([[blocks[photo, s][arm] for s in group] for photo, group in groups.items()])
        values[arm] = matrix
        averages[arm] = matrix.mean(1)
        means.append(
            dict(
                split=split,
                arm=arm,
                n_images=n,
                n_seeds=matrix.shape[1],
                **costs[arm],
                **dict(zip(names, averages[arm].mean(0), strict=True)),
            )
        )
    # Multiplicities avoid allocating a reps x photos x metrics tensor per pair.
    idx = np.random.default_rng(seed).integers(n, size=(reps, n))
    counts = np.zeros((reps, n))
    np.add.at(counts, (np.arange(reps)[:, None], idx), 1)
    direction = np.array([-1 if m in lower_is_better else 1 for m in names])
    paired = []
    for a, b in permutations(arms, 2):
        diff = averages[a] - averages[b]
        boot = np.einsum("bi,im->bm", counts, diff) / n
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        for j, metric in enumerate(names):
            d = diff[:, j] * direction[j]
            paired.append(
                dict(
                    split=split,
                    arm_a=a,
                    arm_b=b,
                    metric=metric,
                    n_images=n,
                    delta=diff[:, j].mean(),
                    low=lo[j],
                    high=hi[j],
                    wins=int((d > 0).sum()),
                    ties=int((d == 0).sum()),
                    losses=int((d < 0).sum()),
                )
            )
    return Panel(names, values, direction, means, paired, counts)


def analyze(rows: Iterable[Row], jobs: Iterable[tuple[Row, int]]) -> tuple[Panel, Panel, Row]:
    """Reconstruct the frozen Phase 4 decision using explicit manifest jobs."""
    plan = list(jobs)
    keys = [(case["id"], s) for case, s in plan]
    refs = [key for key, (case, _) in zip(keys, plan, strict=True) if case["ref30"]]
    rows = list(rows)
    main = bootstrap((r for r in rows if r["arm"] != "full30"), METRICS, jobs=keys, arms=ARMS)
    ref_keys = set(refs)
    ref = bootstrap(
        (r for r in rows if r["arm"] == "full30" or (r["id"], int(r["seed"])) in ref_keys),
        METRICS,
        jobs=refs,
        arms=(*ARMS, "full30"),
    )
    primary = main.contrast("move_conv", "split", PRIMARY)
    structure = primary["net_512"]["low"] > 0
    text = primary["siglip"]["low"]
    margin = -0.005
    descriptive = {
        f"{a}-{b}": panel.contrast(a, b, PRIMARY)
        for panel, a, b in (
            (main, "move_conv", "full"),
            (main, "move_conv", "move"),
            (main, "move", "split"),
            (ref, "move_conv", "full30"),
        )
    }
    report = dict(
        bootstrap=dict(
            unit="photo",
            seeds_per_photo=main.means[0]["n_seeds"],
            seed=SEED,
            reps=REPS,
            percentiles=[2.5, 97.5],
        ),
        primary_contrast="move_conv-split",
        primary_metrics=list(PRIMARY[:2]),
        primary=primary,
        consistency=main.consistency("move_conv", "split", PRIMARY),
        primary_pass=bool(structure and text > 0),
        text_noninferiority_margin=margin,
        structure_up_text_noninferior=bool(structure and text > margin),
        descriptive=descriptive,
        ref30_gap_recovery=ref.gap_recovery(metrics=PRIMARY),
    )
    return main, ref, report
