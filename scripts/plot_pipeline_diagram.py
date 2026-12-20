"""Generate a publication-grade pipeline flowchart for Flow-Control (move_lora_ab2).

Follows the scientific-visualization skill: Okabe-Ito palette with redundant
shapes/line styles, explicit opaque background, truthful unedited thumbnails
cropped from results/refined/figures/fig1_hero_comparison.jpg, and exact values
loaded from results/refined/ CSV/JSON outputs and flow_control.schedules.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flow_control.schedules import sigma_grid  # noqa: E402

REFINED = ROOT / "results/refined"
FIG_DIR = REFINED / "figures"

# Okabe-Ito palette (verified WCAG >= 3.06:1 graphical contrast on #FFFFFF).
BLUE = "#0072B2"
VERMILION = "#D55E00"
GREEN = "#009E73"
INK = "#112335"
SLATE = "#4A6074"
MUTED = "#708496"
WHITE = "#FFFFFF"

LANE_TRAIN_BG = "#F3F7FB"
LANE_TRAIN_BD = "#B8CEDF"
LANE_INFER_BG = "#F1FAF7"
LANE_INFER_BD = "#96CEBE"
CARD_BG = "#FFFFFF"
SOFT_BLUE = "#E7F2F9"
SOFT_GREEN = "#E3F5EF"
SOFT_ORANGE = "#FDF0E6"
SOFT_GRAY = "#EEF2F6"


def load_stats() -> dict[str, dict[str, float]]:
    with (REFINED / "final_phase4_summary.csv").open() as f:
        main = {r["arm"]: r for r in csv.DictReader(f)}
    with (REFINED / "latency_summary.csv").open() as f:
        timing = {r["arm"]: r for r in csv.DictReader(f)}
    dist = json.loads((REFINED / "final_phase4_dist.json").read_bytes())["all_vs_source"]
    return {
        "split_net": float(main["split"]["net_512"]),
        "split_pick": float(main["split"]["pick_score"]),
        "split_fid": float(dist["split"]["fid"]),
        "split_sec": float(timing["split"]["median_ms"]) / 1000.0,
        "ours_net": float(main["move_lora_ab2"]["net_512"]),
        "ours_pick": float(main["move_lora_ab2"]["pick_score"]),
        "ours_fid": float(dist["move_lora_ab2"]["fid"]),
        "ours_sec": float(timing["move_lora_ab2"]["median_ms"]) / 1000.0,
        "lora_hf": float(main["move_lora"]["hf_share"]),
        "ours_hf": float(main["move_lora_ab2"]["hf_share"]),
        "speedup": float(timing["move_lora_ab2"]["speedup_vs_full30"]),
        "vram_gib": float(timing["move_lora_ab2"]["peak_gib"]),
        "teacher_sec": float(timing["full30"]["median_ms"]) / 1000.0,
    }


def crop_fig1_tile(col: int, row: int = 3) -> np.ndarray:
    """Crop an unedited 448x448 tile (default row 3 = Shorebird) from fig1."""
    size = 448
    stride = size + 6
    top = 108
    x0 = 6 + col * stride
    y0 = top + row * stride
    im = Image.open(FIG_DIR / "fig1_hero_comparison.jpg").convert("RGB")
    tile = im.crop((x0, y0, x0 + size, y0 + size))
    return np.asarray(tile)


def box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str = CARD_BG,
    ec: str = INK,
    lw: float = 1.0,
    ls: str = "-",
    pad: float = 0.0,
    rounding: float = 0.7,
    zorder: int = 2,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad={pad},rounding_size={rounding}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = INK,
    lw: float = 1.35,
    ls: str = "-",
    rad: float = 0.0,
    style: str = "-|>",
    ms: float = 10.5,
    zorder: int = 4,
) -> None:
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=ms,
        linewidth=lw,
        linestyle=ls,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(patch)


def embed_thumb(
    ax: plt.Axes,
    arr: np.ndarray,
    cx: float,
    cy: float,
    zoom: float,
    border: str = INK,
    lw: float = 1.1,
    zorder: int = 5,
) -> None:
    oi = OffsetImage(arr, zoom=zoom, interpolation="lanczos")
    ab = AnnotationBbox(
        oi,
        (cx, cy),
        frameon=True,
        pad=0.08,
        bboxprops=dict(edgecolor=border, linewidth=lw, facecolor=WHITE),
        zorder=zorder,
    )
    ax.add_artist(ab)


def draw_pipeline(out_path: Path) -> None:
    stats = load_stats()
    move_sigmas = sigma_grid(6, "move")
    h_vals = [move_sigmas[i] - move_sigmas[i + 1] for i in range(6)]

    # Thumbnails from row 3 (Shorebird): col 0=Input+Canny, 1=split, 4=move_lora_ab2, 5=full30
    thumb_in = crop_fig1_tile(0, row=3)
    thumb_split = crop_fig1_tile(1, row=3)
    thumb_ours = crop_fig1_tile(4, row=3)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "mathtext.fontset": "dejavusans",
            "text.color": INK,
        }
    )

    fig = plt.figure(figsize=(15.6, 9.2), facecolor=WHITE)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=WHITE)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")

    # --- Header ---
    ax.text(
        2.2,
        57.3,
        "Flow-Control (move_lora_ab2): 6-Step Canny Controllable Generation Pipeline",
        fontsize=15.5,
        fontweight="bold",
        color=INK,
        va="center",
    )
    ax.text(
        2.2,
        54.9,
        f"SD3.5 Medium + Canny ControlNet  |  Fixed budget: 6 DiT + 2 ControlNet (CFG batch=2)  |  "
        f"{stats['ours_sec']:.2f} s/img on L40 ({stats['speedup']:.2f}x faster than full30 {stats['teacher_sec']:.2f} s)",
        fontsize=9.6,
        color=SLATE,
        va="center",
    )
    ax.plot([2.2, 97.8], [53.45, 53.45], color="#CFDCE5", lw=1.0)

    # =====================================================================
    # LANE A — TRAINING STAGE (On-policy Trajectory Distillation)
    # =====================================================================
    box(ax, 1.8, 27.6, 96.4, 24.8, fc=LANE_TRAIN_BG, ec=LANE_TRAIN_BD, lw=1.2, rounding=1.0, zorder=1)
    # Lane A Header Banner Pill
    box(ax, 2.8, 49.45, 50.5, 2.35, fc=BLUE, ec=BLUE, lw=0.0, rounding=0.55, zorder=3)
    ax.text(
        3.8,
        50.62,
        "A   TRAINING   ·   On-Policy Trajectory Distillation  (192 disjoint COCO photos)",
        fontsize=9.4,
        fontweight="bold",
        color=WHITE,
        va="center",
        zorder=4,
    )

    # Redundant legend pills (shape + line style + color)
    leg_y = 50.62
    # Frozen
    ax.scatter([57.8], [leg_y], marker="o", s=34, color=BLUE, zorder=4)
    ax.text(58.8, leg_y, "Frozen module", fontsize=8.0, color=INK, va="center")
    # Trainable LoRA
    ax.scatter([68.4], [leg_y], marker="D", s=32, color=VERMILION, zorder=4)
    ax.text(69.4, leg_y, "Trainable LoRA (r=16)", fontsize=8.0, color=INK, va="center")
    # Reuse / no-grad dashed
    ax.plot([82.8, 85.4], [leg_y, leg_y], color=MUTED, ls="--", lw=1.4, zorder=4)
    ax.text(86.0, leg_y, "Cache / stop-grad", fontsize=8.0, color=INK, va="center")

    # --- A1: Offline full30 teacher cache ---
    box(ax, 3.0, 40.2, 23.0, 8.1, fc=CARD_BG, ec=BLUE, lw=1.2, rounding=0.7, zorder=2)
    ax.text(4.1, 47.05, "1. Offline Teacher Cache", fontsize=8.9, fontweight="bold", color=BLUE, va="center")
    ax.scatter([24.6], [47.05], marker="o", s=26, color=BLUE, zorder=4)
    ax.text(4.1, 45.0, "full30 (30 DiT + 30 CN, Euler)", fontsize=8.0, color=INK, va="center")
    ax.text(4.1, 43.35, "Same (z₀, Canny, prompt) pair", fontsize=7.6, color=SLATE, va="center")
    ax.text(4.1, 41.45, "Linearly interpolate in σ → t₁..t₆", fontsize=7.6, color=BLUE, fontweight="bold", va="center")

    # --- A2: move sigma grid + 2-refresh hold timeline ---
    box(ax, 28.4, 40.2, 68.4, 8.1, fc=CARD_BG, ec=GREEN, lw=1.2, rounding=0.7, zorder=2)
    ax.text(
        29.6,
        47.05,
        "2. Relocated Time Grid (move) & 2-Refresh Control Cache (hold)",
        fontsize=8.9,
        fontweight="bold",
        color=GREEN,
        va="center",
    )
    ax.text(
        95.6,
        47.05,
        "Drops wasted σ=0.009→0 step; splits high-noise [1.0, 0.923]",
        fontsize=7.3,
        color=SLATE,
        ha="right",
        va="center",
    )

    xs = np.linspace(32.5, 92.8, 7)
    y_line = 43.25
    ax.plot([xs[0], xs[-1]], [y_line, y_line], color=INK, lw=1.8, zorder=3)
    for idx, (xv, s) in enumerate(zip(xs, move_sigmas)):
        is_refresh = idx in (0, 4)
        ax.scatter(
            [xv],
            [y_line],
            s=88 if is_refresh else 42,
            c=BLUE if is_refresh else WHITE,
            edgecolors=BLUE if is_refresh else INK,
            linewidths=1.8 if is_refresh else 1.3,
            zorder=5,
        )
        ax.text(xv, y_line - 1.55, f"i={idx}\nσ={s:.3f}", ha="center", va="top", fontsize=6.9, color=INK)
        if idx < 6:
            ax.text(
                (xv + xs[idx + 1]) / 2,
                y_line + 0.55,
                f"h{idx}={h_vals[idx]:.3f}",
                ha="center",
                va="bottom",
                fontsize=6.3,
                color=GREEN if idx in (0, 1) else SLATE,
                fontweight="bold" if idx in (0, 1) else "normal",
            )
    # Dashed reuse arcs for CN0 -> i=1,2,3 and CN4 -> i=5
    for target in (1, 2, 3):
        arrow(
            ax,
            (xs[0], y_line + 0.45),
            (xs[target], y_line + 0.45),
            color=BLUE,
            lw=1.0,
            ls="--",
            rad=-0.20 + 0.02 * (target - 1),
            ms=8,
            zorder=4,
        )
    ax.text(
        (xs[0] + xs[3]) / 2,
        y_line + 2.55,
        "CN₀ computed & reused (i=0..3)",
        ha="center",
        va="bottom",
        fontsize=6.7,
        color=BLUE,
        fontweight="bold",
        bbox=dict(facecolor=WHITE, edgecolor="none", pad=0.8),
        zorder=6,
    )
    arrow(ax, (xs[4], y_line + 0.45), (xs[5], y_line + 0.45), color=BLUE, lw=1.0, ls="--", rad=-0.26, ms=8, zorder=4)
    ax.text(
        (xs[4] + xs[5]) / 2,
        y_line + 2.15,
        "CN₄ reused (i=4,5)",
        ha="center",
        va="bottom",
        fontsize=6.7,
        color=BLUE,
        fontweight="bold",
        bbox=dict(facecolor=WHITE, edgecolor="none", pad=0.8),
        zorder=6,
    )

    # Small flow connector A1 -> A2
    arrow(ax, (26.0, 44.25), (28.3, 44.25), color=INK, lw=1.3)

    # --- A3: On-policy Prefix Rollout (no_grad + 1 sampled step k with grad) ---
    box(ax, 3.0, 28.9, 32.0, 9.8, fc=CARD_BG, ec=MUTED, lw=1.1, ls="--", rounding=0.7, zorder=2)
    ax.text(4.1, 37.45, "3a. On-Policy Prefix (i = 0..3)", fontsize=8.8, fontweight="bold", color=INK, va="center")
    ax.text(33.8, 37.45, "no-grad rollout", fontsize=7.0, color=MUTED, ha="right", va="center")
    box(ax, 4.2, 33.4, 29.6, 2.9, fc=SOFT_GRAY, ec="#BCC8D4", lw=0.8, rounding=0.4, zorder=3)
    ax.text(
        19.0,
        34.85,
        "z₀  →  z₁  →  z₂  →  z₃  →  z₄    (reuse CN₀)",
        fontsize=8.0,
        color=INK,
        ha="center",
        va="center",
        fontweight="bold",
        zorder=4,
    )
    box(ax, 4.2, 29.75, 29.6, 2.85, fc=SOFT_ORANGE, ec=VERMILION, lw=0.95, rounding=0.4, zorder=3)
    ax.scatter([5.3], [31.18], marker="D", s=22, color=VERMILION, zorder=5)
    ax.text(
        19.6,
        31.18,
        "Re-eval k ∈ {0,1,2,3}:  L_prefix = Charb(v̂ₖ, vₖ*)  w=0.35 (14.7%)",
        fontsize=6.7,
        color=INK,
        ha="center",
        va="center",
        zorder=4,
    )
    arrow(ax, (19.0, 33.35), (19.0, 32.65), color=VERMILION, lw=1.0, ls="-", ms=8)

    # Connector A1 -> A3 (teacher targets)
    arrow(ax, (14.5, 40.2), (14.5, 38.75), color=BLUE, lw=1.0, ls="--", ms=8.5)
    ax.text(15.2, 39.45, "t₁..t₄", fontsize=6.9, color=BLUE, va="center")

    # Connector A3 -> A4 (z4 stop-grad)
    arrow(ax, (35.0, 34.85), (38.3, 34.85), color=MUTED, lw=1.35, ls="--", ms=10)
    ax.text(36.65, 35.85, "z₄", fontsize=7.5, color=INK, ha="center", fontweight="bold")
    ax.text(36.65, 33.6, "+CN₄", fontsize=6.4, color=BLUE, ha="center")

    # --- A4: Checkpointed 2-Step Tail BPTT ---
    box(ax, 38.0, 28.9, 32.8, 9.8, fc=CARD_BG, ec=VERMILION, lw=1.25, rounding=0.7, zorder=2)
    ax.text(39.2, 37.45, "3b. Tail 2-Step BPTT (i = 4 → 5)", fontsize=8.8, fontweight="bold", color=VERMILION, va="center")
    ax.scatter([69.4], [37.45], marker="D", s=24, color=VERMILION, zorder=4)

    # Step 4 node
    box(ax, 39.3, 32.6, 12.6, 3.6, fc=SOFT_ORANGE, ec=VERMILION, lw=1.0, rounding=0.45, zorder=3)
    ax.text(45.6, 34.95, "Step 4 · DiT+LoRA", fontsize=7.4, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(45.6, 33.55, "(z₄, σ₄, CN₄)", fontsize=6.8, color=SLATE, ha="center", va="center", zorder=4)

    # z5 connector
    arrow(ax, (51.9, 34.4), (55.2, 34.4), color=INK, lw=1.3, ms=9)
    ax.text(53.55, 35.25, "z₅", fontsize=7.3, fontweight="bold", ha="center")

    # Step 5 node
    box(ax, 55.3, 32.6, 12.8, 3.6, fc=SOFT_ORANGE, ec=VERMILION, lw=1.0, rounding=0.45, zorder=3)
    ax.text(61.7, 34.95, "Step 5 · DiT+LoRA", fontsize=7.4, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(61.7, 33.55, "(z₅, σ₅, reuse CN₄)", fontsize=6.8, color=SLATE, ha="center", va="center", zorder=4)

    # BPTT backward arrow + losses
    arrow(ax, (67.6, 31.85), (39.9, 31.85), color=VERMILION, lw=1.25, ls="-", rad=0.0, ms=9)
    ax.text(54.0, 30.85, "Checkpointed 2-step gradient flow (FP32 LoRA, BF16 base)", fontsize=6.5, color=VERMILION, ha="center", fontweight="bold")
    ax.text(
        54.4,
        29.65,
        "L_mid (v̂₄ vs v₄*, w=0.35, 20.4%)   ·   L_end + L_grad (z₆ vs t₆, 29.1%)",
        fontsize=6.35,
        color=INK,
        ha="center",
    )

    # Arrow A4 -> A5 (z6 64x64 crop) in clear gap x=70.8..76.3
    arrow(ax, (68.15, 34.4), (76.25, 34.4), color=INK, lw=1.3, ms=9.5)
    ax.text(73.55, 35.45, "z₆ crop", fontsize=6.9, fontweight="bold", ha="center")
    ax.text(73.55, 33.25, "64×64", fontsize=6.3, color=SLATE, ha="center")

    # --- A5: Cropped Perceptual Loss ---
    box(ax, 76.35, 28.9, 20.45, 9.8, fc=CARD_BG, ec=BLUE, lw=1.15, rounding=0.7, zorder=2)
    ax.text(77.5, 37.45, "3c. Perceptual Crop Loss", fontsize=8.6, fontweight="bold", color=BLUE, va="center")
    ax.scatter([95.45], [37.45], marker="o", s=24, color=BLUE, zorder=4)
    ax.text(86.58, 35.15, "Frozen VAE decode", fontsize=7.6, fontweight="bold", ha="center", color=INK)
    ax.text(86.58, 33.65, "512×512 RGB vs teacher t₆", fontsize=7.0, color=SLATE, ha="center")
    box(ax, 77.55, 29.8, 18.05, 2.95, fc=SOFT_ORANGE, ec=VERMILION, lw=0.9, rounding=0.4, zorder=3)
    ax.text(86.58, 31.8, "L_lpips (w=0.80, 27.3%)", fontsize=6.6, fontweight="bold", ha="center", color=INK, zorder=4)
    ax.text(86.58, 30.5, "L_pixel (4.8%)  +  L_sobel (3.8%)", fontsize=6.3, ha="center", color=SLATE, zorder=4)

    # Return gradient arc from A5 back into A4
    arrow(ax, (76.7, 30.8), (68.7, 32.5), color=VERMILION, lw=1.0, ls="--", rad=-0.20, ms=8.5)

    # Subtle link A2 -> A4 showing teacher t5/t6
    arrow(ax, (54.0, 40.2), (54.0, 38.75), color=BLUE, lw=1.0, ls="--", ms=8.5)
    ax.text(54.7, 39.45, "t₅, t₆", fontsize=6.9, color=BLUE, va="center")

    # =====================================================================
    # BRIDGE — Merge LoRA into FP16 DiT (Zero Runtime Overhead)
    # =====================================================================
    box(ax, 23.0, 23.0, 54.0, 3.05, fc=INK, ec=INK, lw=0.0, rounding=0.65, zorder=3)
    ax.text(
        50.0,
        24.52,
        "Select ckpt_0144 (24-photo val)   →   Merge 13.17M LoRA into FP16 DiT   ·   0 extra network calls",
        fontsize=8.3,
        fontweight="bold",
        color=WHITE,
        ha="center",
        va="center",
        zorder=4,
    )
    arrow(ax, (50.0, 27.6), (50.0, 26.15), color=INK, lw=1.8, ms=11)
    arrow(ax, (50.0, 22.95), (50.0, 21.45), color=GREEN, lw=1.8, ms=11)

    # =====================================================================
    # LANE B — INFERENCE STAGE (Merged 6+2 + Damped AB2)
    # =====================================================================
    box(ax, 1.8, 2.5, 96.4, 18.85, fc=LANE_INFER_BG, ec=LANE_INFER_BD, lw=1.2, rounding=1.0, zorder=1)
    box(ax, 2.8, 18.45, 57.5, 2.35, fc=GREEN, ec=GREEN, lw=0.0, rounding=0.55, zorder=3)
    ax.text(
        3.8,
        19.62,
        "B   INFERENCE   ·   move_lora_ab2  (Default Preset, Merged FP16, 12.35 GiB VRAM)",
        fontsize=9.4,
        fontweight="bold",
        color=WHITE,
        va="center",
        zorder=4,
    )
    ax.text(
        96.6,
        19.62,
        f"Total calls: 6 DiT + 2 ControlNet  |  {stats['ours_sec']:.2f} s median",
        fontsize=8.3,
        fontweight="bold",
        color=GREEN,
        ha="right",
        va="center",
        zorder=4,
    )

    # --- B1: Input Thumbnail ---
    box(ax, 3.0, 3.9, 10.6, 13.6, fc=CARD_BG, ec=INK, lw=1.0, rounding=0.65, zorder=2)
    ax.text(8.3, 16.35, "Input + Canny", fontsize=8.1, fontweight="bold", ha="center", color=INK)
    embed_thumb(ax, thumb_in, 8.3, 10.95, zoom=0.118, border=BLUE, lw=1.2)
    ax.text(8.3, 5.9, "Photo → Canny\n1024² + Prompt\n+ noise z₀", fontsize=6.8, color=SLATE, ha="center", va="center", linespacing=1.35)

    arrow(ax, (13.65, 10.95), (15.55, 10.95), color=INK, lw=1.4, ms=10)

    # --- B2: Six-Step Sampling Strip ---
    box(ax, 15.65, 3.9, 46.8, 13.6, fc=CARD_BG, ec=GREEN, lw=1.15, rounding=0.65, zorder=2)
    ax.text(
        39.05,
        16.35,
        "Six-Step Denoising Loop on move Grid  (Merged FP16 DiT + 2× Frozen ControlNet)",
        fontsize=8.1,
        fontweight="bold",
        ha="center",
        color=GREEN,
    )

    sx0, sw, gap = 16.95, 6.85, 0.62
    for i in range(6):
        xx = sx0 + i * (sw + gap)
        is_cn = i in (0, 4)
        is_euler = i == 0
        box(
            ax,
            xx,
            8.35,
            sw,
            6.55,
            fc=SOFT_BLUE if is_cn else SOFT_GREEN,
            ec=BLUE if is_cn else GREEN,
            lw=1.1 if is_cn else 0.9,
            rounding=0.45,
            zorder=3,
        )
        ax.text(xx + sw / 2, 14.05, f"i={i}  σ={move_sigmas[i]:.3f}", ha="center", va="center", fontsize=6.4, fontweight="bold", color=INK)
        cn_label = f"● CN{i} (run)" if is_cn else f"⇢ reuse CN{0 if i < 4 else 4}"
        ax.text(xx + sw / 2, 12.55, cn_label, ha="center", va="center", fontsize=6.1, color=BLUE if is_cn else SLATE, fontweight="bold" if is_cn else "normal")
        ax.text(xx + sw / 2, 10.95, "Merged DiT\n→ v" + str(i), ha="center", va="center", fontsize=6.2, color=INK, linespacing=1.25)
        ax.text(
            xx + sw / 2,
            9.1,
            "Euler" if is_euler else "AB2 α=0.25",
            ha="center",
            va="center",
            fontsize=6.1,
            fontweight="bold",
            color=INK if is_euler else VERMILION,
        )
        if i < 5:
            arrow(ax, (xx + sw, 11.55), (xx + sw + gap, 11.55), color=INK, lw=1.0, ms=7.2, zorder=5)

    # AB2 equation bar
    box(ax, 17.0, 4.7, 44.1, 2.75, fc=SOFT_ORANGE, ec=VERMILION, lw=0.9, rounding=0.4, zorder=3)
    ax.text(
        39.05,
        6.08,
        r"$v_i^{*} = v_i + \alpha\,\frac{h_i}{2 h_{i-1}}(v_i - v_{i-1}),\ \ \alpha = 0.25$"
        f"     ·     reuses prior vᵢ₋₁  |  hf_share {stats['lora_hf']:.3f} → {stats['ours_hf']:.3f}",
        ha="center",
        va="center",
        fontsize=7.1,
        color=INK,
        zorder=4,
    )

    arrow(ax, (62.55, 10.95), (64.45, 10.95), color=INK, lw=1.4, ms=10)

    # --- B3: Frozen VAE Decode ---
    box(ax, 64.55, 7.6, 8.2, 6.7, fc=CARD_BG, ec=BLUE, lw=1.1, rounding=0.6, zorder=2)
    ax.scatter([71.65], [13.2], marker="o", s=20, color=BLUE, zorder=4)
    ax.text(68.65, 12.15, "z₆", fontsize=8.8, fontweight="bold", ha="center", color=INK)
    ax.text(68.65, 10.45, "Frozen\nFP16 VAE\nDecode", fontsize=7.0, ha="center", va="center", color=BLUE, linespacing=1.25)
    ax.text(68.65, 8.45, "1024² RGB", fontsize=6.6, ha="center", color=SLATE)

    arrow(ax, (72.85, 10.95), (74.65, 10.95), color=INK, lw=1.4, ms=10)

    # --- B4: Real Output Comparison Mini-Card (split vs Ours) ---
    box(ax, 74.75, 3.9, 22.05, 13.6, fc=CARD_BG, ec=GREEN, lw=1.25, rounding=0.65, zorder=2)
    ax.text(85.78, 16.35, "Output  (200-Photo Benchmark)", fontsize=8.1, fontweight="bold", ha="center", color=INK)
    embed_thumb(ax, thumb_split, 80.35, 11.45, zoom=0.114, border=MUTED, lw=1.0)
    embed_thumb(ax, thumb_ours, 91.2, 11.45, zoom=0.114, border=GREEN, lw=1.6)
    ax.text(80.35, 7.35, f"split (6+2)\n{stats['split_sec']:.2f} s · FID {stats['split_fid']:.1f}", ha="center", va="center", fontsize=6.3, color=SLATE, linespacing=1.28)
    ax.text(91.2, 7.35, f"Ours (6+2)\n{stats['ours_sec']:.2f} s · FID {stats['ours_fid']:.1f}", ha="center", va="center", fontsize=6.4, fontweight="bold", color=GREEN, linespacing=1.28)
    box(ax, 75.85, 4.45, 19.85, 1.55, fc=SOFT_GREEN, ec="#96CEBE", lw=0.7, rounding=0.3, zorder=3)
    ax.text(
        85.78,
        5.22,
        f"net_512: {stats['split_net']:.4f} → {stats['ours_net']:.4f}   |   PickScore: {stats['split_pick']:.2f} → {stats['ours_pick']:.2f}",
        ha="center",
        va="center",
        fontsize=6.2,
        fontweight="bold",
        color=INK,
        zorder=4,
    )

    # Subtle vertical arrow between split and ours? Keep clean with horizontal label
    ax.text(85.78, 11.45, "→", fontsize=11.0, fontweight="bold", color=GREEN, ha="center", va="center")

    # --- Footer provenance ---
    ax.text(
        2.0,
        1.15,
        "Sources: src/flow_control/{schedules,distill,pipeline}.py, results/refined/{final_phase4_summary.csv, final_phase4_dist.json, latency_summary.csv}. "
        "Thumbnails: unedited crops from fig1_hero_comparison.jpg (Shorebird row, identical seed). Palette: Okabe-Ito with redundant markers/dashes.",
        fontsize=6.9,
        color=SLATE,
        va="center",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor=WHITE)
    plt.close(fig)


if __name__ == "__main__":
    target = FIG_DIR / "fig4_method_architecture.png"
    draw_pipeline(target)
    print(f"Wrote {target}")
