"""Exploratory high-frequency share on original-size RGB images.

Run from the project root with python -m phase2.detail [--calibrate | --dev].
Higher values mean a larger relative contribution at the finest scale.
Texture, sensor noise and rendering artifacts can all increase this statistic.
"""
import argparse
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import cv2
import numpy as np
import PIL
from PIL import Image, ImageOps

from phase2.design import load, fingerprint, seed_for, schedule
from scripts.grids import default_grid

OUT = Path("results/phase2/detail")
PAIRS = (("hold", "front"), ("hold", "full"), ("hold", "spread"),
         ("full", "front"), ("front", "back_eq"))
CAL_PAIRS = (("blur", "original"), ("noise", "original"),
             ("blur_noise", "blur"), ("blur_noise", "original"))
LEVELS = (1, 2, 4)
NOISE_SD = 8.0
BLUR_SD = 1.5
SIZE = 1024


def measure(rgb):
    """Three overlapping Gaussian difference bands, each measured in gray levels squared."""
    y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    prev = y
    energy = []
    for sigma in LEVELS:
        width = 8 * sigma + 1
        smooth = cv2.GaussianBlur(y, (width, width), sigma, borderType=cv2.BORDER_REFLECT_101)
        energy.append(cv2.norm(prev, smooth, cv2.NORM_L2SQR) / y.size)
        prev = smooth
    total = sum(energy)
    if not np.isfinite(total) or total <= 0 or np.ptp(y) == 0:
        raise ValueError("Invalid or constant image, undefined frequency ratio")
    return dict(hf_share=energy[0] / total, fine=energy[0], middle=energy[1], coarse=energy[2])


def calibration(case):
    payload = Path(case["image"]).read_bytes()
    if sha256(payload).hexdigest() != case["sha256"]:
        raise ValueError(f"Reference file mismatch for {case['id']}")
    with Image.open(BytesIO(payload)) as source:
        rgb = np.asarray(ImageOps.fit(source.convert("RGB"), (SIZE, SIZE), Image.Resampling.LANCZOS))
    blurred = cv2.GaussianBlur(rgb, (13, 13), BLUR_SD, borderType=cv2.BORDER_REFLECT_101)
    rng = np.random.default_rng(case["coco_id"])
    noise = rng.standard_normal(rgb.shape, dtype=np.float32) * NOISE_SD
    for name, im in (("original", rgb), ("blur", blurred)):
        yield name, im
        # Same noise field on the original and its blurred copy.
        noisy = np.rint(np.clip(im + noise, 0, 255)).astype(np.uint8)
        yield "noise" if name == "original" else "blur_noise", noisy


def generated(case, seed, cfg, ident):
    folder = Path("runs/phase2") / case["id"] / str(seed)
    first = None
    for arm in cfg["arms"]:
        file = folder / (arm + ".json")
        r = json.loads(file.read_bytes())
        np.testing.assert_allclose(r["sigmas"], default_grid(6), rtol=0, atol=2e-7)
        expected = dict(id=case["id"], split=case["split"], seed=seed, arm=arm,
                        resolution=SIZE, experiment=ident, **schedule(r["sigmas"], arm, cfg["control"]))
        if any(r[k] != v for k, v in expected.items()):
            raise ValueError(f"Incompatible run at {file}")
        hashes = tuple(r[k] for k in ("noise_hash", "condition_hash", "text_hash", "pooled_hash"))
        if first is None:
            first = hashes
        if hashes != first:
            raise ValueError(f"Unpaired inputs at {file}")
        with Image.open(file.with_suffix(".png")) as im:
            if im.format != "PNG" or im.size != (SIZE, SIZE) or im.mode != "RGB":
                raise ValueError(f"Expected unscaled RGB PNG at {file}")
            rgb = np.asarray(im)
        if sha256(rgb.tobytes()).hexdigest() != r["image_hash"]:
            raise ValueError(f"Output pixel mismatch at {file}")
        yield arm, rgb


def summarize(split, blocks, pairs, cfg):
    arms = list(blocks[0])
    n = len(blocks)
    vals = {a: np.array([b[a]["hf_share"] for b in blocks]) for a in arms}
    summary, contrasts = [], []
    for a in arms:
        means = {k: np.mean([b[a][k] for b in blocks]) for k in ("fine", "middle", "coarse")}
        summary.append(dict(split=split, arm=a, n=n, hf_share=vals[a].mean(),
                            median=np.median(vals[a]), **means))
    idx = np.random.default_rng(cfg["bootstrap_seed"]).integers(n, size=(cfg["bootstrap_reps"], n))
    for a, b in pairs:
        d = vals[a] - vals[b]
        low, high = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
        contrasts.append(dict(split=split, contrast=f"{a}-{b}", metric="hf_share", n=n,
                              delta=d.mean(), low=low, high=high, median=np.median(d),
                              wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum())))
    return summary, contrasts


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def report(summary, contrasts, calibrate, cfg):
    name = "原图已知扰动校准" if calibrate else "生成图探索性诊断"
    lines = [
        f"# 多尺度高频占比 · {name}",
        "",
        "高频占比反映细尺度变化的相对强度。毛发、织物、锐化伪影和随机噪声都可能把它推高。"
        "大面积纯色、自然虚化和运动模糊都可能使它降低。该指标不能判定审美、语义或保真度。",
        "",
        "在 1024×1024 图上用 OpenCV RGB2GRAY 得到灰度 Y。对同一 Y 分别做 σ=1、2、4 px 高斯平滑，"
        "记为 G₁、G₂、G₄。以 Y−G₁、G₁−G₂、G₂−G₄ 的均方值作为细、中、粗三层能量。"
        "hf_share = 细 / (细 + 中 + 粗)。三层频带存在重叠，分母只表示这三层能量之和。",
        "",
    ]
    if calibrate:
        lines += [
            "仅使用测试集参考照片，按生成流程居中裁切、Lanczos 缩放。blur 为 σ=1.5 px 的高斯模糊。"
            "noise 和 blur_noise 对原图与模糊图加入同一份独立 RGB 高斯噪声，标准差为 8 个灰度级，"
            "按 COCO ID 固定种子，截断至 0–255 并四舍五入。未读取任何生成结果。",
            "",
        ]
    else:
        lines += [
            "在观察开发集缩略图后增加此诊断。使用原始生成 PNG，验证像素哈希、策略和同图输入。"
            "开发集与测试集分别汇总，供解释细节变化，不参与主实验判据。",
            "",
        ]
    lines += ["| 集合 | 输入 | 张数 | 平均高频占比 | 中位数 |", "|---|---|---:|---:|---:|"]
    for r in summary:
        lines.append(f"| {r['split']} | {r['arm']} | {r['n']} | {r['hf_share']:.5f} | {r['median']:.5f} |")
    lines += [
        "",
        f"差值为前项减后项。按照片成对重采样 {cfg['bootstrap_reps']} 次，取均差的 2.5% 和 97.5% 分位数。"
        "正、平、负只统计前项高频占比较大、相等或较小的图数。区间未做多重比较调整。",
        "",
        "| 集合 | 配对差 | 平均差 | 95% 区间 | 正 / 平 / 负 |",
        "|---|---|---:|---:|---:|",
    ]
    for r in contrasts:
        lines.append(f"| {r['split']} | {r['contrast']} | {r['delta']:+.5f} | "
                     f"[{r['low']:+.5f}, {r['high']:+.5f}] | {r['wins']} / {r['ties']} / {r['losses']} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--calibrate", action="store_true", help="test reference photos only")
    mode.add_argument("--dev", action="store_true", help="generated development images only")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cfg, cases = load()
    if cfg["resolution"] != SIZE:
        raise ValueError("This diagnostic is fixed to 1024 px")
    ident = None if args.calibrate else fingerprint(cfg)
    splits = ["test"] if args.calibrate else (["dev"] if args.dev else ["dev", "test"])
    out = OUT / "calibration" if args.calibrate else (OUT / "dev" if args.dev else OUT)
    rows, summary, contrasts = [], [], []
    for split in splits:
        blocks = []
        for i, case in enumerate(cases):
            if case["split"] != split:
                continue
            seed = case["coco_id"] if args.calibrate else seed_for(cfg, i)
            images = calibration(case) if args.calibrate else generated(case, seed, cfg, ident)
            block = {}
            for arm, rgb in images:
                block[arm] = measure(rgb)
                rows.append(dict(split=split, id=case["id"], seed=seed, arm=arm,
                                 image_hash=sha256(rgb.tobytes()).hexdigest(), **block[arm]))
            blocks.append(block)
            if len(blocks) % 32 == 0:
                print(split, len(blocks), flush=True)
        s, c = summarize(split, blocks, CAL_PAIRS if args.calibrate else PAIRS, cfg)
        summary.extend(s)
        contrasts.extend(c)
    out.mkdir(parents=True, exist_ok=True)
    write_table(out / "per_image.csv", rows)
    write_table(out / "summary.csv", summary)
    write_table(out / "contrasts.csv", contrasts)
    meta = dict(manifest=cfg["manifest_sha256"], experiment=ident, rows=len(rows),
                script=sha256(Path(__file__).read_bytes()).hexdigest(), pillow=PIL.__version__,
                numpy=np.__version__, opencv=cv2.__version__, bootstrap_seed=cfg["bootstrap_seed"],
                bootstrap_reps=cfg["bootstrap_reps"], levels=LEVELS, splits=splits, calibrate=args.calibrate)
    (out / "provenance.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    text = report(summary, contrasts, args.calibrate, cfg)
    (out / "README.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
