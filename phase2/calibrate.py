"""Calibrate the existing Canny scores on known RGB perturbations and unrelated images.

Run from the project root with .venv/bin/python -B -m phase2.calibrate
"""
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import cv2
import numpy as np
import PIL
from PIL import Image, ImageOps
from scipy.stats import rankdata

from scripts.edges import compare, edges

CASES = Path("data/phase2/cases.json")
OUT = Path("results/phase2/calibration")
SIZE = 1024
RADIUS = 2
NAMES = {
    "identity": "原图",
    "dx1": "右移 1 px",
    "dx4": "右移 4 px",
    "dx16": "右移 16 px",
    "blur": "高斯模糊 σ=1.5 px",
    "wrong": "邻近密度错图",
}
BINS = ("low", "mid", "high")
SCORES = ("f1", "excess_f1")


def load(case):
    buf = Path(case["image"]).read_bytes()
    if sha256(buf).hexdigest() != case["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {case['id']}")
    with Image.open(BytesIO(buf)) as source:
        return np.asarray(ImageOps.fit(source.convert("RGB"), (SIZE, SIZE), Image.Resampling.LANCZOS))


def perturb(rgb, ref):
    yield "identity", ref
    for dx in (1, 4, 16):
        # Translation on RGB before edge detection. Replicate the leftmost column.
        shifted = cv2.copyMakeBorder(rgb[:, :-dx], 0, 0, dx, 0, cv2.BORDER_REPLICATE)
        yield f"dx{dx}", edges(shifted)
    yield "blur", edges(cv2.GaussianBlur(rgb, (0, 0), 1.5, borderType=cv2.BORDER_REFLECT_101))


def rank_corr(x, y):
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def summarize(rows, split, group):
    selected = [row for row in rows if row["split"] == split and (group == "all" or row["bin"] == group)]
    wrong = {row["id"]: row for row in selected if row["kind"] == "wrong"}
    for kind in NAMES:
        items = [row for row in selected if row["kind"] == kind]
        d = np.array([row["target_density"] for row in items])
        stats = dict(split=split, bin=group, kind=kind, n=len(d),
                     density_min=d.min(), density_mean=d.mean(), density_max=d.max(),
                     shift_f1_mean=np.mean([row["shift_f1"] for row in items]))
        for key in SCORES:
            vals = np.array([row[key] for row in items])
            stats[key + "_mean"] = vals.mean()
            stats[key + "_p95"] = np.quantile(vals, .95)
            stats[key + "_rho_density"] = rank_corr(d, vals)
            if kind == "wrong":
                stats[key + "_ge_010"] = np.mean(vals >= .10)
                stats[key + "_ge_020"] = np.mean(vals >= .20)
                stats[key + "_above_wrong"] = None
            else:
                stats[key + "_ge_010"] = stats[key + "_ge_020"] = None
                stats[key + "_above_wrong"] = np.mean(vals > [wrong[row["id"]][key] for row in items])
        yield stats


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def report(stats):
    test = {(s["bin"], s["kind"]): s for s in stats if s["split"] == "test"}
    wrong = test["all", "wrong"]
    n = wrong["n"]
    text = [
        "# Canny 控制指标校准",
        "",
        f"测试集 {n} 张原图，按 Canny 密度排序后组成 {n // 2} 对不同图。每对双向计分，"
        "下表按目标图取平均。这里检验偶然重合是否会让两张不同的图也得到高分。",
        "",
        f"错图的平均 F1 为 {wrong['f1_mean']:.4f}，扣错位后为 {wrong['excess_f1_mean']:.4f}。"
        f"分数与参考边缘密度的 Spearman ρ 分别为 {wrong['f1_rho_density']:.3f} 和 "
        f"{wrong['excess_f1_rho_density']:.3f}。"
        f"错图分数的第 95 百分位分别为 {wrong['f1_p95']:.4f} 和 {wrong['excess_f1_p95']:.4f}。",
        "",
        "## 测试集已知扰动",
        "",
        "| 输入 | 平均 F1 | 平均扣错位 F1 | F1 高于配对错图 | 扣错位 F1 高于配对错图 |",
        "|---|---:|---:|---:|---:|",
    ]
    for kind, title in NAMES.items():
        s = test["all", kind]
        rates = "— | —" if kind == "wrong" else (
            f"{s['f1_above_wrong']:.1%} | {s['excess_f1_above_wrong']:.1%}")
        text.append(f"| {title} | {s['f1_mean']:.4f} | {s['excess_f1_mean']:.4f} | {rates} |")
    blurred = test["all", "blur"]
    text.extend([
        "",
        f"同一张图模糊后，原始 F1 在 {blurred['f1_above_wrong']:.1%} 的案例中仍高于密度相近的错图，"
        f"扣错位后这一比例为 {blurred['excess_f1_above_wrong']:.1%}。"
        "原图和右移 1 px 的平均分几乎相同，符合 2 px 的匹配容差。两种指标均难以识别此类细微位移。",
        "",
        "## 错图得分与参考边缘密度",
        "",
        "| 密度档 | 张数 | 边缘像素占比范围 | 平均 F1 | 平均扣错位 F1 | F1 ≥ 0.10 | 扣错位 F1 ≥ 0.10 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for group, title in zip((*BINS, "all"), ("低", "中", "高", "全体")):
        s = test[group, "wrong"]
        text.append(f"| {title} | {s['n']} | {s['density_min']:.2%}–{s['density_max']:.2%} | "
                    f"{s['f1_mean']:.4f} | {s['excess_f1_mean']:.4f} | "
                    f"{s['f1_ge_010']:.1%} | {s['excess_f1_ge_010']:.1%} |")
    text.extend([
        "",
        "## 读数限制与复现",
        "",
        "- 参考图经 PIL RGB 转换、居中裁切及 Lanczos 缩放至 1024×1024。对裁切后的 RGB 右移并复制左边界，"
        "或单独施加 OpenCV 高斯模糊，再重新检测 Canny。原图、平移、模糊之间不叠加。",
        "- 直接调用 `scripts.edges.edges` 与 `compare`，Canny 阈值为 100/200，欧氏匹配半径 2 px。"
        "扣错位 F1 等于原 F1 减去四次大幅循环错位的平均 F1，允许负值。"
        "同图得分也会被扣除偶然重叠，不能将其解释为百分比准确率或无偏估计。",
        "- 开发集和测试集各自配对，密度相同时按 ID 排序。每对的两个方向相关，统计仅作描述。"
        "0.10 和 0.20 是观察误报的示例阈值，未做阈值优化。还应结合上表同一参考图下的排序比较。",
        "- 该实验只检验指标在已知扰动和错图上的表现。生成图的控制质量、文本遵循和视觉质量需要独立评测。",
        "- 在项目根目录运行 `.venv/bin/python -B -m phase2.calibrate`。"
        "`per_image.csv` 保留每张图的对照与明细，`summary.csv` 含所有分档与相关系数，"
        "常量的相关系数留空。`provenance.json` 记录环境与输入摘要。",
    ])
    return "\n".join(text) + "\n"


def main():
    cv2.setNumThreads(1)
    cases = json.loads(CASES.read_text())
    if len({c["id"] for c in cases}) != len(cases) or len({c["rgb_sha256"] for c in cases}) != len(cases):
        raise ValueError("Repeated ID or decoded image")
    rows, summary = [], []
    for split, size in (("dev", 16), ("test", 304)):
        subset = [c for c in cases if c["split"] == split]
        if len(subset) != size:
            raise ValueError(f"Expected {size} cases in {split}")
        # Pack the references to keep memory bounded without changing the masks.
        packed, counts, records = {}, {}, {}
        for i, case in enumerate(subset, 1):
            key = case["id"]
            rgb = load(case)
            ref = edges(rgb)
            packed[key] = np.packbits(ref)
            counts[key] = int(np.count_nonzero(ref))
            records[key] = {kind: compare(ref, pred, RADIUS) for kind, pred in perturb(rgb, ref)}
            if i % 32 == 0:
                print(f"{split} {i}/{size}", flush=True)
        order = sorted(records, key=lambda key: (counts[key], key))
        bins = {key: group for group, indexes in zip(BINS, np.array_split(np.arange(size), 3))
                for key in (order[i] for i in indexes)}
        for i, key in enumerate(order):
            other = order[i ^ 1]
            ref, mismatch = (np.unpackbits(packed[k]).reshape(SIZE, SIZE) for k in (key, other))
            records[key]["wrong"] = compare(ref, mismatch, RADIUS)
            if records[key]["identity"]["f1"] != float(counts[key] > 0):
                raise ValueError(f"Bad identity score for {key}")
            for kind, metrics in records[key].items():
                rows.append(dict(split=split, bin=bins[key], id=key, kind=kind,
                                 pred_id=other if kind == "wrong" else key, **metrics))
        for group in ("all", *BINS):
            summary.extend(summarize(rows, split, group))
        print(f"{split} {size}/{size} complete", flush=True)
    if len(rows) != len(cases) * len(NAMES):
        raise ValueError("Incomplete calibration")
    OUT.mkdir(exist_ok=True, parents=True)
    write_csv(OUT / "per_image.csv", rows)
    write_csv(OUT / "summary.csv", summary)
    meta = dict(n=len(cases), size=SIZE, radius=RADIUS, numpy=np.__version__, opencv=cv2.__version__,
                pillow=PIL.__version__, sha256={str(p): sha256(p.read_bytes()).hexdigest()
                  for p in (CASES, Path("scripts/edges.py"), Path("phase2/calibrate.py"))})
    (OUT / "provenance.json").write_text(json.dumps(meta, indent=2) + "\n")
    (OUT / "README.md").write_text(report(summary))


if __name__ == "__main__":
    main()
