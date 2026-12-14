"""Run python -m phase2.colors from the repository root after both generations finish.

Inputs are the locked test manifest, runs/phase2 and runs/phase2-color, with
control.png and per-arm PNG/JSON pairs. The CPU scorer uses models/siglip
offline. Outputs include one contact sheet per photo, all pairs in a combined
overview, raw measurements, photo-bootstrap intervals and a usage guide.
"""
import argparse
import csv
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.nn.functional import normalize
from transformers import SiglipModel, SiglipProcessor

from phase2.design import load, fingerprint, seed_for
from phase2.score import foil, validate, verified_images
from scripts.edges import compare, edges

ARMS = ("front", "back_eq", "hold", "full")
ROOTS = (Path("runs/phase2"), Path("runs/phase2-color"))
OUT = Path("results/phase2/colors")
METRICS = ("delta", "delta_positive", "both_hit", "orig_hit", "alt_hit", "margin_orig",
           "margin_alt", "net_orig", "net_alt", "net_change", "abs_net_change", "f1_orig",
           "f1_alt", "f1_change", "pair_f1", "pair_excess_f1")


def select(cfg, cases):
    return [(c, seed_for(cfg, i), foil(c["prompt"])) for i, c in enumerate(cases)
            if c["split"] == "test" and foil(c["prompt"]) is not None]


def paired_inputs(case, seed, alternative, cfg, identities):
    """Validate each domain, then the constraints spanning the two domains."""
    data, images = [], []
    for side, root in enumerate(ROOTS):
        folder = root / case["id"] / str(seed)
        block = [json.loads((folder / f"{a}.json").read_bytes()) for a in ARMS]
        validate(block, case, seed, dict(cfg, arms=list(ARMS)), identities[side])
        for r in block:
            if side and r["alt_prompt"].lower() != alternative.lower():
                raise ValueError(f'Unexpected color edit for {case["id"]}/{r["arm"]}')
            if not side and r.get("alt_prompt") is not None:
                raise ValueError("Edited prompt in the original arm")
        data.append(block)
    for orig, alt in zip(*data, strict=True):
        for name in ("condition_hash", "noise_hash", "sigmas", "target_density", "weights", "applied"):
            if orig[name] != alt[name]:
                raise ValueError(f'Unmatched {name} in {case["id"]}/{orig["arm"]}')
        for name in ("text_hash", "pooled_hash"):
            if orig[name] == alt[name]:
                raise ValueError(f'Unchanged {name} in {case["id"]}/{orig["arm"]}')
    for block, root in zip(data, ROOTS, strict=True):
        # Rebuild source edges, compare each control.png and check every RGB SHA and stored edge score.
        group = verified_images(block, root / case["id"] / str(seed), case, cfg)
        if any(im.size != (cfg["resolution"],) * 2 for im in group):
            raise ValueError(f'Wrong output size for {case["id"]}')
        images.append(group)
    return data, images


def match_scores(oo, oa, ao, aa):
    """The first index denotes image origin, the second caption origin."""
    mo, ma = oo - oa, aa - ao
    return dict(s_orig_orig=oo, s_orig_alt=oa, s_alt_orig=ao, s_alt_alt=aa,
                margin_orig=mo, margin_alt=ma, delta=mo+ma, delta_positive=int(mo+ma > 0),
                orig_hit=int(mo > 0), alt_hit=int(ma > 0), both_hit=int(mo > 0 and ma > 0))


def score_block(case, seed, alternative, data, images, cfg, processor, model):
    captions = [case["prompt"].lower(), alternative.lower()]
    inputs = processor(text=captions, images=images[0]+images[1], padding="max_length",
                       truncation=True, max_length=64, return_tensors="pt")
    result = model(**inputs)
    scores = normalize(result.image_embeds, dim=-1) @ normalize(result.text_embeds, dim=-1).T
    if scores.shape != (2 * len(ARMS), 2) or not torch.isfinite(scores).all():
        raise ValueError("Unexpected SigLIP score matrix")
    scores = scores.reshape(2, len(ARMS), 2).tolist()
    rows = []
    for k, arm in enumerate(ARMS):
        orig, alt = data[0][k], data[1][k]
        direct = compare(edges(np.asarray(images[0][k])), edges(np.asarray(images[1][k])), cfg["radius"])
        change = alt["excess_f1"] - orig["excess_f1"]
        row = dict(id=case["id"], seed=seed, arm=arm, prompt=case["prompt"], alt_prompt=alt["alt_prompt"],
                   noise_hash=orig["noise_hash"], condition_hash=orig["condition_hash"],
                   image_hash_orig=orig["image_hash"], image_hash_alt=alt["image_hash"],
                   text_hash_orig=orig["text_hash"], text_hash_alt=alt["text_hash"],
                   **match_scores(*scores[0][k], *scores[1][k]),
                   net_orig=orig["excess_f1"], net_alt=alt["excess_f1"], net_change=change,
                   abs_net_change=abs(change), f1_orig=orig["f1"], f1_alt=alt["f1"],
                   f1_change=alt["f1"]-orig["f1"], pair_f1=direct["f1"],
                   pair_excess_f1=direct["excess_f1"])
        rows.append(row)
    return rows


def summarize(rows, selected, cfg):
    """Reuse identical photo resamples for every arm, endpoint and contrast."""
    n = len(selected)
    expected = [(c["id"], seed, arm) for c, seed, _ in selected for arm in ARMS]
    if not n or [(r["id"], r["seed"], r["arm"]) for r in rows] != expected:
        raise ValueError("Incomplete, repeated or reordered color experiment")
    idx = np.random.default_rng(cfg["bootstrap_seed"]).integers(n, size=(cfg["bootstrap_reps"], n))
    panel = np.array([[row[name] for name in METRICS] for row in rows], dtype=np.float64)
    if not np.isfinite(panel).all():
        raise ValueError("Nonfinite endpoint")
    panel = panel.reshape(n, len(ARMS), len(METRICS))

    def stats(x):
        means = x.mean(axis=0)
        intervals = np.percentile(x[idx].mean(axis=1), [2.5, 97.5], axis=0)
        return {m+suffix: float(v) for suffix, arr in zip(("", "_low", "_high"), (means, *intervals))
                for m, v in zip(METRICS, arr, strict=True)}

    summary = []
    for j, arm in enumerate(ARMS):
        counts = {m+"_n": int(panel[:, j, METRICS.index(m)].sum())
                  for m in ("delta_positive", "both_hit", "orig_hit", "alt_hit")}
        summary.append(dict(arm=arm, n=n, **counts, **stats(panel[:, j])))
    contrasts = [dict(left=ARMS[i], right=ARMS[j], n=n, **stats(panel[:, i]-panel[:, j]))
                 for i, j in combinations(range(len(ARMS)), 2)]
    return summary, contrasts


def sheet(case, seed, alternative, images, rows):
    """Rows are prompt versions, columns are schedules. All samples receive the same layout."""
    card = Image.new("RGB", (1320, 862), "#f3f5f7")
    pen = ImageDraw.Draw(card)
    title = ImageFont.load_default(size=22)
    body = ImageFont.load_default(size=18)
    small = ImageFont.load_default(size=15)
    pen.text((22, 15), f'{case["id"]}   /   seed {seed}', font=title, fill="#18293e")
    for j, row in enumerate(rows):
        x = 20 + 322*j
        pen.text((x, 54), row["arm"], font=title, fill="#18293e")
        pen.text((x+108, 59), f'match sum {row["delta"]:+.4f}', font=small, fill="#434e5d")
    for side, (label, prompt) in enumerate((("Original", case["prompt"]), ("Edited", alternative))):
        y = 91 + side*383
        pen.text((20, y), f"{label}    {prompt}", font=body, fill="#185d64" if not side else "#85421e")
        for j, row in enumerate(rows):
            x = 20 + 322*j
            card.paste(images[side][j].resize((312, 312), Image.Resampling.LANCZOS), (x, y+30))
            margin = row["margin_alt" if side else "margin_orig"]
            net = row["net_alt" if side else "net_orig"]
            pen.text((x, y+349), f"margin {margin:+.4f}     net F1 {net:.4f}", font=small, fill="#253449")
    return card


def save_csv(filename, rows):
    with (OUT / filename).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def report(summary, selected, cfg):
    lines = [
        "# 换色反事实评测", "",
        "在项目根目录执行 `python -m phase2.colors`"
        "。需要原图清单、两批生成记录及 PNG 和本地 SigLIP 权重。缺失样本或配对校验失败时停止汇总。", "",
        f"固定测试集中的 {len(selected)} 张照片符合 phase2.score.foil 规则。每个样本仅替换一个指定颜色词，忽略大小写。"
        "逐对固定噪声、控制条件和采样方案。四列依次为 front、back_eq、hold、full，第一行为原提示词，第二行为替换提示词。", "",
        "| 方案 | 原图命中 | 换色图命中 | 双向均命中 | Δ 均值及 95% 区间 | Δ > 0 | 净 F1 变化及 95% 区间 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        lines.append("| {arm} | {orig_hit_n}/{n} | {alt_hit_n}/{n} | {both_hit_n}/{n} ({both_hit:.1%}) | "
                     "{delta:+.5f} [{delta_low:+.5f}, {delta_high:+.5f}] | {delta_positive_n}/{n} ({delta_positive:.1%}) | "
                     "{net_change:+.5f} [{net_change_low:+.5f}, {net_change_high:+.5f}] |".format(**r))
    lines += [
        "", "## 读表", "",
        "- raw.csv 保留每个配对的四个 SigLIP 余弦分数，字段 s 的首个下标代表生成图，第二个下标代表文本。"
        "orig 和 alt 分别对应原提示词与换色提示词。每个方向的 margin 为与自身文本的分数减去与另一文本的分数。",
        "- Δ = (s_orig_orig − s_orig_alt) + (s_alt_alt − s_alt_orig)。双向均命中要求两项各自为正，"
        "Δ > 0 只要求合计为正，平局不算命中。",
        "- net 为相对同一目标控制图的 F1 减去平移 F1。change 取换色图减原图。"
        "abs_net_change 为逐对净 F1 变化的绝对值。pair_f1 和 pair_excess_f1 直接比较两张生成图的边缘。",
        f"- summary.csv 含各方案均值，contrasts.csv 为左减右。low 和 high 是按照片重采样 {cfg['bootstrap_reps']} 次"
        f"所得的百分位区间，随机种子 {cfg['bootstrap_seed']}。配对比较共享相同的照片索引。",
        "- 这是小样本探索性诊断。全图语义分数不能定位颜色是否落在目标物体上，也无法排除背景变化与颜色先验。"
        "置信区间只覆盖这批照片的抽样波动。每图仅一个生成种子，无法分离种子效应。", "",
        "## 全部配对", "", "[合并缩略图](overview.jpg)", "",
    ]
    for c, seed, _ in selected:
        lines.append(f'- [{c["id"]} · {seed}](pairs/{c["id"]}.jpg)')
    (OUT/"README.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=3, help="CPU threads for SigLIP")
    args = parser.parse_args()
    from phase2.intervene import identity

    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    cfg, cases = load()
    selected = select(cfg, cases)
    ids = fingerprint(cfg), identity(cfg)
    if not selected:
        raise ValueError("No eligible prompts")
    for c, seed, _ in selected:
        for root in ROOTS:
            folder = root / c["id"] / str(seed)
            for name in ["control.png"] + [a+ext for a in ARMS for ext in (".json", ".png")]:
                if not (folder/name).is_file():
                    raise FileNotFoundError(folder/name)
    processor = SiglipProcessor.from_pretrained("models/siglip", local_files_only=True)
    model = SiglipModel.from_pretrained("models/siglip", local_files_only=True,
                                        use_safetensors=True).cpu().float().eval()
    (OUT/"pairs").mkdir(parents=True, exist_ok=True)
    overview = Image.new("RGB", (1320, 431*((len(selected)+1)//2)), "#d6dee3")
    rows = []
    for i, (case, seed, alternative) in enumerate(selected):
        data, images = paired_inputs(case, seed, alternative, cfg, ids)
        batch = score_block(case, seed, alternative, data, images, cfg, processor, model)
        rows.extend(batch)
        card = sheet(case, seed, batch[0]["alt_prompt"], images, batch)
        card.save(OUT/"pairs"/(case["id"]+".jpg"), quality=91, subsampling=0)
        overview.paste(card.resize((660, 431), Image.Resampling.LANCZOS), ((i%2)*660, (i//2)*431))
        print(i+1, len(selected), case["id"], flush=True)
    summary, contrasts = summarize(rows, selected, cfg)
    save_csv("raw.csv", rows)
    save_csv("summary.csv", summary)
    save_csv("contrasts.csv", contrasts)
    overview.save(OUT/"overview.jpg", quality=91, subsampling=0)
    info = dict(original=ids[0], edited=ids[1], manifest=cfg["manifest_sha256"],
                siglip_lock=sha256(Path("configs/siglip.lock.json").read_bytes()).hexdigest(),
                scoring=sha256(Path(__file__).read_bytes()).hexdigest(), device="cpu", dtype="float32",
                photos=len(selected), pairs=len(rows), verified_pngs=2*len(rows),
                bootstrap_seed=cfg["bootstrap_seed"], bootstrap_reps=cfg["bootstrap_reps"])
    (OUT/"verification.json").write_text(json.dumps(info, indent=2)+"\n")
    report(summary, selected, cfg)
    for r in summary:
        print("{arm}  n={n}  both={both_hit:.1%}  delta={delta:+.5f} "
              "[{delta_low:+.5f},{delta_high:+.5f}]  delta>0={delta_positive:.1%}  "
              "net_change={net_change:+.5f}".format(**r))


if __name__ == "__main__":
    main()
