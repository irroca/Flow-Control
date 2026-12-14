"""Audit the five six-step schedules on the original held-out photos. No model calls."""
from __future__ import annotations

import csv
from hashlib import sha256
from itertools import combinations, product
import json
from math import fsum, isclose, isfinite
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
TRACES = ROOT / "results/budget/traces.json"
SENSITIVITY = ROOT / "results/sensitivity_rows.csv"
OUT = ROOT / "results/phase2/audit"
MASKS = {"front6": "110000", "spread6": "100100", "back6": "000011",
         "base6": "111111", "off6": "000000"}
SEEDS = (317, 941)
EDGE = ("f1", "excess_f1")
METRICS = EDGE + ("siglip",)
AUX = ("precision", "recall", "shift_f1", "target_density", "pred_density")
DEFAULT = (100, 200, 2)
SETTINGS = (DEFAULT, (100, 200, 1), (100, 200, 4), (50, 100, 2))


def require(condition, context):
    if not condition:
        raise ValueError(context)


def export(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load():
    records = {}
    for r in json.loads(TRACES.read_bytes()):
        if r["split"] != "test" or r["arm"] not in MASKS:
            continue
        key = r["id"], r["seed"], r["arm"]
        require(key not in records, f"Duplicate {key}")
        require(r["n_dit"] == len(r["update_norms"]) == 6 and len(r["sigmas"]) == 7, key)
        require(r["weights"] == [0.8 * int(t) for t in MASKS[r["arm"]]], key)
        require(r["n_control"] == MASKS[r["arm"]].count("1"), key)
        require(all(isfinite(r[k]) for k in METRICS + AUX), key)
        require(all(map(isfinite, r["update_norms"])), key)
        require(isclose(r["f1"] - r["shift_f1"], r["excess_f1"], abs_tol=1e-12), key)
        records[key] = r
    ids = sorted({key[0] for key in records})
    require(len(ids) == 8 and set(records) == set(product(ids, SEEDS, MASKS)), "Incomplete panel")
    require(len({r["experiment"] for r in records.values()}) == 1, "Mixed experiments")
    for i, s in product(ids, SEEDS):
        group = [records[i, s, a] for a in MASKS]
        for k in ("noise_hash", "condition_hash", "sigmas", "target_density", "cfg_batch", "gpu"):
            require(all(r[k] == group[0][k] for r in group), (i, s, k))
    variants = {setting: {} for setting in SETTINGS}
    with SENSITIVITY.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["run"] != "budget" or r["arm"] not in MASKS or r["id"] not in ids:
                continue
            key = r["id"], int(r["seed"]), r["arm"]
            setting = tuple(int(r[k]) for k in ("low", "high", "radius"))
            require(key in records and key not in variants[setting], (setting, key))
            vals = {k: float(r[k]) for k in EDGE + AUX}
            require(all(map(isfinite, vals.values())), (key, setting))
            require(isclose(vals["excess_f1"], vals["f1"] - vals["shift_f1"], abs_tol=1e-12), key)
            require(vals["target_density"] == records[key]["target_density"], (key, setting))
            if setting == DEFAULT:
                require(all(v == records[key][k] for k, v in vals.items()), (key, "default mismatch"))
            variants[setting][key] = vals
    require(all(x.keys() == records.keys() for x in variants.values()), "Incomplete sensitivity panel")
    return ids, records, variants


def exact_p(deltas):
    """Enumerate photo-level paired flips. Include ties and the observed arrangement."""
    d = tuple(deltas)
    observed = abs(fsum(d))
    hits = sum(abs(fsum(s * v for s, v in zip(signs, d))) >= observed
               for signs in product((-1, 1), repeat=len(d)))
    return hits / (2 ** len(d))


def delta(panel, ids, a, b, metric):
    paired = {(i, s): panel[i, s, a][metric] - panel[i, s, b][metric] for i, s in product(ids, SEEDS)}
    by_photo = {i: fmean(paired[i, s] for s in SEEDS) for i in ids}
    result = dict(left=a, right=b, metric=metric, n=len(ids), mean_delta=fmean(by_photo.values()),
                  wins=sum(x > 0 for x in by_photo.values()), ties=sum(x == 0 for x in by_photo.values()),
                  p_exact=exact_p(by_photo.values()))
    for s in SEEDS:
        result[f"delta_{s}"] = fmean(paired[i, s] for i in ids)
    return result, by_photo


def make_tables(ids, records, variants):
    averages = {(i, a): {m: fmean(records[i, s, a][m] for s in SEEDS) for m in METRICS + AUX}
                for i, a in product(ids, MASKS)}
    export("photos.csv", [dict(id=i, arm=a, **row) for (i, a), row in averages.items()])
    require(len({tuple(row["sigmas"]) for row in records.values()}) == 1, "Different sigma grids")
    grid = next(iter(records.values()))["sigmas"]
    mass = {a: fsum(abs(x-y)*w for x, y, w in zip(grid, grid[1:], records[ids[0], SEEDS[0], a]["weights"]))
            for a in MASKS}
    export("arms.csv", [dict(arm=a, mask=mask, sigma_weighted_scale=mass[a], **{
        m: fmean(averages[i, a][m] for i in ids) for m in METRICS + AUX}) for a, mask in MASKS.items()])
    densest = max(ids, key=lambda i: averages[i, "front6"]["target_density"])
    comparisons, omissions, sensitivities = [], [], []
    for a, b in combinations(MASKS, 2):
        for metric in METRICS:
            result, by_photo = delta(records, ids, a, b, metric)
            mu = result["mean_delta"]
            loo = {i: fmean(v for j, v in by_photo.items() if i != j) for i in ids}
            influence = max(ids, key=lambda i: abs(loo[i] - mu))
            omitted = {influence, densest}
            result.update(most_influential=influence, without_influential=loo[influence],
                          densest=densest, without_densest=loo[densest],
                          without_both=fmean(v for i, v in by_photo.items() if i not in omitted),
                          loo_min=min(loo.values()), loo_max=max(loo.values()))
            comparisons.append(result)
            for i in ids:
                remaining = [v for j, v in by_photo.items() if i != j]
                omissions.append(dict(left=a, right=b, metric=metric, omitted=i, photo_delta=by_photo[i],
                                      mean_without=loo[i], change=loo[i] - mu, p_without=exact_p(remaining)))
        for (lo, hi, rad), panel in variants.items():
            for metric in EDGE:
                row, _ = delta(panel, ids, a, b, metric)
                sensitivities.append(dict(low=lo, high=hi, radius=rad, **row))
    # Treat the 10 contrasts x 3 metrics at the default setting as one exploratory family.
    previous = 0.0
    for rank, row in enumerate(sorted(comparisons, key=lambda r: r["p_exact"])):
        previous = min(1.0, max(previous, (len(comparisons) - rank) * row["p_exact"]))
        row["p_holm_30"] = previous
    export("contrasts.csv", comparisons)
    export("leave_one_out.csv", omissions)
    export("sensitivity.csv", sensitivities)
    return comparisons, averages, sensitivities, mass


def prefix_checks(ids, records):
    checks = []
    for a, b, n in (("front6", "base6", 2), ("back6", "off6", 4), ("spread6", "front6", 1)):
        require(MASKS[a][:n] == MASKS[b][:n] and MASKS[a][n] != MASKS[b][n], (a, b))
        for i, s, t in product(ids, SEEDS, range(n+1)):
            x, y = (records[i, s, arm]["update_norms"][t] for arm in (a, b))
            checks.append(dict(left=a, right=b, id=i, seed=s, step=t+1, shared_prefix=int(t < n),
                               norm_left=x, norm_right=y, abs_diff=abs(x-y), equal=int(x == y)))
    export("prefix_norms.csv", checks)
    return checks


def report(summary, averages, sensitivity, mass, checks):
    main = [row for row in summary if row["left"] == "front6"]
    shared = [r for r in checks if r["shared_prefix"]]
    changed = [r for r in checks if not r["shared_prefix"]]
    lines = [
        "# 首轮六步控制的独立复核", "",
        "只读取原始 budget 测试集的 8 张图、2 个固定种子和 5 个六步方案。默认 Canny 阈值为 100/200，容差半径为 2 像素。"
        "以图为单位，先对相同输入和种子的两方案作差，再在每张图内部平均两种子，最后等权平均 8 张图。正值表示 front6 得分更高。", "",
        "| 对照 | 指标 | 均差 | 317 | 941 | 胜图数 | 精确 p | Holm p | 影响最大 | 去掉该图 | 去掉最密图 | 两者均去掉 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for r in main:
        lines.append("| {right} | {metric} | {mean_delta:+.5f} | {delta_317:+.5f} | {delta_941:+.5f} | "
                     "{wins}/8 | {p_exact:.5f} | {p_holm_30:.5f} | {most_influential} | {without_influential:+.5f} | "
                     "{without_densest:+.5f} | {without_both:+.5f} |".format(**r))
    lines += ["", "双侧精确检验枚举 256 种逐图符号翻转，统计绝对均差至少达到观测值的比例，包含相等情况。"
              "这要求零假设下各图配对差的符号可独立交换。Holm 校正覆盖默认设置下全部 10 对方案、3 项指标。"
              "样本较小且已探索多个方案，结果仅用于提出后续假设，不能以不显著推断等效。", "",
              "## 个例影响", "",
              "影响按删除一张照片后总体均差变化的绝对值排序，最密图按目标边缘占比选择。以下为事后敏感性分析，主结果保留全部样本。", ""]
    for photo in ("guitar", "gravel"):
        for arm in ("front6", "spread6", "back6"):
            lines.append(f"- {photo} / {arm} 的目标边缘占比为 " +
                         "{target_density:.2%}，精确率 {precision:.4f}，召回率 {recall:.4f}，"
                         "F1 {f1:.4f}，平移后 F1 {shift_f1:.4f}，差值 {excess_f1:+.4f}。".format(**averages[photo, arm]))
    lines += ["", "guitar 上，front6 较 spread6 和 back6 的精确率和召回率同时提升，且平移后的重合度变化小于原始 F1 变化。"
              "gravel 在平移后仍有很高的重合度，因此原始 F1 难以反映位置控制。仅凭这些标量无法判断画面质量或因果机制。", "",
              "SigLIP 受 brick 的影响最大。该图上 front6 和 spread6 的两种子平均分分别为 "
              f"{averages['brick', 'front6']['siglip']:.4f} 和 {averages['brick', 'spread6']['siglip']:.4f}。"
              "去掉这张图后，两方案的 SigLIP 总体均差由负转正。", "",
              "## 评测口径变化", "",
              "表中均为 front6 减对照的 excess_f1。目标边缘占比保持不变，变化发生在评测阶段，无新增生成样本。", "",
              "| 阈值 | 半径 | spread6 | back6 | base6 | off6 |", "|---|---:|---:|---:|---:|---:|"]
    for lo, hi, rad in SETTINGS:
        vals = [r["mean_delta"] for r in sensitivity if r["left"] == "front6" and r["metric"] == "excess_f1"
                and (r["low"], r["high"], r["radius"]) == (lo, hi, rad)]
        lines.append(f"| {lo}/{hi} | {rad} | " + " | ".join(f"{v:+.5f}" for v in vals) + " |")
    lines += ["", "## 共享前缀", "",
              "front6、spread6、back6 各启用两次控制，覆盖的噪声区间不同。将每步控制权重乘以该步 σ 变化的绝对值再求和，依次得到 "
              f"{mass['front6']:.4f}、{mass['spread6']:.4f}、{mass['back6']:.4f}。"
              "此量只描述采样网格和设定参数，无法量化控制分支实际改变了多少速度。", "",
              "每组包含 16 个图像与种子配对。比较 front6 与 base6 前 2 步、back6 与 off6 前 4 步、spread6 与 front6 第 1 步。"
              f"共享前缀中 {sum(r['equal'] for r in shared)}/{len(shared)} 个已保存的更新范数完全相同。"
              f"首次控制开关不同的步骤有 {sum(not r['equal'] for r in changed)}/{len(changed)} 对范数不同。"
              "记录只含标量范数，无法验证更新向量或潜变量相等。", "",
              "## 复现", "", "在项目根目录运行 `python phase2/audit.py`。仅依赖 Python 标准库。", ""]
    for path in (TRACES, SENSITIVITY):
        lines.append(f"- `{path.relative_to(ROOT)}` SHA-256 `{sha256(path.read_bytes()).hexdigest()}`")
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    ids, rows, variants = load()
    report(*make_tables(ids, rows, variants), prefix_checks(ids, rows))
    print(f"Audited {len(rows)} test records and {sum(map(len, variants.values()))} sensitivity records.")
