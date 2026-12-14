"""Audit the 16 stored development probes and report local, same-state discrepancies.

Run from the repository root with python -m phase3.probe_report. No model required.
The PNG uses the same font as the phase 2 figures. Set FLOW_CJK_FONT outside macOS.
"""
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from phase2.design import fingerprint, load, schedule, seed_for
from phase2.figures import figure, INK, TEAL, RUST, MUTED, LIGHT, BACK
from scripts.grids import default_grid
from scripts.summarize import save

SRC = Path("results/phase3/probe")
OUT = SRC.parent / "probe_report"
PRIOR = Path("results/phase2")
METRICS = ("cache", "full", "hold", "off", "joint")
REFRESH = (1, 4)
LAYERS = 23


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def previous(cfg, version):
    """Prefer sealed traces. Rows alone can still establish pixel and seed matching."""
    traces, snapshot = PRIOR / "traces.json", PRIOR / "snapshot.json"
    meta = {"source": None, "snapshot_checked": False}
    if traces.exists():
        path = traces
        if snapshot.exists():
            snap = json.loads(snapshot.read_bytes())
            check((snap["experiment"], snap["manifest"], snap["traces_sha256"]) ==
                  (version, cfg["manifest_sha256"], digest(traces)), "Phase 2 snapshot mismatch")
            meta["snapshot_checked"] = True
        rows = json.loads(traces.read_bytes())
    elif (PRIOR / "rows.csv").exists():
        path = PRIOR / "rows.csv"
        with path.open() as f:
            rows = list(csv.DictReader(f))
    else:
        return {}, meta
    subset = [r for r in rows if r["arm"] == "hold" and r["split"] == "dev"]
    indexed = {r["id"]: r for r in subset}
    check(len(indexed) == len(subset) == 16, "Incomplete phase 2 dev hold records")
    meta.update(source=str(path), sha256=digest(path))
    return indexed, meta


def audit(cfg, cases):
    version = [fingerprint(cfg), digest("phase3/probe.py"), digest("phase3/core.py")]
    prior, metadata = previous(cfg, version[0])
    expected = {c["id"]: seed_for(cfg, i) for i, c in enumerate(cases) if c["split"] == "dev"}
    check(len(expected) == 16 and set(expected) == {p.stem for p in SRC.glob("*.json")}, "Wrong probe set")
    records, files, errors = [], {}, []
    for name, seed in expected.items():
        path = SRC / (name + ".json")
        payload = path.read_bytes()
        files[name] = sha256(payload).hexdigest()
        obj = json.loads(payload)
        json.dumps(obj, allow_nan=False)
        check((obj["id"], obj["seed"], obj["version"]) == (name, seed, version), f"Identity mismatch {name}")
        check(re.fullmatch("[a-f0-9]{64}", obj["matched_rgb"]), f"Bad hash {name}")
        rows = obj["rows"]
        check([r["step"] for r in rows] == list(range(1, 7)), f"Wrong step order {name}")
        if prior:
            p = prior[name]
            check((int(p["seed"]), p["image_hash"], p["experiment"], int(p["n_control"]), int(p["n_dit"]))
                  == (seed, obj["matched_rgb"], version[0], 2, 6), f"Hold record mismatch {name}")
            if "sigmas" in p:
                np.testing.assert_allclose(p["sigmas"], default_grid(6), rtol=0, atol=2e-7)
                spec = schedule(p["sigmas"], "hold", cfg["control"])
                check(all(p[k] == v for k, v in spec.items()), f"Hold schedule mismatch {name}")
                np.testing.assert_array_equal([r["h"] for r in rows], -np.diff(p["sigmas"]))
        np.testing.assert_allclose([r["h"] for r in rows], -np.diff(default_grid(6)), rtol=0, atol=2e-7)
        for r in rows:
            step, c, f, j, cos = (r[k] for k in ("step", "cache", "full", "joint", "cos"))
            check(all(r[k] >= 0 for k in METRICS), "Negative RMS")
            layer = np.asarray(r["layers"], dtype=float)
            check(layer.shape == (LAYERS, 2) and np.all(np.isfinite(layer)) and
                  np.max(np.abs(layer[:, 0])) <= 1.00001 and np.min(layer[:, 1]) >= 0, "Invalid layers")
            if step in REFRESH:
                check(c == 0 and j == f and cos is None and (layer[:, 1] == 0).all() and
                      np.max(np.abs(layer[:, 0] - 1)) < 1e-5, "Unexpected drift at refresh")
            else:
                check(c > 0 and cos is not None and abs(cos) <= 1.00001, "Bad cache cosine")
            # Vector identity for RMS values, including interference between the two increments.
            residue = abs(j*j - (c*c + f*f + 2*c*f*(cos or 0)))
            check(residue <= 1e-12 + 2e-5*(c*c + f*f), "Squared RMS decomposition failed")
            errors.append(residue)
            check(("refinement" in r) == ("direction" in r) == (step in (5, 6)), "Wrong refinement step")
            if step in (5, 6):
                check(r["refinement"] > 0 and abs(r["direction"]) <= 1.00001, "Bad refinement")
        records.append(obj)
    metadata["matched_rgb_count"] = len(prior)
    return records, dict(version=version, phase2=metadata, inputs=files, max_squared_rms_residual=max(errors))


def summarize(records, cfg):
    rows, layers, steps, contrasts = [], [], [], []
    n = len(records)
    idx = np.random.default_rng(cfg["bootstrap_seed"]).integers(n, size=(cfg["bootstrap_reps"], n))

    def interval(x):
        lo, hi = np.percentile(x[idx].mean(axis=1), [2.5, 97.5])
        return float(x.mean()), float(lo), float(hi)

    def estimate(row, key, x):
        values = (None, None, None) if x is None else interval(x)
        row[key], row[key + "_low"], row[key + "_high"] = values

    def paired(step, label, delta):
        mu, lo, hi = interval(delta)
        contrasts.append(dict(step=step, contrast=label, n=n, delta=mu, low=lo, high=hi,
                              wins=int(sum(delta > 0)), ties=int(sum(delta == 0)), losses=int(sum(delta < 0))))

    by_step = []
    for step in range(1, 7):
        batch = [o["rows"][step-1] for o in records]
        check(len({r["h"] for r in batch}) == 1, "Inconsistent interval length")
        x = {k:np.array([r[k] for r in batch]) for k in METRICS}
        by_step.append(x)
        r = dict(step=step, h=batch[0]["h"], refresh=step in REFRESH, n=n)
        for key, v in x.items():
            estimate(r, key, v)
        estimate(r, "cos", None if step in REFRESH else np.array([a["cos"] for a in batch]))
        for key in ("refinement", "direction"):
            estimate(r, key, np.array([a[key] for a in batch]) if step >= 5 else None)
        ratios = np.array([a["full"]/a["refinement"] for a in batch]) if step >= 5 else None
        estimate(r, "refinement_ratio", ratios)
        for a, b in (("full", "cache"), ("hold", "cache"), ("hold", "full"), ("off", "full"),
                     ("joint", "full")):
            paired(step, f"{a}-{b}", x[a]-x[b])
        if step >= 5:
            paired(step, "full-refinement", x["full"] - np.array([a["refinement"] for a in batch]))
        layer = np.array([a["layers"] for a in batch])
        estimate(r, "layer_relative", layer[:, :, 1].mean(axis=1))
        estimate(r, "layer_cos", layer[:, :, 0].mean(axis=1))
        steps.append(r)
        for j in range(LAYERS):
            entry = dict(step=step, layer=j+1, n=n)
            estimate(entry, "cos", layer[:, j, 0])
            estimate(entry, "relative", layer[:, j, 1])
            layers.append(entry)
        for i, (o, a) in enumerate(zip(records, batch)):
            rows.append(dict(id=o["id"], seed=o["seed"], step=step, h=a["h"],
                **{k:a[k] for k in METRICS}, cos=a["cos"], refinement=a.get("refinement"),
                direction=a.get("direction"), refinement_ratio=ratios[i] if step >= 5 else None,
                layer_relative=layer[i, :, 1].mean(), layer_cos=layer[i, :, 0].mean()))
    for k in ("joint", "full", "hold", "cache"):
        for j in (1, 2, 3, 4, 6):
            paired(5, f"{k}_5-{k}_{j}", by_step[4][k] - by_step[j-1][k])
    peaks = {k: (np.argmax([d[k] for d in by_step], axis=0)+1).tolist() for k in METRICS}
    counts = {k: [v.count(i) for i in range(1, 7)] for k, v in peaks.items()}
    return rows, layers, steps, contrasts, counts


def plot(steps, layers, peaks):
    im, d, text = figure((1800, 1220))
    left, width = 210, 252
    def center(i):
        return left + (i+.5)*width
    def color(v):
        u = min(1, max(0, v/2))
        return tuple(round(a*(1-u)+b*u) for a,b in zip((232,239,235), (4,85,81)))
    top = int(np.argmax(peaks["joint"])) + 1
    text(60, 60, f'{peaks["joint"][top-1]} 张开发图的联合偏差均在第 {top} 步达到最大', 46, INK, True)
    text(62, 125, 'SD3.5 Medium   /   16 张开发图   /   沿第 1、4 步刷新控制的同一轨迹，在相同状态比较单次更新', 26, MUTED)
    d.line((60,167,1740,167), fill=INK, width=2)
    text(62, 210, '局部终点差   RMS × 1,000', 29, INK, True)
    for x, col, label in [(535, RUST, "缓存与刷新"), (865, TEAL, "逐次刷新时一步与两半步"), (1340, INK, "缓存一步与刷新两半步")]:
        if col == INK:
            d.ellipse((x,199,x+21,220), fill=col)
        else:
            d.rectangle((x,199,x+21,220), fill=col)
        text(x+35, 210, label, 24, col, True)
    ymin, ymax = 565, 265
    scale = np.ceil(max(r[k+"_high"] for r in steps for k in ("full","cache","joint"))*100)/100
    def y(v):
        return ymin - v / scale * (ymin-ymax)
    for v in np.linspace(0, scale, 6):
        d.line((left,y(v),left+width*6,y(v)), fill=LIGHT, width=2)
        text(left-26, y(v), f"{1000*v:.0f}", 22, MUTED, anchor="rm")
    for i, r in enumerate(steps):
        x = center(i)
        text(x,603, f'第 {i+1} 步' + (' · 刷新' if r['refresh'] else ''), 26, INK, True, "mm")
        text(x,643, f'h = {r["h"]:.4f}', 23, MUTED, anchor="mm")
        for key, z, col in (("cache",x-57,RUST), ("full",x,TEAL), ("joint",x+57,INK)):
            mid, lo, hi = (y(r[key+s]) for s in ("", "_low", "_high"))
            if key != "joint" and r[key]:
                d.rectangle((z-21,mid,z+21,ymin), fill=col)
            if r[key]:
                d.line((z,lo,z,hi), fill=INK, width=3)
                for t in (lo,hi):
                    d.line((z-8,t,z+8,t), fill=INK, width=3)
            if key == "joint":
                d.ellipse((z-8,mid-8,z+8,mid+8), fill=INK)
                d.rectangle((z-30,hi-35,z+30,hi-8),fill=BACK)
                text(z,hi-21,f'{r[key]*1000:.1f}',22,INK,True,"mm")
    d.line((60,686,1740,686), fill=LIGHT, width=2)
    text(62,729,'控制残差的相对变化',29,INK,True)
    text(413,729,'每层计算 RMS(刷新 − 缓存) / RMS(刷新)，再对照片取均值',23,MUTED)
    for j in range(221):
        d.line((1405+j,718,1405+j,740),fill=color(j/110))
    text(1392,729,'0',22,MUTED,anchor='rm')
    text(1639,729,'2.0',22,MUTED)
    for a in layers:
        x, y0 = left+width*(a["step"]-1), 782+(a["layer"]-1)*13
        d.rectangle((x+3,y0,x+width-3,y0+11),fill=color(a["relative"]))
        if a["step"] == 1 and a["layer"] in (1,6,12,18,23):
            text(left-26,y0+6,f'第 {a["layer"]} 层',22,MUTED,anchor='rm')
    text(62,1129,'黑点表示联合偏差，线段表示按照片重采样的 95% 区间。两项偏差的方向可能不同，长度不能直接相加。',23,INK)
    text(62,1173,'第 6 步的控制残差变化大，但步长很短。局部终点差只反映更新对计算方式的敏感性，不能代表最终图像质量。',23,MUTED)
    im.save(OUT / "probe.png")


def main():
    cfg, cases = load()
    records, audit_log = audit(cfg, cases)
    rows, layers, steps, comparisons, peaks = summarize(records, cfg)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, table in (("steps",steps), ("layers",layers), ("per_image",rows), ("contrasts",comparisons)):
        save(OUT / (name+".csv"), table)
    plot(steps, layers, peaks)
    summary = dict(n=len(records), split="dev", script=digest(__file__), audit=audit_log,
        bootstrap=dict(seed=cfg["bootstrap_seed"], repeats=cfg["bootstrap_reps"], unit="image",
                       interval="paired percentile 95%, exploratory, unadjusted"),
        definitions=dict(cache="RMS(F1-S1)", full="RMS(F2-F1)", hold="RMS(S2-S1)", off="RMS(O2-O1)",
            joint="RMS(F2-S1)", cos="cos(F1-S1,F2-F1)", refinement="RMS(F4-F2)",
            refinement_ratio="mean across images of full/refinement", direction="cos(F2-F1,F4-F2)",
            states="Local endpoints from the same hold state. F refreshes at each substep, S freezes the current hold residual, O disables control. Suffix = Euler substeps.",
            layers="23 ControlNet outputs. Relative change uses fresh residual RMS as denominator. Both CFG branches pooled.",
            caution="These are local endpoint differences, not exact integration errors or image quality. Two half-steps are an approximate target."),
        peak_counts_by_step=peaks, steps=steps)
    (OUT/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print("Verified",len(records),"dev cases, phase 2 RGB matches",audit_log["phase2"]["matched_rgb_count"])
    print("Step 5", steps[4])


if __name__ == "__main__":
    main()
