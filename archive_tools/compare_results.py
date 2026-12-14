"""Compare replay score tables, decisions and benchmarks against the sealed study.

    python -B archive_tools/compare_results.py --out reproduction/20261214/checks/results.json
    python -B archive_tools/compare_results.py --replay . --out /tmp/self-check.json

Both input arguments are roots *containing* results/. Only the specified new JSON
file is written. Exit 0 means complete and equal stable fields, 1 means differences,
2 means missing or malformed inputs. Uses Python's standard library only.

This compares recorded evidence. Use verify_early.py and verify_late.py for PNGs
and tensors. The training summary here concerns the frozen heads used to render
the images. See retrain/comparison.json for the independent refit.
"""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import StringIO
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median
import sys


PINS = {
    "integrity.sha256": "7a8ba659e700e16920893fa1592f4cf6b189439997da547736f0d33263e091ff",
    "phase2/files.sha256": "56688544c0bcce43210a697b2344019eb6e2433433c93237e464f7cbc37149df",
    "phase3/files.sha256": "0e045f3dee3180a498298717c519c87300652bf8c095dfdce377a057fcbcb99d",
    "phase4/files.sha256": "558f52e8ddd4794d0bf0ae95cead43bcfd64d6b6ab2b8725f2b0796c0ddb0ba4",
}
EXCLUDED = {
    "qkv.csv": "GPU kernel diagnostic outside the image-generation benchmarks",
    "phase2/latency_interrupted.csv": "interrupted timing",
    "phase3/bench/raw.csv": "incomplete timing",
    "phase3/bench/isolated/raw.csv": "incomplete timing",
}
# Historical development exports outside the four manifests, repeated in phase2 proper.
DEV = {"phase2-dev/" + name + ".csv" for name in ("rows", "contrasts", "per_image", "summary", "probe")}
DOCS = (
    "phase2/decision.json", "phase2/verification.json", "phase2/snapshot.json",
    "phase2/stock.json", "phase2/colors/verification.json", "phase2/factorial/verification.json",
    "phase3/test/quality.json", "phase3/grid/decision.json", "phase3/grid_refs/audit.json",
    "phase3/probe_report/summary.json", "phase4/decision.json", "phase4/sensitivity.json",
    "phase4/audit-remote.json", "phase4/models.json", "phase4/crosscheck.json", "phase4/rescore.json",
)
# Tables containing one record per rendered file, including replicated outputs.
RENDERS = {
    "pilot/rows.csv": 264, "budget/rows.csv": 240, "phase2/rows.csv": 2880,
    "phase2/colors/raw.csv": 88, "phase2/tail/rows.csv": 80, "phase2/factorial/rows.csv": 64,
    "phase3/oracle/rows.csv": 128, "phase3/val/rows.csv": 56, "phase3/test/rows.csv": 576,
    "phase3/positions/rows.csv": 144, "phase3/relocate/rows.csv": 128,
    "phase3/grid/rows.csv": 256, "phase3/grid_refs/rows.csv": 256, "phase4/rows.csv": 1700,
}
TIMING = {
    "phase2/timing.csv": "phase2/timing_summary.csv",
    "phase3/bench/clean/raw.csv": "phase3/bench/clean/summary.csv",
    "phase3/bench/clean/heads.csv": "phase3/bench/clean/heads_summary.csv",
    **{folder + "/raw.csv": folder + "/summary.csv" for folder in (
        "phase3/bench/grid", "phase4/latency/p0", "phase4/latency/panel")},
}
IDENTIFIERS = ("run split id seed arm arm_a arm_b contrast metric group left right "
               "step layer omitted size kind bin grid effect tau round").split()
CALLS = {"n_dit", "n_control", "n_head", "computed_dit", "computed_control", "diagnostic_dit",
         "cfg_batch", "area", "reuse", "applications", "sigma_weighted_scale"}
RUNTIME = {"gpu", "seconds", "seconds1", "seconds2", "denoise_s", "peak_gib", "peak_max",
           "fit_seconds", "median_s", "p90_s", "total_ms", "ms_per_call"}
CHANGING = {"runtime", "runtime_digest"}
# The phase 2 trace contains time, peak memory and GPU ordinal, so its digest can change.
CHANGING_JSON = {
    "phase2/snapshot.json": ("traces_sha256", "blocks_sha256"),
    "phase2/verification.json": ("max_peak_gib",),
    "phase3/probe_report/summary.json": ("audit.phase2.sha256",),
}


def original_hashes(root):
    hashes = {}
    for manifest, expected in PINS.items():
        data = (root / manifest).read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"Changed original manifest: {manifest}")
        for line in data.decode().splitlines():
            h, name = line.split("  ", 1)
            if name.startswith("results/"):
                hashes[name.removeprefix("results/")] = h
    return hashes


def read_table(data):
    reader = csv.DictReader(StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    fields = reader.fieldnames or []
    rows = list(reader)
    if not rows or not fields or len(set(fields)) != len(fields):
        raise ValueError("Empty table or repeated column")
    if any(None in row or None in row.values() for row in rows):
        raise ValueError("Row width does not match header")
    return fields, rows


def index(rows, keys):
    result = {}
    for row in rows:
        k = tuple(row[f] for f in keys)
        if not all(k) or k in result:
            raise ValueError(f"Missing or duplicate identifier {k}")
        result[k] = row
    return result


def category(name, row, field):
    if field in RUNTIME or (name in TIMING.values() and field not in
                            {"n", "unit", "clients_min", "clients_max"}):
        return "runtime"
    if row.get("metric") in RUNTIME and field in ("delta", "low", "high", "positive"):
        return "runtime"
    if name == "phase2/blocks.csv":
        return "runtime_digest"
    if field in CALLS:
        return "calls"
    if field.startswith("image_hash"):
        return "rgb"
    if field.endswith("_hash") or field in ("experiment", "device", "resolution", "prompt", "alt_prompt"):
        return "provenance"
    return "values"


def number(value):
    try:
        x = float(value)
    except (ValueError, TypeError):
        return None
    return x if isfinite(x) else None


def render_hash(name, row):
    # Exclude anchors already present in the main or tail study.
    if name == "phase2/tail/rows.csv" and row["arm"] in {"front", "hold", "full", "off"}:
        return None
    if name == "phase2/factorial/rows.csv" and row["arm"] in {"full", "hold"}:
        return None
    return row["image_hash_alt" if name == "phase2/colors/raw.csv" else "image_hash"]


def compare_table(name, data, report, renders):
    (columns, left), (headers, right) = map(read_table, data)
    report.update(rows=[len(left), len(right)], columns=[len(columns), len(headers)])
    if set(columns) != set(headers):
        raise ValueError(f"Changed columns: {sorted(set(columns) ^ set(headers))}")
    keys = [f for f in IDENTIFIERS if f in columns]
    if "radius" in columns:
        keys.extend(("low", "high", "radius"))
    if not keys:
        raise ValueError("No key for table")
    a, b = (index(rows, keys) for rows in (left, right))
    report.update(keys=keys, common=len(a.keys() & b.keys()), order_equal=list(a) == list(b))
    for key, ids in (("missing", a.keys() - b.keys()), ("extra", b.keys() - a.keys())):
        if ids:
            report[key] = sorted(ids)
    report["stable_equal"] = a.keys() == b.keys()
    fields = [f for f in columns if f not in keys]
    changes = {}
    counts = defaultdict(Counter)
    for k in sorted(a.keys() & b.keys()):
        old, new = a[k], b[k]
        touched = set()
        for f in fields:
            kind = category(name, old, f)
            counts[kind]["cells"] += 1
            x, y = old[f], new[f]
            if x == y:
                continue
            counts[kind]["changed_cells"] += 1
            touched.add(kind)
            if kind not in CHANGING:
                report["stable_equal"] = False
            # A single contrast column mixes runtime and quality statistics.
            label = f"{f}:{kind}" if "metric" in columns and kind == "runtime" else f
            entry = changes.setdefault(label, dict(category=kind, changed=0, first_key=k, original=x, replay=y))
            entry["changed"] += 1
            p, q = number(x), number(y)
            if p is not None and q is not None:
                delta = abs(p - q)
                if delta > entry.get("max_abs_diff", -1):
                    entry.update(max_abs_diff=delta, max_key=k)
        for kind in touched:
            counts[kind]["changed_rows"] += 1
    report.update(counts=counts, differences=changes)
    if name in RENDERS:
        per_side = [{k: h for k, row in rows.items() if (h := render_hash(name, row)) is not None}
                    for rows in (a, b)]
        if len(per_side[0]) != RENDERS[name]:
            raise ValueError("Unexpected original render count")
        for store, hashes in zip(renders, per_side):
            store.update({(name, *k): h for k, h in hashes.items()})
        report["rendered_outputs"] = [len(x) for x in per_side]
        budget = [k for k in ("n_dit", "n_control", "computed_dit", "computed_control", "diagnostic_dit")
                  if k in columns]
        if budget:
            report["summed_over_rendered_outputs"] = [
                {f: sum(int(rows[k][f]) for k in hashes) for f in budget}
                for rows, hashes in zip((a, b), per_side)]
    return left, right


def compare_doc(name, data, report, highlights):
    docs = [json.loads(x) for x in data]
    changes = []

    def visit(a, b, path):
        if type(a) is type(b):
            if isinstance(a, dict) and a.keys() == b.keys():
                for k in sorted(a):
                    visit(a[k], b[k], path + [k])
                return
            if isinstance(a, list) and len(a) == len(b):
                for i, (x, y) in enumerate(zip(a, b)):
                    visit(x, y, path + [str(i)])
                return
            if a == b:
                return
        field = ".".join(path)
        changes.append(dict(path=field, original=a, replay=b,
                            runtime=field in CHANGING_JSON.get(name, ())))

    visit(*docs, [])
    report.update(stable_equal=all(c["runtime"] for c in changes), differences=changes)
    selected = {
        "phase2/decision.json": ("contrast", "n", "structure", "text"),
        "phase2/verification.json": ("samples", "physical_dit", "physical_control", "probes"),
        "phase3/test/quality.json": ("primary", "joint", "teacher_velocity"),
        "phase3/grid/decision.json": ("primary", "joint", "posthoc_joint"),
        "phase4/decision.json": ("primary", "consistency", "primary_pass", "ref30_gap_recovery"),
        "phase4/audit-remote.json": ("generated", "verified_raw_png", "physical_calls"),
    }
    if name in selected:
        highlights[name] = {which: {k: d[k] for k in selected[name]}
                            for which, d in zip(("original", "replay"), docs)}


def timing(raw, summary):
    """Recompute medians independently of the benchmark scripts for each run."""
    field = "ms_per_call" if "ms_per_call" in raw[0] else "seconds"
    measure = "median_s" if "median_s" in summary[0] else "median"
    groups = defaultdict(dict)
    for r in raw:
        if r["clients_before"] != "1" or r["clients_after"] != "1":
            raise ValueError("Benchmark GPU was shared")
        times = groups[r["arm"]]
        value = number(r[field])
        if r["round"] in times or value is None or value <= 0:
            raise ValueError("Invalid timing or duplicate round")
        if field == "ms_per_call" and not isclose(value * int(r["repeats"]), float(r["total_ms"]), rel_tol=1e-12):
            raise ValueError("Correction timing inconsistent with repeat count")
        times[r["round"]] = value
    if {r["arm"] for r in summary} != groups.keys():
        raise ValueError("Summary arms do not match raw timings")
    medians = {arm: median(values.values()) for arm, values in groups.items()}
    out = {}
    for r in summary:
        arm = r["arm"]
        x = groups[arm]
        n = len(x)
        if set(x) != {str(i + 1) for i in range(n)} or n != int(r["n"]) or medians[arm] != float(r[measure]):
            raise ValueError(f"Bad timing summary: {arm}")
        row = {measure: medians[arm], "n": n}
        if "peak_gib" in r:
            row["peak_gib"] = max(float(z["peak_gib"]) for z in raw if z["arm"] == arm)
        if "full" in groups:
            savings = median(1 - x[i] / groups["full"][i] for i in x)
            for key in ("paired_saving_vs_full", "median_paired_saving_vs_full", "median_paired_saving"):
                if key in r:
                    row[key] = savings
            for key in ("faster_than_full", "faster"):
                if key in r:
                    row[key] = sum(x[i] < groups["full"][i] for i in x)
            if "saving_vs_full" in r:
                row["saving_vs_full"] = 1 - medians[arm] / medians["full"]
        if "paired_delta_vs_split_ms" in r:
            row["paired_delta_vs_split_ms"] = 1000 * median(x[i] - groups["split"][i] for i in x)
        if "median_paired_delta_vs_hold_ms" in r:
            row["median_paired_delta_vs_hold_ms"] = 1000 * median(x[i] - groups["hold"][i] for i in x)
        if "full30" in groups:
            row["speedup_vs_full30"] = medians["full30"] / medians[arm]
            row["paired_saving_vs_full30"] = median(1 - x[i] / groups["full30"][i] for i in x)
        for k, v in row.items():
            if not isclose(v, float(r[k]), rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(f"Bad paired statistic: {arm}/{k}")
        out[arm] = row
    return dict(measure=field, raw_rows=len(raw), exclusive=True, arms=out)


def compare(original, replay):
    hashes = original_hashes(original)
    tables = {n for n in hashes if n.endswith(".csv") and n not in EXCLUDED} | DEV
    results, docs, highlights, bench, errors = {}, {}, {}, {}, {}
    renders = ({}, {})
    timed = {}
    for name in sorted(tables | set(DOCS)):
        entry = {}
        (results if name in tables else docs)[name] = entry
        new_path = name
        if name == "phase3/train/summary.csv" and replay.resolve() != original.resolve():
            new_path = "phase3/training_summary_recomputed.csv"
            entry["replay_path"] = new_path
        try:
            data = [(original / name).read_bytes(), (replay / new_path).read_bytes()]
            digests = [sha256(d).hexdigest() for d in data]
            entry.update(sha256=digests, byte_equal=digests[0] == digests[1], pinned=name in hashes)
            if name not in DEV and hashes[name] != digests[0]:
                raise ValueError("Original result differs from sealed digest")
            if name in tables:
                rows = compare_table(name, data, entry, renders)
                if name in TIMING or name in TIMING.values():
                    timed[name] = rows
            else:
                compare_doc(name, data, entry, highlights)
        except (OSError, csv.Error, ValueError, KeyError, IndexError, TypeError) as exc:
            entry["stable_equal"] = False
            errors[name] = str(exc)
    for raw, summary in TIMING.items():
        if raw not in timed or summary not in timed:
            continue
        try:
            bench[raw] = {"original": timing(timed[raw][0], timed[summary][0]),
                          "replay": timing(timed[raw][1], timed[summary][1])}
        except (ValueError, KeyError, TypeError) as exc:
            errors[raw] = str(exc)
    a, b = renders
    changed = [k for k, v in {**results, **docs}.items() if not v["stable_equal"] and k not in errors]
    return {
        "status": "incomplete" if errors else "different" if changed else "equal_stable_fields",
        "self_comparison": original.samefile(replay) if replay.is_dir() else False,
        "scope": {
            "arrays": "Original first, replay second. CSV cells compared exactly after key alignment.",
            "runtime": "Times, GPU ordinals, peak memory and time-derived statistics may vary.",
            "runtime_digest": "Phase 2 trace and block digests include run-specific timing data.",
            "calls": "Row sums count logical calls per rendered file. Physical calls with reuse are separate.",
            "renders": "Counts from score tables. Includes repeated outputs, excludes reused tail/factorial anchors.",
            "training": "Frozen heads used for inference. Compare independent refit via retrain/comparison.json.",
            "excluded_csv": EXCLUDED, "unsealed_development_exports": sorted(DEV),
        },
        "coverage": {
            "csv_expected": len(tables), "csv_compared": sum(k not in errors for k in results),
            "csv_same_bytes": sum(v.get("byte_equal", False) for v in results.values()),
            "csv_stable_equal": sum(v["stable_equal"] for v in results.values()),
            "json_expected": len(DOCS), "json_compared": sum(k not in errors for k in docs),
            "render_paths_expected": sum(RENDERS.values()), "render_paths": [len(a), len(b)],
            "distinct_recorded_rgb_hashes": [len(set(x.values())) for x in renders],
            "matched_rgb_at_same_key": sum(a[k] == b[k] for k in a.keys() & b.keys()),
            "benchmarks_checked": len(bench),
        },
        "changed_stable_fields": changed, "errors": errors, "highlights": highlights,
        "benchmarks": bench, "tables": results, "documents": docs,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--original", type=Path, default=Path("."))
    ap.add_argument("--replay", type=Path, default=Path("reproduction/20261214"))
    ap.add_argument("--out", type=Path, help="Must not exist. Defaults to stdout.")
    args = ap.parse_args()
    result = compare(args.original / "results", args.replay / "results")
    raw = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(raw)
        print(result["status"], result["coverage"], file=sys.stderr)
    else:
        print(raw, end="")
    return {"equal_stable_fields": 0, "different": 1, "incomplete": 2}[result["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
