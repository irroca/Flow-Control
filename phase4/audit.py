"""Read-only audit of the frozen phase 4 experiment. No model loading or inference.

python -m phase4.audit --partial
python -m phase4.audit
python -m phase4.audit --pixels --workers 8
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re

from phase2.design import fingerprint, load
from phase4.design import CALLS, LOCK, OUT, RUNS, arms, jobs
from scripts.grids import default_grid

# Anchor the original lock itself, so rewriting a file AND its entry is detectable.
PIN = "9b0b48e481ab555e9c61945fdf2d3ea8ce36fbe009f0d25f7d6304a0fa3a3f34"
GRID = Path("configs/phase3_grid.lock.json")
HASHES = ("noise_hash", "condition_hash", "text_hash", "pooled_hash")
METRICS = ("net_f1", "net_512", "siglip", "f1", "pred_density", "hf_share", "fine", "middle", "coarse")
FIELDS = {"id", "seed", "arm", "image_hash", "n_dit", "n_control", "split", *HASHES, *METRICS}
SCORER = ("phase4/score.py", "phase4/design.py", "phase3/score.py", "phase2/coarse.py",
          "phase2/detail.py", "scripts/edges.py", "configs/siglip.lock.json")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(payload):
    return sha256(payload).hexdigest()


def file_hash(path):
    return digest(Path(path).read_bytes())


def json_hash(value):
    return digest(json.dumps(value, sort_keys=True, allow_nan=False).encode())


def valid_hash(s):
    return isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s) is not None


def verify_lock():
    require(file_hash(LOCK) == PIN, f"Wrong phase 4 lock: {LOCK}")
    for lock in (LOCK, GRID):
        for name, expected in json.loads(lock.read_bytes()).items():
            require(file_hash(name) == expected, f"Frozen file changed: {name}")
    # Reconstruct the inherited generation fingerprint without importing the GPU pipeline.
    old = json.loads(Path("configs/phase3_test.lock.json").read_bytes())["inference"]
    version = [fingerprint(load()[0]), *map(file_hash, ("data/phase3/cases.json", "phase3/core.py",
                                                        "phase3/collect.py", "phase3/data.py"))]
    require(version == old["version"], "Inherited generation fingerprint changed")
    require(file_hash("results/phase3/train/conv.json") == old["code"]["conv.json"], "Wrong head metadata")
    return digest("".join(map(file_hash, SCORER)).encode())


def schedules():
    six = default_grid(6)
    split = [*six[:-2], six[-3] / 2, 0.]
    move = [six[0], (six[0] + six[1]) / 2, *six[1:-2], 0.]
    return dict(split=split, move=move, move_conv=move, full=six, full30=default_grid(30))


SIGMAS = schedules()


def metadata(trace, arm):
    # Mirror the exact insertion order and JSON serialization in dump_arm + write_json.
    n, k, h = CALLS[arm]
    return dict(id=trace["id"], seed=trace["seed"], arm=arm, image_hash=trace["arms"][arm]["rgb"],
                n_dit=n, n_control=k, **{key: trace[key] for key in HASHES}, lock=PIN, n_head=h)


def check_trace(case, seed, trace):
    name = f'{case["id"]}_{seed}'
    methods = arms(case)
    require((trace["id"], trace["seed"], trace["lock"]) == (case["id"], seed, PIN), f"Trace identity {name}")
    require(set(trace["arms"]) == set(methods), f"Wrong methods {name}")
    require(all(valid_hash(trace[h]) for h in HASHES), f"Invalid input hash {name}")
    # move and move_conv fork only after the same six velocity calls.
    physical = {"split": CALLS["split"], "pair": CALLS["move_conv"], "full": CALLS["full"]}
    if case["ref30"]:
        physical["full30"] = CALLS["full30"]
    require(trace["physical_calls"] == physical, f"Physical calls {name}")
    for a in methods:
        info = trace["arms"][a]
        require(info["calls"] == CALLS[a] and valid_hash(info["rgb"]), f"Calls or RGB {name}/{a}")
        actual, expected = info["sigmas"], SIGMAS[a]
        require(len(actual) == len(expected) and actual[0] == 1 and actual[-1] == 0 and
                all(abs(x - y) <= 2e-7 for x, y in zip(actual, expected)), f"Sigma schedule {name}/{a}")
        raw = (json.dumps(metadata(trace, a), indent=1, allow_nan=False) + "\n").encode()
        require(digest(raw) == info["metadata"], f"Metadata hash {name}/{a}")
    require(trace["arms"]["move"]["sigmas"] == trace["arms"]["move_conv"]["sigmas"],
            f"Shared trajectory mismatch {name}")


def check_scores(case, trace, trace_hash, score, scoring_key, sheet):
    source, rows = score["source"], score["rows"]
    names = arms(case)
    require(source["trace"] == trace_hash and source["case"] == json_hash(case)
            and source["scoring"] == scoring_key, f"Stale score source {sheet.stem}")
    require(set(source["png"]) == set(names) and all(map(valid_hash, source["png"].values())),
            f"PNG file hashes {sheet.stem}")
    require(file_hash(sheet) == score["sheet"], f"Sheet mismatch {sheet}")
    require(json_hash(rows) == score["rows_sha256"] and [r["arm"] for r in rows] == names,
            f"Score block or method order {sheet.stem}")
    for row in rows:
        a = row["arm"]
        expected = metadata(trace, a)
        del expected["lock"], expected["n_head"]
        expected["split"] = "test"
        require(set(row) == FIELDS and all(row[k] == v for k, v in expected.items())
                and all(type(row[k]) in (int, float) and math.isfinite(row[k]) for k in METRICS),
                f"Score vs trace {sheet.stem}/{a}")
    return rows


def check_pixels(folder, trace, score):
    from PIL import Image

    for arm, info in trace["arms"].items():
        path = folder / (arm + ".png")
        raw = path.with_suffix(".json").read_bytes()
        require(digest(raw) == info["metadata"] and json.loads(raw) == metadata(trace, arm),
                f"Wrong raw metadata {path}")
        encoded = path.read_bytes()
        if score is not None:
            require(digest(encoded) == score["source"]["png"][arm], f"PNG file changed {path}")
        with Image.open(BytesIO(encoded)) as image:
            require((image.format, image.mode, image.size) == ("PNG", "RGB", (1024, 1024)),
                    f"Expected native RGB PNG {path}")
            require(digest(image.tobytes()) == info["rgb"], f"Decoded RGB changed {path}")


def check_inputs(traces):
    # Different replicas redraw both the latent noise and the control posterior.
    for h in HASHES[:2]:
        require(len({t[h] for t in traces}) == len(traces), f"Reused {h}")
    for h in HASHES[2:]:
        values = {}
        for t in traces:
            require(values.setdefault(t["id"], t[h]) == t[h], f"Changed {h} across seeds for {t['id']}")
        require(len(set(values.values())) == len(values), f"Reused {h} across photos")


def check_csv(path, rows):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames and len(reader.fieldnames) == len(FIELDS) and set(reader.fieldnames) == FIELDS,
                f"Wrong CSV columns in {path}")
        # The scorer writes blocks in manifest order, seed 0 before seed 1, and methods in plan order.
        for i, (actual, row) in enumerate(zip(reader, rows, strict=True), 2):
            require(actual == {k: str(v) for k, v in row.items()}, f"CSV mismatch {path}:{i}")
    return len(rows)


def audit(*, partial=False, pixels=False, workers=4, out=OUT, runs=RUNS):
    require(workers > 0, "workers must be positive")
    key = verify_lock()
    plan = {f'{c["id"]}_{s}': (c, s) for c, s in jobs()}
    require(len(plan) == 400 and sum(len(arms(c)) for c, _ in plan.values()) == 1700, "Invalid frozen panel")
    # Snapshot from downstream to upstream. New groups may finish while --partial is inspecting old ones.
    csv_path = out / "rows.csv"
    has_csv = csv_path.is_file()
    scored = {p.stem for p in (out / "scores").glob("*.json")}
    sheets = {p.stem for p in (out / "sheets").glob("*.jpg")}
    traced = {p.stem for p in (out / "trace").glob("*.json")}
    require(scored <= sheets <= traced <= plan.keys(), "Unexpected or orphaned score, sheet or trace")
    complete = has_csv and len(scored) == len(plan)
    require(partial or complete, f"Incomplete study: {len(traced)} traces, {len(scored)} scores, CSV={has_csv}")

    def inspect(stem):
        case, seed = plan[stem]
        payload = (out / "trace" / (stem + ".json")).read_bytes()
        trace = json.loads(payload)
        check_trace(case, seed, trace)
        trace_hash = digest(payload)
        rows, score, score_hash = [], None, None
        if stem in scored:
            raw = (out / "scores" / (stem + ".json")).read_bytes()
            score, score_hash = json.loads(raw), digest(raw)
            rows = check_scores(case, trace, trace_hash, score, key, out / "sheets" / (stem + ".jpg"))
        if pixels:
            check_pixels(runs / case["id"] / str(seed), trace, score)
        return trace, rows, (stem, trace_hash, score_hash)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        groups = list(pool.map(inspect, (stem for stem in plan if stem in traced)))
    traces = [t for t, _, _ in groups]
    check_inputs(traces)
    rows = [r for _, block, _ in groups for r in block]
    generated = sum(len(t["arms"]) for t in traces)
    n_csv = check_csv(csv_path, rows) if has_csv else 0
    physical = [sum(call[j] for t in traces for call in t["physical_calls"].values()) for j in range(3)]
    # A deterministic receipt links trace and score bytes (including sheet hashes)
    # across machines, independent of worker count or whether raw PNGs are present.
    receipt = json_hash([entry for _, _, entry in groups])
    return dict(status="complete" if complete else "partial", lock=PIN, scoring=key,
                trace_score_sha256=receipt, csv_sha256=file_hash(csv_path) if has_csv else None,
                trace_groups=len(traces), score_groups=len(scored), pending_traces=400-len(traced),
                pending_scores=400-len(scored), generated=generated, score_rows=len(rows), csv_rows=n_csv,
                full30_groups=sum("full30" in t["arms"] for t in traces),
                physical_calls=dict(zip(("dit", "control", "head"), physical)),
                verified_raw_png=generated if pixels else 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="Allow ungenerated or unscored groups and absent CSV")
    parser.add_argument("--pixels", action="store_true", help="Read each raw PNG and its associated metadata")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    print(json.dumps(audit(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
