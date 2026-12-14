"""Check regenerated native PNGs and their JSON records against the sealed early experiments.

python -B archive_tools/verify_early.py --original . --replay /path/to/replay --out new.json --stage all

Only Pillow is required. No replay scoring tables, model weights or GPU are used.
The extra stage checks just the new outputs of the color, tail and factorial studies.
References to older arms are verified against their original rows, then counted once in all.
Exit status 1 means missing files, changed pixels, invalid metadata or untrusted source files.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path

from PIL import Image


PINS = {
    "results/integrity.sha256": "7a8ba659e700e16920893fa1592f4cf6b189439997da547736f0d33263e091ff",
    "results/phase2/files.sha256": "56688544c0bcce43210a697b2344019eb6e2433433c93237e464f7cbc37149df",
}
STAGES = ("pilot", "budget", "phase2", "extra")
INPUTS = ("noise_hash", "condition_hash", "text_hash", "pooled_hash")
FIELDS = ("id", "seed", "arm", "split", "experiment", "image_hash", "n_dit", "n_control",
          "cfg_batch", "sigmas", "weights", "target_density", "pred_density", "precision",
          "recall", "f1", "shift_f1", "excess_f1", *INPUTS, "applied", "area", "reuse", "resolution")


def require(condition, item):
    if not condition:
        raise ValueError(f"Inconsistent original record: {item}")


def sources(original, stages):
    """Read only tensors' provenance, traces and relevant tables from the original."""
    expected = {}
    used = {}

    def read(path):
        raw = (original / path).read_bytes()
        actual = sha256(raw).hexdigest()
        require(actual == expected[path], path)
        used[path] = actual
        return raw.decode("utf-8")

    for name, pin in PINS.items():
        if not set(stages).intersection(("pilot", "budget") if name == "results/integrity.sha256"
                                        else ("phase2", "extra")):
            continue
        expected[name] = pin
        for line in read(name).splitlines():
            h, path = line.split("  ", 1)
            expected[path] = h
    return read, used


def plan(original, stages):
    read, used = sources(original, stages)
    tasks = {}
    lookups = {}
    reuse = Counter()

    def add(run, data, filename=None):
        stem = Path("runs", run, data["id"], str(data["seed"]), filename or data["arm"])
        require(stem not in tasks, stem)
        tasks[stem] = data

    def lookup(run, row, arm, digest, study):
        ref = lookups[run, row["id"], int(row["seed"]), arm]
        require(ref["image_hash"] == digest, (study, row["id"], arm))
        reuse[study] += 1
        return ref

    for run in STAGES[:-1]:
        if run not in stages and not (run == "phase2" and "extra" in stages):
            continue
        traces = json.loads(read(f"results/{run}/traces.json"))
        scores = csv.DictReader(StringIO(read(f"results/{run}/rows.csv")))
        for trace, score in zip(traces, scores, strict=True):
            for field in ("id", "seed", "arm", "image_hash", "experiment", "noise_hash", "condition_hash"):
                require(str(trace[field]) == score[field], (run, field))
            lookups[run, trace["id"], trace["seed"], trace["arm"]] = trace
            if run in stages:
                add(run, {k: trace[k] for k in FIELDS if k in trace})

    if "extra" not in stages:
        return tasks, reuse, used

    def table(filename):
        return csv.DictReader(StringIO(read("results/phase2/" + filename)))

    color = json.loads(read("results/phase2/colors/verification.json"))
    factorial = json.loads(read("results/phase2/factorial/verification.json"))
    for row in table("colors/raw.csv"):
        arm = row["arm"]
        ref = lookup("phase2", row, arm, row["image_hash_orig"], "colors")
        require(ref["text_hash"] == row["text_hash_orig"] and ref["experiment"] == color["original"]
                and all(ref[k] == row[k] for k in INPUTS[:2]), row["id"])
        data = {k: ref[k] for k in ("id", "seed", "arm", "split", "noise_hash", "condition_hash",
                                     "target_density", "sigmas", "applied", "weights", "n_dit", "n_control")}
        data.update(experiment=color["edited"], alt_prompt=row["alt_prompt"], text_hash=row["text_hash_alt"],
                    image_hash=row["image_hash_alt"], f1=float(row["f1_alt"]), excess_f1=float(row["net_alt"]))
        add("phase2-color", data)

    for row in table("tail/rows.csv"):
        label = row["arm"]
        if not label.endswith("_split") and label != "full30":
            lookup("phase2", row, label, row["image_hash"], "tail")
            continue
        arm = label.removesuffix("_split")
        name, seed = row["id"], int(row["seed"])
        ref = lookups["phase2", name, seed, "full" if arm == "full30" else arm]
        data = {k: ref[k] for k in ("id", "seed", "split", *INPUTS, "target_density")}
        data.update(arm=arm, image_hash=row["image_hash"], experiment=factorial["tail"],
                    n_dit=int(row["n_dit"]), n_control=int(row["n_control"]), area=float(row["area"]),
                    f1=float(row["f1"]), excess_f1=float(row["net_f1"]), pred_density=float(row["pred_density"]))
        if arm != "full30":
            ss = ref["sigmas"]
            data["sigmas"] = [*ss[:-2], ss[-3] / 2, 0.0]
        lookups["phase2-tail", name, seed, arm] = data
        add("phase2-tail", data)

    for row in table("factorial/rows.csv"):
        grid, arm = row["grid"], row["arm"]
        base = "phase2" if grid == "default" else "phase2-tail"
        if arm in ("full", "hold"):
            lookup(base, row, arm, row["image_hash"], "factorial")
            continue
        require(arm in ("early", "late") and grid in ("default", "split"), (grid, arm))
        ref = lookups[base, row["id"], int(row["seed"]), "hold" if arm == "early" else "full"]
        data = {k: ref[k] for k in ("id", "seed", "split", *INPUTS, "sigmas", "target_density", "n_dit")}
        data.update(arm=arm, grid=grid, experiment=factorial["experiment"], n_control=int(row["n_control"]),
                    f1=float(row["f1"]), excess_f1=float(row["net_f1"]), pred_density=float(row["pred_density"]),
                    image_hash=row["image_hash"])
        add("phase2-factorial", data, f"{grid}_{arm}")
    return tasks, reuse, used


def check_one(replay, item):
    rel, expected = item
    stem = replay / rel
    errors = {}
    rgb = None
    record = None
    try:
        with Image.open(stem.with_suffix(".png")) as image:
            if (image.format, image.mode, image.size) != ("PNG", "RGB", (1024, 1024)):
                raise ValueError(f"Unexpected image {image.format}, {image.mode}, {image.size}")
            rgb = sha256(image.tobytes()).hexdigest()
        if rgb != expected["image_hash"]:
            errors["pixels"] = {"original": expected["image_hash"], "replay": rgb}
    except (OSError, ValueError, SyntaxError) as error:
        errors["png"] = f"{type(error).__name__}: {error}"
    try:
        record = json.loads(stem.with_suffix(".json").read_bytes())
        if not isinstance(record, dict):
            raise ValueError("Expected a JSON object")
        changed = [k for k, value in expected.items() if record.get(k) != value]
        if changed:
            errors["metadata_fields"] = changed
        if rgb is not None and record.get("image_hash") != rgb:
            errors["json_pixel_disagreement"] = True
    except (OSError, ValueError) as error:
        errors["json"] = f"{type(error).__name__}: {error}"
    return rel, rgb, errors


def verify(original, replay, stage):
    stages = STAGES if stage == "all" else (stage,)
    tasks, reuse, used = plan(original, stages)
    counts = {}
    errors = []
    seen = set()
    expected_digest, replay_digest = sha256(), sha256()
    # Compare per-path assignments as well as the overall set of distinct output pixels.
    workers = min(8, os.cpu_count() or 1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for rel, rgb, issues in pool.map(lambda x: check_one(replay, x), sorted(tasks.items())):
            run = rel.parts[1]
            c = counts.setdefault(run, Counter())
            c["expected"] += 1
            c["matched_rgb"] += int(rgb == tasks[rel]["image_hash"])
            c["matched_json"] += int(not ({"json", "metadata_fields"} & issues.keys()))
            c["passed"] += int(not issues)
            expected_digest.update(f"{rel} {tasks[rel]['image_hash']}\n".encode())
            if rgb is not None:
                replay_digest.update(f"{rel} {rgb}\n".encode())
                seen.add(rgb)
            if issues:
                errors.append({"path": rel.as_posix(), **issues})
    return dict(status="failed" if errors else "passed", stage=stage, expected=len(tasks),
                matched_rgb=sum(c["matched_rgb"] for c in counts.values()),
                matched_json=sum(c["matched_json"] for c in counts.values()),
                passed=len(tasks)-len(errors), failed=len(errors), by_run=counts,
                distinct_original_rgb=len({r["image_hash"] for r in tasks.values()}),
                distinct_replay_rgb=len(seen), original_path_rgb_sha256=expected_digest.hexdigest(),
                replay_path_rgb_sha256=replay_digest.hexdigest(), verified_original_references=reuse,
                sources_sha256=used, errors=errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage", choices=(*STAGES, "all"), default="all")
    args = parser.parse_args()
    if args.out.exists() or args.out.is_symlink():
        parser.error(f"Choose a new output file: {args.out}")
    try:
        result = verify(args.original, args.replay, args.stage)
    except (OSError, ValueError, KeyError, csv.Error) as error:
        result = dict(status="failed", stage=args.stage, source_error=f"{type(error).__name__}: {error}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("errors", "sources_sha256")}, indent=2))
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
