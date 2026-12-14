"""Compare native files in a replay against the sealed Phase 3/4 evidence.

    python -B archive_tools/verify_late.py --original . --replay /path/to/replay \
        --stage all --out late-check.json

The replay needs runs/ and cache/ only. No replay scores or GPU are used.
The cache stage requires 48 training and 8 validation examples and checks dev
if available. The all stage additionally requires all 16 development examples.
The output must be a new file. Exit 1 means mismatches, 2 means an audit error.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import lru_cache
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import re

from PIL import Image


PINS = {
    "phase3": "0e045f3dee3180a498298717c519c87300652bf8c095dfdce377a057fcbcb99d",
    "phase4": "558f52e8ddd4794d0bf0ae95cead43bcfd64d6b6ab2b8725f2b0796c0ddb0ba4",
}
INPUTS = ("noise_hash", "condition_hash", "text_hash", "pooled_hash")
STUDIES = ("oracle", "positions", "relocate", "val", "test", "grid", "grid_refs")
TENSORS = {"z", "v", "pos", "prev", "control", "fresh1", "fresh2", "fresh4", "held2", "held4"}


def digest(raw):
    return sha256(raw).hexdigest()


class Source:
    """Pin both the original manifests and the individual files used in the audit."""

    def __init__(self, root, phase):
        self.root = root
        raw = (root / f"results/{phase}/files.sha256").read_bytes()
        if digest(raw) != PINS[phase]:
            raise ValueError(f"Original {phase} manifest has changed")
        self.hashes = {}
        for line in raw.decode().splitlines():
            h, path = line.split("  ", 1)
            self.hashes[path] = h

    def read(self, path):
        raw = (self.root / path).read_bytes()
        if digest(raw) != self.hashes[path]:
            raise ValueError(f"Original source has changed: {path}")
        return raw

    @lru_cache(maxsize=32)
    def doc(self, path):
        return json.loads(self.read(path))

    def rows(self, folder):
        return list(csv.DictReader(StringIO(self.read(f"results/{folder}/rows.csv").decode())))


def expected_output(src, study, row):
    """Match the CSV fields everywhere, using recorded file hashes when available."""
    arm, name, seed = row["arm"], row["id"], int(row["seed"])
    stem = f"{name}_{seed}.json"
    fields = dict(id=name, seed=seed, arm=arm, image_hash=row["image_hash"],
                  n_dit=int(row["n_dit"]), n_control=int(row["n_control"]),
                  **{k: row[k] for k in INPUTS})
    meta_hash = png_hash = None
    if study == "phase4":
        item = src.doc(f"results/phase4/trace/{stem}")["arms"][arm]
        meta_hash = item["metadata"]
        png_hash = src.doc(f"results/phase4/scores/{stem}")["source"]["png"][arm]
    elif study in ("val", "test"):
        sub = "refs" if arm in ("full", "full30") else "trace"
        meta_hash = src.doc(f"results/phase3/{study}/{sub}/{stem}")["outputs"][arm]["record_hash"]
    elif study == "grid_refs" or (study == "grid" and arm in ("move", "move_conv")):
        # The two reused grid outputs were copied byte for byte by gridrefs.py.
        meta_hash = src.doc(f"results/phase3/grid_refs/trace/{stem}")["arms"][arm]["metadata"]
    elif study == "grid":
        fields["lock"] = src.doc(f"results/phase3/grid/trace/{stem}")["lock"]
    elif arm == "full30":
        # Copied from the earlier development tail experiment. Only fields are sealed.
        fields.update(area=0.8, split="dev", f1=float(row["f1"]),
                      pred_density=float(row["pred_density"]))
    elif study == "positions":
        fields["version"] = src.doc(f"results/phase3/positions/trace/{name}.json")["tag"]
    elif study == "relocate" and arm != "split":
        trace = src.doc(f"results/phase3/relocate/trace/{name}.json")
        schedule = trace["schedules"][arm]
        fields.update(tag=trace["tag"], sigmas=schedule["sigmas"], refresh=schedule["refresh"])
    else:
        # The relocate split row reuses the full oracle JSON.
        fields["version"] = src.doc("results/phase3/train/conv.json")["version"]
    folder = "phase4" if study == "phase4" else f"phase3/{study}"
    prefix = Path("runs", folder, name, str(seed), arm)
    return prefix, fields, meta_hash, png_hash


def different_fields(expected, actual):
    return {k: {"expected": value, "actual": actual.get(k)} for k, value in expected.items()
            if type(actual.get(k)) is not type(value) or actual[k] != value}


def read_json(raw):
    def invalid(token):
        raise ValueError(f"Non-finite JSON number: {token}")

    obj = json.loads(raw, parse_constant=invalid)
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object")
    json.dumps(obj, allow_nan=False)  # Also reject numbers that overflowed during parsing.
    return obj


def compare_pair(root, task):
    prefix, fields, meta_hash, png_hash = task
    differences, hashes = {}, {}
    counts = Counter(rows=1, rgb_matched=0, json_fields_matched=0,
                     json_hash_available=int(meta_hash is not None), json_hash_matched=0,
                     png_hash_available=int(png_hash is not None), png_hash_matched=0)
    metadata = prefix.with_suffix(".json")
    try:
        raw = (root / metadata).read_bytes()
        hashes[str(metadata)] = digest(raw)
        if meta_hash is not None:
            if hashes[str(metadata)] == meta_hash:
                counts["json_hash_matched"] += 1
            else:
                differences["json_sha256"] = dict(expected=meta_hash, actual=hashes[str(metadata)])
        diff = different_fields(fields, read_json(raw))
        if diff:
            differences["json_fields"] = diff
        else:
            counts["json_fields_matched"] += 1
    except (ValueError, OSError) as exc:
        differences["json_error"] = str(exc)
    image = prefix.with_suffix(".png")
    try:
        raw = (root / image).read_bytes()
        hashes[str(image)] = digest(raw)
        if png_hash is not None:
            if hashes[str(image)] == png_hash:
                counts["png_hash_matched"] += 1
            else:
                differences["png_sha256"] = dict(expected=png_hash, actual=hashes[str(image)])
        with Image.open(BytesIO(raw)) as im:
            if (im.format, im.mode, im.size) != ("PNG", "RGB", (1024, 1024)):
                raise ValueError(f"Expected RGB PNG at 1024x1024, got {im.format} {im.mode} {im.size}")
            rgb = digest(im.tobytes())
        if rgb == fields["image_hash"]:
            counts["rgb_matched"] += 1
        else:
            differences["rgb_sha256"] = dict(expected=fields["image_hash"], actual=rgb)
    except (ValueError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        differences["png_error"] = str(exc)
    counts["failed_rows"] = int(bool(differences))
    return prefix, counts, differences, hashes


def compare_study(report, src, root, study, pool):
    folder = "phase4" if study == "phase4" else f"phase3/{study}"
    rows = src.rows(folder)
    tasks = [expected_output(src, study, r) for r in rows]
    totals = Counter()
    for prefix, counts, differences, hashes in pool.map(lambda t: compare_pair(root, t), tasks):
        totals.update(counts)
        report["replay_sha256"].update(hashes)
        if differences:
            report["mismatches"][str(prefix)] = differences
    report["summary"][folder] = dict(totals)


def compare_cache(report, src, root, require_dev):
    import numpy as np
    from safetensors import SafetensorError
    from safetensors.numpy import load

    train = src.doc("results/phase3/train/conv.json")
    sources, version = train["sources"], train["version"]
    for arm in ("linear", "point", "cache"):
        other = src.doc(f"results/phase3/train/{arm}.json")
        if other["sources"] != sources or other["version"] != version:
            raise ValueError(f"{arm} has a different original training source list")
    refs = {}
    for study in ("oracle", "val"):
        for r in src.rows(f"phase3/{study}"):
            refs[r["id"]] = r
    dev = [dict(id=r["id"], seed=int(r["seed"])) for r in refs.values() if r["split"] == "dev"]
    if (len(sources["train"]), len(sources["val"]), len(dev)) != (48, 8, 16):
        raise ValueError("Incomplete train/val/dev source lists")
    # The unmodified six-step grid determines the scalar stored by collect.py.
    first = src.rows("phase3/grid")[0]
    trace = src.doc(f'results/phase3/grid/trace/{first["id"]}_{first["seed"]}.json')
    sigmas = trace["arms"]["conv"]["sigmas"]
    step_size = sigmas[4] - sigmas[5]
    for split, entries in {**sources, "dev": dev}.items():
        folder = Path("cache/phase3", split)
        if split == "dev" and not require_dev and not any((root / folder).glob("*/*")):
            report["summary"][str(folder)] = {"status": "not requested and absent"}
            continue
        counts = Counter(rows=len(entries), source_sha256_available=len(entries) if split != "dev" else 0,
                         source_sha256_matched=0, metadata_matched=0, tensor_sets_valid=0, failed_rows=0)
        for ref in entries:
            name, seed = ref["id"], ref["seed"]
            base = folder / name
            differences = {}
            wanted = dict(id=name, seed=seed, split=split, version=version, h=step_size)
            if name in refs:
                wanted.update({k: refs[name][k] for k in INPUTS})
            path = base / "step.safetensors"
            try:
                raw = (root / path).read_bytes()
                actual_hash = digest(raw)
                report["replay_sha256"][str(path)] = actual_hash
                wanted["sha256"] = actual_hash
                if "sha256" in ref:
                    if ref["sha256"] == actual_hash:
                        counts["source_sha256_matched"] += 1
                    else:
                        differences["source_sha256"] = dict(expected=ref["sha256"], actual=actual_hash)
                arrays = load(raw)
                if set(arrays) != TENSORS:
                    raise ValueError(f"Unexpected tensors: {sorted(arrays)}")
                for key, array in arrays.items():
                    if (array.shape != (1, 16, 128, 128) or array.dtype != np.float32
                            or not np.isfinite(array).all()):
                        raise ValueError(f"Invalid shape, dtype or nonfinite values in {key}")
                counts["tensor_sets_valid"] += 1
            except (ValueError, OSError, SafetensorError) as exc:
                differences["tensor_error"] = str(exc)
            path = base / "metadata.json"
            try:
                raw = (root / path).read_bytes()
                report["replay_sha256"][str(path)] = digest(raw)
                doc = read_json(raw)
                diff = different_fields(wanted, doc)
                for key in INPUTS:
                    if not re.fullmatch("[0-9a-f]{64}", str(doc.get(key, ""))):
                        diff.setdefault(key, "Invalid or missing SHA-256")
                if diff:
                    differences["metadata_fields"] = diff
                elif "sha256" in wanted:
                    counts["metadata_matched"] += 1
            except (ValueError, OSError) as exc:
                differences["metadata_error"] = str(exc)
            if differences:
                counts["failed_rows"] += 1
                report["mismatches"][str(base)] = differences
        report["summary"][str(folder)] = dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage", choices=("cache", "phase3", "phase4", "all"), default="all")
    args = parser.parse_args()
    if args.out.exists() or args.out.is_symlink():
        parser.error("Choose a new output filename")
    report = dict(stage=args.stage, original_manifests={}, summary={}, mismatches={}, replay_sha256={},
                  scope="Only expected output locations are tested. Reused outputs count at each path. "
                        "All PNGs are compared by RGB. Only Phase 4 has original PNG byte hashes. "
                        "JSON without an original digest is compared by available fields. "
                        "Dev tensors have no original checksum. Their schema and local metadata are checked.")
    try:
        if args.stage == "all":
            phases = ("phase3", "phase4")
        else:
            phases = ("phase4",) if args.stage == "phase4" else ("phase3",)
        sources = {phase: Source(args.original, phase) for phase in phases}
        report["original_manifests"] = {p: PINS[p] for p in phases}
        if args.stage in ("cache", "all"):
            compare_cache(report, sources["phase3"], args.replay, args.stage == "all")
        with ThreadPoolExecutor(max_workers=4) as pool:
            if args.stage in ("phase3", "all"):
                for study in STUDIES:
                    compare_study(report, sources["phase3"], args.replay, study, pool)
            if args.stage in ("phase4", "all"):
                compare_study(report, sources["phase4"], args.replay, "phase4", pool)
        status = 1 if report["mismatches"] else 0
    except (OSError, KeyError, ValueError, ImportError) as exc:
        report["audit_error"] = str(exc)
        status = 2
    report.update(status=("verified", "mismatch", "error")[status],
                  mismatch_count=len(report["mismatches"]), files_read=len(report["replay_sha256"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("mismatches", "replay_sha256")}, indent=2))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
