"""Score the frozen Phase 4 outputs. Run from the project root with GPU 3 visible."""

import csv
import json
import os
import sys
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flow_control import metrics, stats  # noqa: E402

HISTORY = Path("results_ref/phase4/rows.csv")
OUT = Path("results/refined")
PREFIX = "phase4_baseline_"
ARMS = stats.ARMS
CALLS = {"split": (6, 2), "move": (6, 2), "move_conv": (6, 2), "full": (6, 6), "full30": (30, 30)}


def plan(cases):
    """First replica starts at 110721, second at 111721. Every fourth photo has full30."""
    if len(cases) != 200 or len({c["id"] for c in cases}) != 200:
        raise ValueError("Expected 200 distinct photos")
    for i, case in enumerate(cases):
        if case["split"] != "test" or case["ref30"] is not (i % 4 == 0):
            raise ValueError(f"Invalid case at index {i}")
        for seed in (110721 + i, 111721 + i):
            yield case, seed, (*ARMS, "full30") if case["ref30"] else ARMS


def key(row):
    return row["id"], int(row["seed"]), row["arm"]


def crosscheck(rows, path):
    """Require the complete keyed panel and unchanged RGB, allowing FP32 GPU drift."""
    with path.open(newline="") as file:
        history = list(csv.DictReader(file))
    old = {key(r): r for r in history}
    if len(rows) != len(history) or len(old) != len(history) or {key(r) for r in rows} != old.keys():
        raise ValueError("Historical and generated keys differ or contain duplicates")
    if any(r["image_hash"] != old[key(r)]["image_hash"] for r in rows):
        raise ValueError("Generated RGB hashes differ from Phase 4")
    limits = dict(net_512=1e-12, siglip=1e-5)
    result = dict(n=len(rows), tolerance=limits, max_abs={}, mean_abs={})
    for name, limit in limits.items():
        error = np.abs([float(r[name]) - float(old[key(r)][name]) for r in rows])
        if not np.isfinite(error).all() or error.max() > limit:
            raise ValueError(f"{name} mismatch at {key(rows[error.argmax()])}: {error.max()}")
        result["max_abs"][name] = float(error.max())
        result["mean_abs"][name] = float(error.mean())
    return result


def source_photo(case):
    raw = Path(case["image"]).read_bytes()
    if sha256(raw).hexdigest() != case["sha256"]:
        raise ValueError(f"Source hash mismatch for {case['id']}")
    with Image.open(BytesIO(raw)) as im:
        return ImageOps.fit(im.convert("RGB"), (1024, 1024), Image.Resampling.LANCZOS)


def generated(folder, arm):
    path = folder / f"{arm}.png"
    with Image.open(path) as im:
        if im.size != (1024, 1024) or im.format != "PNG":
            raise ValueError(f"Invalid output {path}")
        return im.convert("RGB")


def write_table(name, rows):
    path = OUT / f"{PREFIX}{name}.csv"
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(jobs, scorer):
    import torch

    rows = []
    features = defaultdict(list)
    for i, (case, seed, arms) in enumerate(jobs):
        if i % 2 == 0:
            source = source_photo(case)
        folder = Path("ref_runs/phase4") / case["id"] / str(seed)
        images = [generated(folder, arm) for arm in arms]
        ref_idx = arms.index("full30") if case["ref30"] else None
        scores, pool = scorer.score(case["prompt"], source, images, ref_idx)
        if i % 2 == 0:
            features["source"].append(pool[0])
        for j, (arm, image, score) in enumerate(zip(arms, images, scores, strict=True)):
            dit, control = CALLS[arm]
            rows.append(
                dict(
                    id=case["id"],
                    seed=seed,
                    replica=i % 2,
                    arm=arm,
                    split="test",
                    ref30=case["ref30"],
                    n_dit=dit,
                    n_control=control,
                    image_hash=sha256(image.tobytes()).hexdigest(),
                    **score,
                )
            )
            features[arm].append(pool[j + 1])
            if case["ref30"] and arm != "full30":
                features["ref_" + arm].append(pool[j + 1])
        if i == 0 or (i + 1) % 20 == 0:
            print(f"Scored {i + 1}/{len(jobs)} seed groups, {len(rows)} images", flush=True)
    return rows, {k: torch.stack(v) for k, v in features.items()}


def distributions(features):
    output = {}
    for mode in ("all_vs_source", "seed0_vs_source", "ref_vs_full30"):
        output[mode] = {}
        for arm in ARMS:
            if mode == "ref_vs_full30":
                x, y = features["ref_" + arm], features["full30"]
            else:
                x, y = features[arm], features["source"]
                if mode == "seed0_vs_source":
                    x = x[::2]
            output[mode][arm] = dict(
                n_generated=len(x), n_reference=len(y), **metrics.distribution(x, y)
            )
    return output


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "3":
        raise SystemExit("Set CUDA_VISIBLE_DEVICES=3 for Phase 4 evaluation")
    os.environ["HF_HOME"] = str(Path("cache/hf").resolve())
    os.environ["HF_HUB_CACHE"] = str(Path("cache/hf/hub").resolve())
    os.environ["TORCH_HOME"] = str(Path("cache/torch").resolve())
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one visible GPU")
    print("GPU 3:", torch.cuda.get_device_name(0), flush=True)
    # TF32 patch convolutions noticeably perturb SigLIP versus the FP32 CPU baseline.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    jobs = list(plan(json.loads(Path("data/phase4/cases.json").read_bytes())))
    rows, features = evaluate(jobs, metrics.Scorer())
    check = crosscheck(rows, HISTORY)
    print("Historical cross-check", check, flush=True)
    dist = distributions(features)
    dist.update(
        crosscheck=check,
        extractor="torch-fidelity inception-v3-compat pool3 2048",
        kid="Unscaled unbiased all-pairs MMD^2, kernel (1 + dot/2048)^3",
    )
    OUT.mkdir(exist_ok=True, parents=True)
    write_table("rows", rows)
    for ref in (False, True):
        prefix = "ref_" if ref else ""
        selected = [r for r in rows if (r["ref30"] if ref else r["arm"] != "full30")]
        keys = [(c["id"], s) for c, s, _ in jobs if not ref or c["ref30"]]
        names = metrics.MAIN + (metrics.REFERENCE if ref else ())
        panel = stats.bootstrap(
            selected, names, jobs=keys, lower_is_better=["lpips_ref"] if ref else []
        )
        write_table(prefix + "summary", panel.means)
        write_table(prefix + "paired", panel.paired)
        print(json.dumps(panel.means, indent=2, allow_nan=False))
    payload = json.dumps(dist, indent=2, allow_nan=False)
    (OUT / f"{PREFIX}dist.json").write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
