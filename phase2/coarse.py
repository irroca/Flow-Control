"""Exploratory Canny alignment after area downsampling both RGB images.

Run python -m phase2.coarse [--dev]. The 1 px tolerance corresponds to 2 and 4
original pixels at 512 and 256 respectively. Compare arms within each scale.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from phase2.analyze import stats, strata
from phase2.design import load, fingerprint, seed_for
from phase2.detail import generated, write_table
from scripts.edges import edges, compare

OUT = Path("results/phase2/coarse")
SIZES = (512, 256)
PAIRS = (("front", "back_eq"), ("front", "back"), ("full", "off"),
         ("hold", "full"), ("hold", "front"), ("hold", "spread"))
METRICS = ("f1", "net_f1")


def reduced(rgb, size):
    return edges(cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA))


def measure(case, seed, cfg, ident):
    payload = Path(case["image"]).read_bytes()
    if sha256(payload).hexdigest() != case["sha256"]:
        raise ValueError(f"Reference hash mismatch for {case['id']}")
    with Image.open(BytesIO(payload)) as image:
        rgb = np.asarray(ImageOps.fit(image.convert("RGB"), (1024, 1024), Image.Resampling.LANCZOS))
    original = edges(rgb)
    folder = Path("runs/phase2") / case["id"] / str(seed)
    with Image.open(folder / "control.png") as control:
        np.testing.assert_array_equal(original, np.asarray(control.convert("L")))
    density = np.count_nonzero(original) / original.size
    refs = {s: reduced(rgb, s) for s in SIZES}
    block = {s: {} for s in SIZES}
    for arm, pred in generated(case, seed, cfg, ident):
        for size, ref in refs.items():
            m = compare(ref, reduced(pred, size), radius=1)
            block[size][arm] = dict(split=case["split"], id=case["id"], seed=seed, arm=arm,
                size=size, density=density, valid=int(m["target_density"]>0 and m["pred_density"]>0),
                net_f1=m["excess_f1"], **m)
    return block


def summarize(split, blocks, cfg):
    # Fixed density strata from the original 1024 px control, shared across sizes.
    groups = strata({k: b[SIZES[0]] for k, b in blocks.items()})
    summary, contrasts, rows = [], [], []
    for group, names in groups.items():
        n = len(names)
        idx = np.random.default_rng(cfg["bootstrap_seed"]).integers(n, size=(cfg["bootstrap_reps"], n))
        for size in SIZES:
            meta = dict(split=split, size=size, group=group, n=n)
            data = {}
            for arm in cfg["arms"]:
                batch = [blocks[k][size][arm] for k in names]
                if group != "all":
                    rows.extend(dict(r, density_group=group) for r in batch)
                valid = sum(r["valid"] for r in batch)
                data[arm] = np.array([[r[m] for m in METRICS] for r in batch])
                summary.append(dict(**meta, arm=arm, valid=valid, empty=n-valid,
                    empty_target=sum(r["target_density"] == 0 for r in batch),
                    empty_pred=sum(r["pred_density"] == 0 for r in batch),
                    **{m:np.mean([r[m] for r in batch]) for m in (*METRICS, "target_density", "pred_density")}))
            for a, b in PAIRS:
                d = data[a] - data[b]
                lo, hi = stats(d, idx)
                for j, m in enumerate(METRICS):
                    x = d[:, j]
                    contrasts.append(dict(**meta, contrast=f"{a}-{b}", metric=m, delta=x.mean(),
                        low=lo[j], high=hi[j], wins=int((x>0).sum()), ties=int((x==0).sum()),
                        losses=int((x<0).sum())))
    return rows, summary, contrasts


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dev", action="store_true")
    args = ap.parse_args()
    cv2.setNumThreads(1)
    cfg, cases = load()
    if cfg["resolution"] != 1024 or cfg["bootstrap_reps"] != 10000:
        raise ValueError("Expected 1024 px inputs and 10000 resamples")
    ident = fingerprint(cfg)
    out = OUT / "dev" if args.dev else OUT
    tables = {"per_image": [], "summary": [], "contrasts": []}
    for split in (["dev"] if args.dev else ["dev", "test"]):
        blocks = {}
        for i, case in enumerate(cases):
            if case["split"] == split:
                blocks[case["id"]] = measure(case, seed_for(cfg, i), cfg, ident)
                if len(blocks) % 32 == 0:
                    print(split, len(blocks), flush=True)
        for dest, items in zip(tables.values(), summarize(split, blocks, cfg), strict=True):
            dest.extend(items)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_table(out / (name + ".csv"), rows)
    meta = dict(experiment=ident, script=sha256(Path(__file__).read_bytes()).hexdigest(),
                dev_only=args.dev, sizes=SIZES, radius=1, canny=[100, 200], resize="INTER_AREA on RGB",
                density_groups="1024 px control tertiles by split", empty_policy="either blank scores zero",
                bootstrap_reps=cfg["bootstrap_reps"], bootstrap_seed=cfg["bootstrap_seed"])
    (out / "provenance.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(out, {k: len(v) for k, v in tables.items()})


if __name__ == "__main__":
    main()
