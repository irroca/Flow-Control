"""Screen the frozen validation selection on paired ref30 replicas."""

import argparse
import csv
import gc
import json
import sys
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import step3_common as common
from scripts.eval_lora_val import AB2, ADAPTER, EULER, fingerprint, merged
from scripts.eval_move_heads import DAMPED, HEADS, OPTIONS
from scripts.eval_phase4_standard import CALLS, OUT, generated, key, source_photo
from flow_control import metrics, stats

HEAD_ARMS = ("move_conv_retrain", "move_ab2_conv")
OLD = (*CALLS, DAMPED, *HEAD_ARMS)
COLUMNS = ("Source+Canny", "split", "move", *HEAD_ARMS, "move_lora", "full30")
AB2_COLUMNS = ("Source+Canny", "move", "move_ab2_conv", "move_lora", "move_lora_ab2", "full30")


def sheet(jobs, roots, columns=COLUMNS, filename="step4b_ref30_visual_check.jpg"):
    size = 384
    canvas = Image.new("RGB", (len(columns)*size, 48+6*size), "#171a20")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=24)
    for j, label in enumerate(columns):
        draw.text(((j+.5)*size, 23), label, font=font, anchor="mm", fill="white")
    # Stratify on source edge density only, always use replica zero.
    photos = []
    for case, seed in jobs[::2]:
        rgb = np.array(source_photo(case))
        edges = cv2.Canny(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 100, 200)
        rgb[edges > 0] = [0, 255, 240]
        photos.append((edges.mean(), case["id"], seed, Image.fromarray(rgb)))
    ids = []
    for i, index in enumerate((3, 12, 20, 29, 37, 46)):
        _, name, seed, source = sorted(photos)[index]
        ids.append([name, seed])
        for j, arm in enumerate(columns):
            image = generated(roots[arm] / name / str(seed), arm) if j else source
            canvas.paste(image.resize((size, size), Image.Resampling.LANCZOS), (j*size, 48+i*size))
    canvas.save(OUT / filename, quality=97, subsampling=0)
    return ids


def screen(jobs, roots, options):
    pipe = merged(ADAPTER)
    for i, (case, seed) in enumerate(jobs, 1):
        p = common.paired(pipe, case, seed)
        for arm, kwargs in options.items():
            common.render(pipe, p, roots[arm] / case["id"] / str(seed), arm, kwargs)
        print("Rendered", i, flush=True)


def score(jobs, roots, rows):
    old = {key(r): r for r in rows}
    scorer = common.scorer()
    pools = defaultdict(list)
    for i, (case, seed) in enumerate(jobs):
        name = case["id"]
        images = [generated(root / name / str(seed), a) for a, root in roots.items()]
        values, pool = scorer.score(case["prompt"], source_photo(case), images, list(roots).index("full30"))
        if i % 2 == 0:
            pools["source"].append(pool[0].cpu())
        for j, (a, image, v) in enumerate(zip(roots, images, values, strict=True)):
            pools[a].append(pool[j+1].cpu())
            digest = common.digest(image)
            if a in OLD:
                row = old[name, seed, a]
                if (row["image_hash"] != digest or abs(float(row["net_512"])-v["net_512"]) > 1e-12
                        or abs(float(row["siglip"])-v["siglip"]) > 1e-5):
                    raise ValueError(f"Historical mismatch {name} {seed} {a}")
            else:
                meta = json.loads((roots[a] / name / str(seed) / f"{a}.json").read_bytes())
                if meta["image_hash"] != digest or (meta["n_dit"], meta["n_control"]) != (6, 2):
                    raise ValueError("Invalid LoRA image or budget")
                rows.append(dict(id=name, seed=seed, replica=i%2, arm=a, split="test", ref30=True,
                                 n_dit=6, n_control=2, image_hash=digest, **v))
        print("Scored", i+1, flush=True)
    return rows, {a: torch.stack(v) for a, v in pools.items()}


def extend_panel(jobs, roots, digest):
    """Keep frozen rows and distribution estimates. Only full30 needs fresh reference features."""
    dist = json.loads((OUT / "step4b_ref30_dist.json").read_bytes())
    if dist["digest"] != digest or dist["arms"]["move_lora"] != EULER:
        raise ValueError("Wrong Euler panel")
    with (OUT / "step4b_ref30_rows.csv").open() as file:
        rows = [r for r in csv.DictReader(file) if r["arm"] != "move_lora_ab2"]
    expected = {(c["id"], s, a) for c, s in jobs for a in (*OLD, "move_lora")}
    if len(rows) != len(expected) or set(map(key, rows)) != expected:
        raise ValueError("Incomplete Euler panel")
    for row in rows:
        name, seed, arm = key(row)
        if arm != "full30" and common.digest(generated(roots[arm] / name / str(seed), arm)) != row["image_hash"]:
            raise ValueError(f"Cached image mismatch {name} {seed} {arm}")
    arm = "move_lora_ab2"
    screen(jobs, roots, {arm: AB2})
    gc.collect()
    torch.cuda.empty_cache()
    rows, pools = score(jobs, {a: roots[a] for a in ("full30", arm)}, rows)
    dist["arms"][arm] = AB2
    if sheet(jobs, roots, AB2_COLUMNS, "step5_lora_ab2_visual.jpg") != dist["visual_rows"]:
        raise ValueError("Visual rows changed")
    return rows, pools, dist


def main(extend=False):
    selection = json.loads((OUT / "step4b_selection.json").read_bytes())
    digest = fingerprint(ADAPTER)
    if digest != selection["digest"]:
        raise ValueError("Wrong adapter")
    options = {"move_lora": EULER}
    if extend or selection["include_ab2"]:
        options["move_lora_ab2"] = AB2
    jobs = common.ref_jobs()
    if len(jobs) != 100 or len({c["id"] for c, _ in jobs}) != 50:
        raise ValueError("Expected two replicas of 50 photos")
    roots = dict.fromkeys(CALLS, common.REF)
    roots[DAMPED] = common.RUN / "training_free"
    for arm in HEAD_ARMS:
        head_hash = sha256((HEADS / (arm+".safetensors")).read_bytes()).hexdigest()
        roots[arm] = Path("runs/step4/heads") / head_hash
    roots.update(dict.fromkeys(options, Path("runs/step4/ref30") / digest))
    if extend:
        rows, pools, dist = extend_panel(jobs, roots, digest)
    else:
        screen(jobs, roots, options)
        gc.collect()
        torch.cuda.empty_cache()
        with (OUT / "step4a_heads_rows.csv").open() as file:
            rows = [r for r in csv.DictReader(file) if r["arm"] in OLD]
        expected = {(c["id"], s, a) for c, s in jobs for a in OLD}
        if len(rows) != len(expected) or set(map(key, rows)) != expected:
            raise ValueError("Step 4A panel mismatch")
        rows, pools = score(jobs, roots, rows)
        dist = dict(extractor="torch-fidelity inception-v3-compat pool3 2048",
                    kid="Unscaled unbiased polynomial MMD squared",
                    bootstrap=dict(unit="photo", reps=stats.REPS, seed=stats.SEED),
                    arms={**{a: OPTIONS[a] for a in HEAD_ARMS}, DAMPED: dict(AB2, ab2_alpha=.5), **options},
                    checkpoint=selection["checkpoint"], digest=digest, visual_rows=sheet(jobs, roots))
        if "move_lora_ab2" in options:
            sheet(jobs, roots, AB2_COLUMNS, "step5_lora_ab2_visual.jpg")
    panel = stats.bootstrap(rows, metrics.MAIN + metrics.REFERENCE, arms=tuple(roots),
                            jobs=[(c["id"], s) for c, s in jobs], lower_is_better=["lpips_ref"])
    for name, data in (("rows", rows), ("summary", panel.means), ("paired", panel.paired)):
        with (OUT / f"step4b_ref30_{name}.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    for mode, ref in (("all_vs_source", "source"), ("seed0_vs_source", "source"),
                      ("ref_vs_full30", "full30")):
        dist.setdefault(mode, {})
        for arm in (("move_lora_ab2",) if extend else roots):
            if arm != ref:
                x = pools[arm][::2] if mode == "seed0_vs_source" else pools[arm]
                y = pools[ref]
                dist[mode][arm] = dict(n_generated=len(x), n_reference=len(y),
                                       **metrics.distribution(x, y))
    common.write_json(OUT / "step4b_ref30_dist.json", dist)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extend-ab2", action="store_true", help="Add AB2 to the saved Euler panel")
    args = parser.parse_args()
    common.setup()
    main(args.extend_ab2)
