"""Build a self-contained offline comparison page from the pilot CSV and PNGs.

Run from the repository root with
    python -m scripts.gallery --run runs/pilot --out results/pilot
"""
import argparse
import csv
import json
import math
from pathlib import Path
import re

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
METRICS = (
    "f1", "excess_f1", "precision", "recall", "target_density", "pred_density",
    "siglip", "seconds", "n_dit", "n_control", "peak_gib",
)


def number(value):
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def thumbnail(source, dest):
    if not source.is_file():
        return None
    with Image.open(source) as im:
        im = im.convert("L" if dest.suffix == ".png" else "RGB")
        im.thumbnail((384, 384), Image.Resampling.LANCZOS)
        im.save(dest, quality=86)
    return dest.relative_to(dest.parent.parent).as_posix()


def build(run, out):
    config = "budget" if out.name == "budget" else "pilot"
    cfg = json.loads((ROOT / f"configs/{config}.json").read_text(encoding="utf-8"))
    cases = json.loads((ROOT / "data/cases.json").read_text(encoding="utf-8"))
    with (out / "rows.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"{out / 'rows.csv'} has no data rows")
    thumbs = out / "thumbs"
    thumbs.mkdir(exist_ok=True)
    groups = {}
    available = set()
    missing = 0
    for index, row in enumerate(rows):
        name, seed, arm = (row[k].strip() for k in ("id", "seed", "arm"))
        if not all(re.fullmatch(r"[a-zA-Z0-9_-]+", s) for s in (name, seed, arm)):
            raise ValueError(f"Invalid id, seed or arm on CSV row {index + 2}")
        folder = run / name / seed
        ready = groups.setdefault(name, {})
        if seed not in ready:
            control = thumbnail(folder / "control.png", thumbs / f"c{index}.png")
            missing += int(control is None)
            ready[seed] = {"control": control, "arms": {}}
        arms = ready[seed]["arms"]
        if arm in arms:
            raise ValueError(f"Duplicate record {(name, seed, arm)}")
        image = thumbnail(folder / f"{arm}.png", thumbs / f"g{index}.jpg")
        missing += int(image is None)
        arms[arm] = {k: number(row.get(k)) for k in METRICS}
        arms[arm]["image"] = image
        available.add(arm)

    by_name = {c["id"]: c for c in cases}
    samples = []
    splits = {r["id"].strip(): r.get("split", "") for r in rows}
    for name in dict.fromkeys([*by_name, *groups]):
        if name not in groups:
            continue
        meta = by_name.get(name, {})
        samples.append({"id": name, "prompt": meta.get("prompt", ""),
                        "split": splits[name] or meta.get("split", ""), "seeds": groups[name]})
    order = [a for a in cfg["arms"] if a in available]
    data = {"samples": samples, "order": order + sorted(available.difference(order)),
            "count": len(rows), "radius": cfg["radius"]}
    template = Path(__file__).with_name("gallery_template.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    # Prevent text fields containing an HTML closing tag from ending the data block.
    page = template.replace("__PILOT_DATA__", payload.replace("<", r"\u003c"))
    (out / "index.html").write_text(page, encoding="utf-8")
    print(f"{out / 'index.html'} | {len(samples)} cases | {len(rows)} rows | {missing} missing images")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.run, args.out)


if __name__ == "__main__":
    main()
