"""Build the Phase 2 offline gallery. Run python -m phase2.gallery from the repository root."""
import argparse
import csv
import json
import math
from pathlib import Path
import re

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ("id", "split", "seed", "arm", "net_f1", "f1", "shift_f1", "siglip", "density")
PLAN = ROOT / "configs/phase2.json"


def numeric(value):
    try:
        n = float(value)
    except (ValueError, TypeError):
        return None
    return n if math.isfinite(n) else None


def thumbnail(source, dest, out):
    if not source.is_file():
        return None
    if not dest.is_file() or dest.stat().st_mtime_ns < source.stat().st_mtime_ns:
        dest.parent.mkdir(exist_ok=True, parents=True)
        with Image.open(source) as im:
            thumb = im.convert("L" if dest.suffix == ".png" else "RGB")
            thumb.thumbnail((384, 384), Image.Resampling.LANCZOS)
            thumb.save(dest, quality=86)
    return dest.relative_to(out).as_posix()


def build(run, out, cases):
    cfg = json.loads(PLAN.read_text(encoding="utf-8"))
    meta = {str(c["id"]): c for c in json.loads(cases.read_text(encoding="utf-8"))}
    with (out / "rows.csv").open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = set(REQUIRED).difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing columns in rows.csv: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError("No rows in rows.csv")
    groups = {}
    available = set()
    missing_images = 0
    for row in rows:
        name, seed, arm = (row[k].strip() for k in ("id", "seed", "arm"))
        if not all(re.fullmatch(r"[A-Za-z0-9_.-]+", x) and x not in (".", "..")
                   for x in (name, seed, arm)) or arm == "control":
            raise ValueError(f"Invalid image path components: {(name, seed, arm)}")
        if row.get("resolution") and numeric(row["resolution"]) != cfg["resolution"]:
            raise ValueError(f"Unexpected Phase 2 resolution: {row['resolution']}")
        source = run / name / seed
        thumbs = out / "thumbs" / name / seed
        if (name, seed) not in groups:
            control = thumbnail(source / "control.png", thumbs / "control.png", out)
            missing_images += int(control is None)
            case = meta.get(name, {})
            groups[name, seed] = {
                "id": name, "seed": seed, "split": row["split"] or case.get("split", ""),
                "prompt": case.get("prompt", ""), "density": numeric(row["density"]),
                "caption": case.get("caption_id"), "source": case.get("flickr_url", ""),
                "control": control, "arms": {},
            }
        arms = groups[name, seed]["arms"]
        if arm in arms:
            raise ValueError(f"Duplicate row for {(name, seed, arm)}")
        image = thumbnail(source / f"{arm}.png", thumbs / f"{arm}.jpg", out)
        missing_images += int(image is None)
        arms[arm] = {k: numeric(row[k]) for k in ("net_f1", "f1", "shift_f1", "siglip")}
        arms[arm]["image"] = image
        available.add(arm)
    order = {name: i for i, name in enumerate(meta)}
    pairs = sorted(groups.values(), key=lambda x: (order.get(x["id"], len(order)), x["id"], x["seed"]))
    arms = cfg["arms"]
    data = {"pairs": pairs, "order": [a for a in arms if a in available] + sorted(available.difference(arms)),
            "resolution": cfg["resolution"], "radius": cfg["radius"],
            "count": len(rows), "n_images": len({r["id"] for r in pairs})}
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    template = Path(__file__).with_name("gallery_template.html").read_text(encoding="utf-8")
    page = template.replace("__PHASE2_DATA__", payload.replace("<", r"\u003c"))
    (out / "index.html").write_text(page, encoding="utf-8")
    print(f"{out / 'index.html'}: {len(groups)} image/seed groups, {len(rows)} runs, {missing_images} missing PNGs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/phase2")
    parser.add_argument("--out", type=Path, default=ROOT / "results/phase2")
    parser.add_argument("--cases", type=Path, default=ROOT / "data/phase2/cases.json")
    args = parser.parse_args()
    build(args.run, args.out, args.cases)


if __name__ == "__main__":
    main()
