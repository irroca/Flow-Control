"""Run python -m phase3.prepare after preparing phases 1 and 2. Only data/phase3 is writable."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from phase2 import prepare as source

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/phase3"
SPLITS = ["train"] * 48 + ["val"] * 8 + ["test"] * 32
PHASE2_SHA = "d70858884e896a712b18975c3e74e86f3050eb76fa7518136edc68c39c4ab4e5"


def prior_data():
    """Check the actual previous RGB pixels, not just disjoint COCO IDs."""
    pilot = json.loads((ROOT / "data/cases.json").read_bytes())
    raw = (ROOT / "data/phase2/cases.json").read_bytes()
    if sha256(raw).hexdigest() != PHASE2_SHA or len(pilot) != 12:
        raise ValueError("Unexpected previous manifest")
    previous = json.loads(raw)
    seen = set()
    for row in pilot + previous:
        image = (ROOT / row["image"]).read_bytes()
        if sha256(image).hexdigest() != row["sha256"]:
            raise ValueError(f'Changed source file {row["id"]}')
        rgb = source.pixel_hash(image)
        if rgb in seen or row.get("rgb_sha256", rgb) != rgb:
            raise ValueError(f'Changed or repeated RGB data {row["id"]}')
        seen.add(rgb)
    # candidates() would populate the phase-2 cache if missing. Leave prior data strictly read-only.
    if not (source.OUT / "captions.deflate").is_file():
        raise FileNotFoundError("Prepare the phase-2 caption cache first")
    pool = source.candidates()
    if [r["coco_id"] for r in previous] != [m["id"] for m, _ in pool[:len(previous)]]:
        raise ValueError("The pinned phase-2 prefix no longer matches the ranked candidates")
    return seen, pool[len(previous):]


def image_row(pair):
    m, caption = pair
    key = "val2017/" + m["file_name"]
    path = OUT / "originals" / m["file_name"]
    payload = path.read_bytes() if path.exists() else source.download(key)
    rgb = source.pixel_hash(payload, (m["width"], m["height"]))
    if not path.exists():
        source.save(path, payload)
    return {
        "id": f'coco{m["id"]:012d}', "image": path.relative_to(ROOT).as_posix(),
        "prompt": caption["caption"].strip(), "sha256": sha256(payload).hexdigest(), "rgb_sha256": rgb,
        "source": source.BUCKET + key, "flickr_url": m["flickr_url"],
        "license": "CC BY 2.0", "license_url": "https://creativecommons.org/licenses/by/2.0/",
        "width": m["width"], "height": m["height"], "coco_id": m["id"],
        "caption_id": caption["id"], "caption_license": "CC BY 4.0",
        "annotation_source": source.BUCKET + source.ANNOTATIONS + "#annotations/captions_val2017.json",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    seen, pool = prior_data()
    print(f"Verified {len(seen)} prior images, {len(pool)} available candidates", flush=True)
    (OUT / "originals").mkdir(parents=True, exist_ok=True)
    rows, cursor = [], 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        while len(rows) < len(SPLITS):
            batch = pool[cursor:cursor + len(SPLITS) - len(rows)]
            if not batch:
                raise ValueError("Not enough unique candidates")
            # map preserves rank even when downloads finish in a different order.
            for row in executor.map(image_row, batch):
                cursor += 1
                if row["rgb_sha256"] in seen:
                    print(f'Skipping pixel duplicate {row["id"]}', flush=True)
                    continue
                seen.add(row["rgb_sha256"])
                row["split"] = SPLITS[len(rows)]
                rows.append(row)
                if len(rows) in (16, 32, 48, 56, 72, 88):
                    print(f"Verified {len(rows)}/{len(SPLITS)} new images", flush=True)
    path = OUT / "cases.json"
    data = (json.dumps(rows, ensure_ascii=False, indent=2) + "\n").encode()
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Published manifest changed: {path}")
    else:
        source.save(path, data)
    print(f"{len(rows)} selected from {cursor}, {len(seen)} distinct RGB images in all phases")
    print(f"{path.relative_to(ROOT)} SHA-256 {sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
