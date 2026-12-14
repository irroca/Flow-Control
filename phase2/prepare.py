"""Build the pinned COCO val2017 CC BY 2.0 subset from the repository root.

Run python phase2/prepare.py. Existing files are checked against the published
manifest. A network error stops the run rather than changing the sample.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import threading
import time
import zlib

from PIL import Image
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/phase2"
BUCKET = "https://s3.amazonaws.com/images.cocodataset.org/"
BACKUP = "https://s3.us-east-1.amazonaws.com/images.cocodataset.org/"
ANNOTATIONS = "annotations/annotations_trainval2017.zip"
# Raw DEFLATE bytes of annotations/captions_val2017.json in this specific ZIP.
SPAN = "178103285-178908989"
CAPTION_SHA = "afe3b30e403dd7f228e2373023abbd60042a6e10ec6874d3652df034d289ebb9"
SALT = "flow-control-phase2-val2017-v1:"
DEV, TOTAL = 16, 320
LOCAL = threading.local()


def download(key, span=None):
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    for attempt in range(5):
        try:
            url = (BUCKET if attempt % 2 == 0 else BACKUP) + key
            headers = {"Range": "bytes=" + span} if span else {}
            with LOCAL.session.get(url, headers=headers, timeout=(8, 25), stream=True) as r:
                r.raise_for_status()
                if span and (r.status_code != 206 or r.headers.get("Content-Range") != f"bytes {span}/252907541"):
                    raise ValueError(f"Unexpected ZIP range from {url}")
                return r.content
        except (requests.RequestException, ValueError):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def save(path, data):
    part = path.with_suffix(path.suffix + ".part")
    part.write_bytes(data)
    part.replace(path)


def candidates():
    archive = OUT / "captions.deflate"
    compressed = archive.read_bytes() if archive.exists() else download(ANNOTATIONS, SPAN)
    raw = zlib.decompress(compressed, -15)
    if sha256(raw).hexdigest() != CAPTION_SHA:
        raise ValueError("COCO caption annotation digest changed")
    if not archive.exists():
        save(archive, compressed)
    meta = json.loads(raw)
    caps = {}
    for cap in sorted(meta["annotations"], key=lambda c: c["id"]):
        if cap["caption"].strip():
            caps.setdefault(cap["image_id"], cap)
    rows = [m for m in meta["images"] if m["license"] == 4 and min(m["width"], m["height"]) >= 400]
    if len(rows) != 719:
        raise ValueError("Unexpected candidate count")
    rows.sort(key=lambda m: sha256((SALT + str(m["id"])).encode()).digest())
    return [(m, caps[m["id"]]) for m in rows]


def pixel_hash(payload, shape=None):
    with Image.open(BytesIO(payload)) as im:
        if shape and im.size != shape:
            raise ValueError(f"Expected {shape}, found {im.size}")
        rgb = im.convert("RGB")
        return sha256(f"{rgb.width}x{rgb.height}:".encode() + rgb.tobytes()).hexdigest()


def get_image(pair):
    m, cap = pair
    name = f'coco{m["id"]:012d}'
    key = "val2017/" + m["file_name"]
    path = OUT / "originals" / m["file_name"]
    payload = path.read_bytes() if path.exists() else download(key)
    digest = pixel_hash(payload, (m["width"], m["height"]))
    if not path.exists():
        save(path, payload)
    return {
        "id": name, "image": path.relative_to(ROOT).as_posix(), "prompt": cap["caption"].strip(),
        "sha256": sha256(payload).hexdigest(), "rgb_sha256": digest,
        "source": BUCKET + key, "flickr_url": m["flickr_url"],
        "license": "CC BY 2.0", "license_url": "https://creativecommons.org/licenses/by/2.0/",
        "width": m["width"], "height": m["height"], "coco_id": m["id"],
        "caption_id": cap["id"], "caption_license": "CC BY 4.0",
        "annotation_source": BUCKET + ANNOTATIONS + "#annotations/captions_val2017.json",
    }


def publish(name, rows):
    path = OUT / name
    if path.exists():
        if json.loads(path.read_bytes()) != rows:
            raise ValueError(f"Published manifest differs: {path}")
    else:
        save(path, (json.dumps(rows, ensure_ascii=False, indent=2) + "\n").encode())
    print(f"{name}: {len(rows)} rows, SHA-256 {sha256(path.read_bytes()).hexdigest()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--dev-only", action="store_true")
    args = parser.parse_args()
    (OUT / "originals").mkdir(exist_ok=True, parents=True)
    pilot = json.loads((ROOT / "data/cases.json").read_bytes())
    seen = {pixel_hash((ROOT / m["image"]).read_bytes()) for m in pilot}
    print(f"Loaded {len(seen)} unique pilot image hashes", flush=True)
    pool = candidates()
    selected, cursor = [], 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for stop, filename in [(DEV, "dev.json"), (TOTAL, "cases.json")]:
            while len(selected) < stop:
                count = stop - len(selected)
                batch = pool[cursor:cursor + count]
                if len(batch) != count:
                    raise ValueError("Insufficient eligible images")
                for row in executor.map(get_image, batch):
                    cursor += 1
                    if row["rgb_sha256"] in seen:
                        print(f'Skipping duplicate {row["id"]}', flush=True)
                        continue
                    seen.add(row["rgb_sha256"])
                    row["split"] = "dev" if len(selected) < DEV else "test"
                    selected.append(row)
                    if len(selected) % 32 == 0:
                        print(f"{len(selected)}/{TOTAL} images verified", flush=True)
            publish(filename, selected)
            if args.dev_only:
                break
    print(f"Selected {len(selected)} from {cursor} candidates, {cursor - len(selected)} RGB duplicates", flush=True)


if __name__ == "__main__":
    main()
