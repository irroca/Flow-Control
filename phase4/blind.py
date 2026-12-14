"""Optional 32-pair P0 review. Share only public/, never key.json.

python -m phase4.blind build
python -m phase4.blind verify [--pixels]
python -m phase4.blind summarize answers*.json
"""
import argparse
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageOps

from phase3 import blind
from phase4 import audit, design
from phase4.audit import digest, require
from scripts.edges import edges

OUT = design.OUT / "blind"
ARMS = ("move_conv", "split")
SEED = 210631
INDICES = tuple((2 * j + 1) * 200 // 64 for j in range(32))
SIDES = ("edge", "left", "right")
PLAN = dict(name="phase4", split="test", replicas=2, arms=list(ARMS),
            indices=list(INDICES), lock=audit.PIN)


def subset(split, replicas):
    require((split, replicas) == ("test", 2), "Expected two test replicas")
    jobs = list(design.jobs())
    require(len(jobs) == 400, "Expected 200 photos with two replicas")
    for i in INDICES:
        (a, s), (b, t) = jobs[2*i:2*i+2]
        require(a == b and (s, t) == (design.SEED + i, design.SEED + i + 1000),
                f"Invalid seed pair at index {i}")
        yield a, s
        yield b, t


def assign():
    # Use the original balanced shuffle. Neither scores nor generated pixels enter selection.
    with patch.multiple(blind, jobs=subset, ARMS=ARMS):
        return blind.assign(SEED)


def records():
    audit.verify_lock()
    pairs, traces = [], []
    for case, seed, replica, left in assign():
        raw = (design.OUT / "trace" / f'{case["id"]}_{seed}.json').read_bytes()
        trace = json.loads(raw)
        audit.check_trace(case, seed, trace)
        traces.append(trace)
        order = ARMS if left == ARMS[0] else ARMS[::-1]
        item = dict(id=case["id"], seed=seed, replica=replica, left=left, right=order[1],
                    source_hashes=[trace["arms"][a]["rgb"] for a in order], trace_sha256=digest(raw))
        pairs.append((case, trace, item))
    audit.check_inputs(traces)
    return pairs


def thumbnails(case, trace, item):
    """Recompute the control from the original photo. Decode the two native PNGs independently."""
    raw = Path(case["image"]).read_bytes()
    require(digest(raw) == case["sha256"], f"Changed reference photo {case['id']}")
    with Image.open(BytesIO(raw)) as source:
        rgb = ImageOps.fit(source.convert("RGB"), (1024, 1024), Image.Resampling.LANCZOS)
    images = {"edge": Image.fromarray(edges(np.asarray(rgb)))}
    folder = design.RUNS / case["id"] / str(item["seed"])
    for side in ("left", "right"):
        arm = item[side]
        info = trace["arms"][arm]
        meta = (folder / f"{arm}.json").read_bytes()
        require(digest(meta) == info["metadata"] and json.loads(meta) == audit.metadata(trace, arm),
                f"Unpaired input metadata at {folder}/{arm}")
        with Image.open(folder / f"{arm}.png") as image:
            require((image.format, image.mode, image.size) == ("PNG", "RGB", (1024, 1024)) and
                    digest(image.tobytes()) == info["rgb"], f"Invalid native image at {folder}/{arm}")
            images[side] = image.copy()
    for side, image in images.items():
        thumb = image.resize((512, 512), Image.Resampling.LANCZOS)
        thumb.info.clear()
        yield side, thumb


def page(study, pairs):
    payload = json.dumps(dict(study=study, prompts=[c["prompt"] for c, _, _ in pairs]),
                         ensure_ascii=False).replace("<", r"\u003c")
    return blind.PAGE.replace("__DATA__", payload)


def check_key(key, pairs):
    items = key["items"]
    require(key["plan"] == PLAN and key["random_seed"] == SEED and
            key["study"] == blind.identifier(items), "Wrong P0 key or modified assignments")
    for item, (_, _, expected) in zip(items, pairs, strict=True):
        hashes = item["files"]
        require(item == dict(expected, files=hashes) and set(hashes) == set(SIDES)
                and all(map(audit.valid_hash, hashes.values())), "Unexpected pair or image hashes")


def verify(out, *, pixels=False):
    """The distributed archive can be checked locally without copying the native runs."""
    pairs = records()
    key = json.loads((out / "key.json").read_bytes())
    check_key(key, pairs)
    public = out / "public"
    paths = {public / "index.html", public / "images"}
    paths.update(public / "images" / f"{i}_{side}.png" for i in range(32) for side in SIDES)
    require(set(public.rglob("*")) == paths and not any(p.is_symlink() for p in paths),
            "Unexpected or missing files in public review package")
    require((public / "index.html").read_text(encoding="utf-8") == page(key["study"], pairs),
            "Unexpected review page or prompts")
    for i, (case, trace, item) in enumerate(pairs):
        originals = dict(thumbnails(case, trace, item)) if pixels else {}
        for side in SIDES:
            raw = (public / "images" / f"{i}_{side}.png").read_bytes()
            require(digest(raw) == key["items"][i]["files"][side], f"Changed thumbnail {i}/{side}")
            with Image.open(BytesIO(raw)) as im:
                im.load()
                mode = "L" if side == "edge" else "RGB"
                require((im.format, im.size, im.mode) == ("PNG", (512, 512), mode) and not im.info,
                        f"Invalid thumbnail or retained metadata {i}/{side}")
                if pixels:
                    require(im.tobytes() == originals[side].tobytes(), f"Different pixels {i}/{side}")
    return key


def build(out):
    if out.exists():
        return verify(out, pixels=True)
    pairs = records()
    out.parent.mkdir(parents=True, exist_ok=True)
    # Publish only a complete package. Never overwrite an existing study or its key.
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "blind"
        public = stage / "public"
        (public / "images").mkdir(parents=True)
        items = []
        for i, (case, trace, item) in enumerate(pairs):
            hashes = {}
            for side, thumb in thumbnails(case, trace, item):
                path = public / "images" / f"{i}_{side}.png"
                thumb.save(path)
                hashes[side] = audit.file_hash(path)
            items.append(dict(item, files=hashes))
        key = dict(study=blind.identifier(items), random_seed=SEED, plan=PLAN, items=items)
        (stage / "key.json").write_text(json.dumps(key, indent=2) + "\n", encoding="utf-8")
        (public / "index.html").write_text(page(key["study"], pairs), encoding="utf-8")
        verify(stage)
        stage.rename(out)
    return key


def summarize(key, exports):
    check_key(key, records())
    with patch.object(blind, "ARMS", ARMS):
        return blind.summarize(key, exports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("build")
    commands.add_parser("verify").add_argument("--pixels", action="store_true",
                                               help="Recompute thumbnails from native images")
    commands.add_parser("summarize").add_argument("answers", type=Path, nargs="+")
    args = parser.parse_args()
    if args.action == "summarize":
        key = json.loads((OUT / "key.json").read_bytes())
        print(json.dumps(summarize(key, [json.loads(p.read_bytes()) for p in args.answers]), indent=2))
        return
    key = build(OUT) if args.action == "build" else verify(OUT, pixels=args.pixels)
    print("Verified 32 pairs, 32 traces and 96 thumbnails.", key["study"])
    print("Share only", OUT / "public", "| keep private", OUT / "key.json")


if __name__ == "__main__":
    main()
