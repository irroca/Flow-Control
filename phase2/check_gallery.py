"""Verify each offline preview against its full-resolution source on the generation host."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from PIL import Image
from phase2.design import load, seed_for
from phase2.seal import read_snapshot, OUT


def compare(pair):
    src, thumb, digest = pair
    buffer = BytesIO()
    mode = "L" if thumb.suffix == ".png" else "RGB"
    with Image.open(src) as orig:
        im = orig.convert(mode)
    if digest and sha256(im.tobytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected RGB pixels at {src}")
    im.thumbnail((384,384), Image.Resampling.LANCZOS)
    im.save(buffer, format="PNG" if mode == "L" else "JPEG", quality=86)
    if buffer.getvalue() != thumb.read_bytes():
        raise ValueError(f"Preview differs from source at {thumb}")
    return sha256(buffer.getvalue()).hexdigest()


def main():
    cfg, cases = load()
    hashes = {(r["id"], r["arm"]):r["image_hash"] for r in read_snapshot(cfg, cases)}
    pairs = []
    for i, c in enumerate(cases):
        sub = Path(c["id"]) / str(seed_for(cfg, i))
        for a in ["control", *cfg["arms"]]:
            thumb = OUT/"thumbs"/sub/(a + (".png" if a=="control" else ".jpg"))
            pairs.append((Path("runs/phase2")/sub/(a+".png"), thumb, hashes.get((c["id"],a))))
    with ThreadPoolExecutor(3) as executor:
        digests = list(executor.map(compare, pairs))
    info = dict(verified=len(digests), rgb=len(hashes), controls=len(cases),
                preview_digest=sha256("".join(digests).encode()).hexdigest(),
                manifest=cfg["manifest_sha256"])
    (OUT/"gallery_check.json").write_text(json.dumps(info,indent=2)+"\n")
    print(info)


if __name__ == "__main__":
    main()
