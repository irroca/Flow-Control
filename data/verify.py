"""Verify the pilot images. Use --fetch to restore missing files from their pinned sources."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="download missing images only")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    rows = json.loads((root / "data/cases.json").read_text(encoding="utf-8"))
    seen = set()
    for case in rows:
        target = root / case["image"]
        if case["id"] in seen or target != root / "data/originals" / (case["id"] + ".png"):
            raise ValueError(f"Unexpected image record for {case['id']}")
        seen.add(case["id"])
        if not target.exists() and args.fetch:
            with urlopen(case["source"], timeout=90) as response:
                payload = response.read()
            if hashlib.sha256(payload).hexdigest() != case["sha256"]:
                raise ValueError(f"Bad download for {target.name}")
            target.parent.mkdir(exist_ok=True)
            with target.open("xb") as stream:
                stream.write(payload)
        if hashlib.sha256(target.read_bytes()).hexdigest() != case["sha256"]:
            raise ValueError(f"Local file differs from manifest: {target.name}")
    print(f"Verified {len(rows)} pilot images.")


if __name__ == "__main__":
    main()
