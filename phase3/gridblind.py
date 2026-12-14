"""Second, independent blind comparison. Share only results/phase3/grid_blind/public/."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

from phase3 import blind
from phase3.core import digest
from phase3.gridtest import LOCK, STUDY, jobs

OUT = Path("results/phase3/grid_blind")
TRACE = Path("results/phase3/grid/trace")
ARMS = ("move_conv", "split")
SEED = 7412302


def assign():
    with patch.multiple(blind, jobs=jobs, ARMS=ARMS):
        return blind.assign(SEED)


def check_key(key):
    if key["plan"] != STUDY or key["random_seed"] != SEED or key["study"] != blind.identifier(key["items"]):
        raise ValueError("Expected the independent grid study key")
    for item, (case, seed, rep, left) in zip(key["items"], assign(), strict=True):
        right = ARMS[1 - ARMS.index(left)]
        if (item["id"], item["seed"], item["replica"], item["left"], item["right"]) != (
                case["id"], seed, rep, left, right):
            raise ValueError("Unexpected grid assignment")


def verify(key):
    check_key(key)
    tag = digest(LOCK)
    for i, item in enumerate(key["items"]):
        trace = json.loads((TRACE / f'{item["id"]}_{item["seed"]}.json').read_bytes())
        if (trace["id"], trace["seed"], trace["lock"]) != (item["id"], item["seed"], tag):
            raise ValueError(f"Wrong grid trace for pair {i}")
        expected = [trace["arms"][item[side]]["rgb"] for side in ("left", "right")]
        if expected != item["source_hashes"]:
            raise ValueError(f"Grid RGB mismatch for pair {i}")
        for side in ("edge", "left", "right"):
            if digest(OUT / "public/images" / f"{i}_{side}.png") != item["files"][side]:
                raise ValueError(f"Thumbnail mismatch for pair {i}, {side}")


def summarize(key, answers):
    check_key(key)
    with patch.object(blind, "ARMS", ARMS):
        return blind.summarize(key, answers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("build")
    commands.add_parser("verify")
    commands.add_parser("summarize").add_argument("answers", type=Path, nargs="+")
    args = parser.parse_args()
    if args.action == "build":
        # Same CLI-scoped substitution as gridtest. Keep the first experiment intact.
        with patch.multiple(blind, jobs=jobs, ARMS=ARMS):
            blind.build(STUDY, SEED, OUT)
    key = json.loads((OUT / "key.json").read_bytes())
    if args.action == "summarize":
        print(json.dumps(summarize(key, [json.loads(p.read_bytes()) for p in args.answers]), indent=2))
    else:
        verify(key)
        print("Verified 32 grid pairs, 64 source RGB hashes and 96 thumbnails.", key["study"])


if __name__ == "__main__":
    main()
