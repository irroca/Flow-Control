"""Build the offline phase 4 browser from scored JPEG sheets and both paired tables."""
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import re

from PIL import Image

from phase4.design import BASE, CALLS, SEED

ROOT = Path("results/phase4")
MANIFEST = Path("data/phase4/cases.json")
ARMS = (*BASE, "full30")  # left to right, after Canny
CANDIDATE = "move_conv"
METRICS = ("net_512", "siglip", "net_f1")
HASHES = ("noise_hash", "condition_hash", "text_hash", "pooled_hash")


def table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def collect(root, cases):
    groups = {c["id"]: {} for c in cases}
    if len(cases) != 200 or len(groups) != 200 or any(c["ref30"] is not (i % 4 == 0) for i, c in enumerate(cases)):
        raise ValueError("Expected 200 unique photos with each fourth photo starting at #1 flagged ref30")
    costs, pairs = {}, {}
    for row in table(root / "rows.csv"):
        name, seed, arm = row["id"], int(row["seed"]), row["arm"]
        block = groups[name].setdefault(seed, {})
        hashes = tuple(row[h] for h in HASHES)
        calls = [int(row["n_dit"]), int(row["n_control"])]
        if arm in block or not row["image_hash"] or not all(hashes) or pairs.setdefault((name, seed), hashes) != hashes:
            raise ValueError(f"Duplicate or unpaired image {name} {seed} {arm}")
        if row["split"] != "test" or calls != CALLS[arm][:2] or costs.setdefault(arm, calls) != calls:
            raise ValueError(f"Inconsistent calls for {arm}")
        block[arm] = [float(row[k]) for k in METRICS]
    items = []
    for i, c in enumerate(cases):
        name = c["id"]
        group = groups[name]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or set(group) != {SEED + i, SEED + i + 1000}:
            raise ValueError(f"Expected a safe photo ID and two seeds for {name}")
        arms = ARMS if c["ref30"] else ARMS[:-1]
        reps = []
        for seed, scores in sorted(group.items()):
            if set(scores) != set(arms):
                raise ValueError(f"Incomplete method set for {name} {seed}")
            filename = f"sheets/{name}_{seed}.jpg"
            record = root / "scores" / f"{name}_{seed}.json"
            if record.exists() and json.loads(record.read_bytes())["sheet"] != sha256((root / filename).read_bytes()).hexdigest():
                raise ValueError(f"Unexpected JPEG hash for {filename}")
            with Image.open(root / filename) as sheet:
                if sheet.width != 14 + 310 * (1 + len(arms)) or sheet.height < 336:
                    raise ValueError(f"Expected a single sheet row in {filename}")
                sheet.load()
                reps.append(dict(seed=seed, file=filename, width=sheet.width, top=sheet.height - 336, scores=scores))
        means = {a: [(x + y) / 2 for x, y in zip(reps[0]["scores"][a], reps[1]["scores"][a])] for a in arms}
        diffs = {a: [x - y for x, y in zip(means[CANDIDATE], means[a])] for a in arms if a != CANDIDATE}
        items.append(dict(id=name, index=i + 1, prompt=c["prompt"], ref=c["ref30"], reps=reps, diffs=diffs))
    return items, costs


def paired(path, items, arms):
    """Cross-check the reported contrast, population, sign and counts from unrounded photo means."""
    rows = table(path)
    result = {}
    for arm in arms:
        if arm == CANDIDATE:
            continue
        result[arm] = []
        for j, metric in enumerate(METRICS):
            matches = [r for r in rows if (r["arm_a"], r["arm_b"], r["metric"]) == (CANDIDATE, arm, metric)]
            if len(matches) != 1:
                raise ValueError(f"Missing or repeated {CANDIDATE} minus {arm} / {metric} in {path}")
            row = matches[0]
            delta, low, high = (float(row[k]) for k in ("delta", "low", "high"))
            counts = [int(row[k]) for k in ("wins", "ties", "losses")]
            diffs = [item["diffs"][arm][j] for item in items]
            expected = [sum(d > 0 for d in diffs), diffs.count(0), sum(d < 0 for d in diffs)]
            if (int(row["n_images"]) != len(items) or counts != expected or low > high or
                    not math.isclose(delta, math.fsum(diffs) / len(items), rel_tol=0, abs_tol=1e-10)):
                raise ValueError(f"Photo-level contrast mismatch for {arm} / {metric} in {path}")
            result[arm].append(dict(delta=delta, low=low, high=high, counts=counts))
    return result


def build(root=ROOT, manifest=MANIFEST):
    items, costs = collect(root, json.loads(manifest.read_bytes()))
    main = paired(root / "paired.csv", items, ARMS[:-1])
    ref = paired(root / "ref_paired.csv", [item for item in items if item["ref"]], ARMS)
    payload = json.dumps(dict(items=items, costs=costs, arms=ARMS, main=main, ref=ref),
                         ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    dest = root / "index.html"
    dest.write_text(template.replace("__PAYLOAD__", payload), encoding="utf-8")
    print(f"{dest} · 200 photos, 400 paired sheets, 1,700 outputs, 21 checked contrasts")


if __name__ == "__main__":
    build()
