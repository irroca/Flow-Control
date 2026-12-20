"""Evaluate the complete paired Phase 4 panel and its nested full30 panel."""

import csv
import gc
import json
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import step3_common as common
from scripts.eval_lora_val import AB2, ADAPTER, EULER, fingerprint, merged
from scripts.eval_move_heads import DAMPED, HEADS, OPTIONS
from scripts.eval_phase4_standard import ARMS, CALLS, OUT, generated, key, plan, source_photo
from flow_control import metrics, stats
from flow_control.heads import load_head
from flow_control.pipeline import FlowControlPipeline

RUN = Path("runs/step5/phase4")
HEAD_ARMS = ("move_conv_retrain", "move_ab2_conv")
BASE = {DAMPED: dict(solver="ab2", ab2_alpha=.5), **{a: OPTIONS[a] for a in HEAD_ARMS}}
LORA = {"move_lora": EULER, "move_lora_ab2": AB2}
MAIN = (*ARMS, *BASE, *LORA)
REFERENCE = (*MAIN, "full30")


def checkpoints():
    digest = fingerprint(ADAPTER)
    if digest != json.loads((OUT / "step4b_selection.json").read_bytes())["digest"]:
        raise ValueError("Unexpected adapter")
    roots = {DAMPED: common.RUN / "training_free"}
    roots.update(dict.fromkeys(LORA, Path("runs/step4/ref30") / digest))
    for arm in HEAD_ARMS:
        digest = sha256((HEADS / f"{arm}.safetensors").read_bytes()).hexdigest()
        roots[arm] = Path("runs/step4/heads") / digest
    return roots


def verified(folder, arm, inputs, options):
    path = folder / f"{arm}.json"
    if not path.exists() or not (folder / f"{arm}.png").exists():
        return None
    meta = json.loads(path.read_bytes())
    tag = meta["tag"]
    if (tag["inputs"] != inputs or tag["options"] != options
            or tag["head"] != ("conv" if arm in HEAD_ARMS else None)
            or (meta["n_dit"], meta["n_control"]) != (6, 2)
            or common.digest(generated(folder, arm)) != meta["image_hash"]):
        raise ValueError(f"Invalid checkpoint {path}")
    return meta["image_hash"]


def generate(jobs, roots, options, records):
    pipe = merged(ADAPTER) if options is LORA else FlowControlPipeline()
    heads = {a: load_head(HEADS / f"{a}.safetensors", "cuda") for a in options if a in HEAD_ARMS}
    counts = Counter()
    for i, (case, seed, arms) in enumerate(jobs, 1):
        p = common.paired(pipe, case, seed, arms)
        rel = Path(case["id"]) / str(seed)
        for arm, opts in options.items():
            folder = roots[arm] / rel
            digest = verified(folder, arm, p.hashes(), opts)
            if digest is None:
                folder = RUN / roots[arm].name / rel
                digest = verified(folder, arm, p.hashes(), opts)
            if digest is None:
                kwargs = dict(opts, head=heads[arm]) if arm in heads else opts
                common.render(pipe, p, folder, arm, kwargs)
                digest = verified(folder, arm, p.hashes(), opts)
                if digest is None:
                    raise ValueError(f"Missing render {folder}/{arm}")
                counts["new"] += 1
            else:
                counts["reused"] += 1
            records[case["id"], seed, arm] = folder, digest
        if i == 1 or i % 10 == 0:
            print(list(options), i, dict(counts), flush=True)


def cached_rows():
    rows = {}
    for name in ("step4b_ref30", "phase4_baseline"):
        with (OUT / f"{name}_rows.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                rows[key(row)] = row
    return rows


def read_image(name, seed, arm, records):
    if arm in CALLS:
        folder = common.REF / name / str(seed)
        meta = json.loads((folder / f"{arm}.json").read_bytes())
        if key(meta) != (name, seed, arm) or (meta["n_dit"], meta["n_control"]) != CALLS[arm]:
            raise ValueError(f"Invalid baseline {folder}/{arm}")
        digest = meta["image_hash"]
    else:
        folder, digest = records[name, seed, arm]
    image = generated(folder, arm)
    if common.digest(image) != digest:
        raise ValueError(f"RGB mismatch {folder}/{arm}")
    return image, digest


@torch.inference_mode()
def extract(scorer, images):
    batch = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous()
    return scorer.inception(batch.to(scorer.device))[0].flatten(1).cpu()


def score(jobs, records):
    scorer = common.scorer()
    cache = cached_rows()
    rows, pools = [], defaultdict(list)
    fresh = 0
    for i, (case, seed, _) in enumerate(jobs):
        name = case["id"]
        arms = REFERENCE if case["ref30"] else MAIN
        if i % 2 == 0:
            source = source_photo(case)
        path = RUN / "scores" / name / f"{seed}.json"
        if path.exists():
            cache.update((key(r), r) for r in json.loads(path.read_bytes()))
        images, block, missing = {}, {}, []
        for a in arms:
            images[a], digest = read_image(name, seed, a, records)
            dit, control = CALLS.get(a, (6, 2))
            row = dict(id=name, seed=seed, replica=i % 2, arm=a, split="test", ref30=case["ref30"],
                       n_dit=dit, n_control=control, image_hash=digest)
            old = cache.get(key(row), {})
            if all(str(old.get(k)) == str(v) for k, v in row.items()):
                block[a] = old
            else:
                block[a] = row
                missing.append(a)
        if missing:
            batch = missing.copy()
            if case["ref30"] and "full30" not in batch:
                batch.append("full30")
            ref = batch.index("full30") if case["ref30"] else None
            values, _ = scorer.score(case["prompt"], source, [images[a] for a in batch], ref)
            for a, value in zip(batch, values, strict=True):
                if a in missing:
                    block[a].update(value)
            common.write_json(path, list(block.values()))
            fresh += len(missing)
        rows.extend(block.values())
        # Use the same nine-image batch layout for every six-step comparison.
        for a, x in zip(MAIN, extract(scorer, [images[a] for a in MAIN]), strict=True):
            pools[a].append(x)
        if not i % 2:
            pools["source"].append(extract(scorer, [source])[0])
        if case["ref30"]:
            pools["full30"].append(extract(scorer, [images["full30"]])[0])
        if (i + 1) % 10 == 0:
            print("Scored", i + 1, "rows", len(rows), "fresh", fresh, flush=True)
    return rows, {a: torch.stack(v) for a, v in pools.items()}


def table(name, rows):
    path = OUT / f"final_phase4_{name}.csv"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def summarize(jobs, rows, pools, roots):
    refs = [i for i, (c, _, _) in enumerate(jobs) if c["ref30"]]
    keys = [(c["id"], s) for c, s, _ in jobs]
    main = stats.bootstrap((r for r in rows if r["arm"] != "full30"), metrics.MAIN,
                           arms=MAIN, jobs=keys)
    ref = stats.bootstrap((r for r in rows if str(r["ref30"]) == "True"),
                          metrics.MAIN + metrics.REFERENCE, arms=REFERENCE,
                          jobs=[keys[i] for i in refs], lower_is_better=["lpips_ref"])
    table("rows", rows)
    for prefix, panel in (("", main), ("ref_", ref)):
        table(prefix + "summary", panel.means)
        table(prefix + "paired", panel.paired)
    dist = dict(extractor="torch-fidelity inception-v3-compat pool3 2048",
                kid="Unscaled unbiased polynomial MMD squared", arms={**BASE, **LORA},
                checkpoints={a: str(root) for a, root in roots.items()},
                bootstrap=dict(unit="photo", reps=stats.REPS, seed=stats.SEED))
    for mode, index, target in (("all_vs_source", slice(None), "source"),
                                ("seed0_vs_source", slice(None, None, 2), "source"),
                                ("ref50_vs_full30", refs, "full30")):
        dist[mode] = {}
        for arm in MAIN:
            x, y = pools[arm][index], pools[target]
            dist[mode][arm] = dict(n_generated=len(x), n_reference=len(y),
                                   **metrics.distribution(x, y))
    common.write_json(OUT / "final_phase4_dist.json", dist)


def main():
    common.setup()
    jobs = list(plan(json.loads(Path("data/phase4/cases.json").read_bytes())))
    roots, records = checkpoints(), {}
    for options in (BASE, LORA):
        generate(jobs, roots, options, records)
        gc.collect()
        torch.cuda.empty_cache()
    rows, pools = score(jobs, records)
    summarize(jobs, rows, pools, roots)
    print("Complete", len(rows), flush=True)


if __name__ == "__main__":
    main()
