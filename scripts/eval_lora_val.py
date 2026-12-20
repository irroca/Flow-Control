"""Select one merged LoRA using only the disjoint teacher validation cache."""

import csv
import gc
import shutil
import sys
from hashlib import sha256
from pathlib import Path
from statistics import mean

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import step3_common as common
from scripts.eval_phase4_standard import OUT, generated, source_photo
from scripts.train_move_lora import inputs
from flow_control import metrics
from flow_control.distill import teacher_jobs
from flow_control.pipeline import FlowControlPipeline

RUN = Path("runs/step4/move_lora_run")
ADAPTER = OUT / "adapters/move_lora"
EULER = dict(grid="move", policy="hold", solver="euler", ab2_alpha=0.)
AB2 = dict(EULER, solver="ab2", ab2_alpha=.25)
OBJECTIVES = ("lpips_ref", "pick_score", "siglip", "net_512")


def fingerprint(path):
    digest = sha256()
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        digest.update((path / name).read_bytes())
    return digest.hexdigest()


def merged(path):
    pipe = FlowControlPipeline(adapter_path=path)
    if pipe.pipe.transformer.dtype != torch.float16:
        raise ValueError("Expected FP16 inference")
    return pipe


@torch.inference_mode()
def generate(jobs, folder, path, options, references=False):
    pipe = merged(path)
    for job in jobs:
        _, case, seed, _ = job
        p, target = inputs(pipe, job)
        dest = folder / case["id"]
        if references:
            vae = pipe.pipe.vae
            z = target[-1].to(vae.dtype)
            rgb = vae.decode(z / vae.config.scaling_factor + vae.config.shift_factor,
                             return_dict=False)[0]
            dest.mkdir(parents=True, exist_ok=True)
            pipe.pipe.image_processor.postprocess(rgb, output_type="pil")[0].save(dest / "full30.png")
        for arm, kwargs in options.items():
            record = common.render(pipe, p, dest, arm, kwargs)
            if (record["n_dit"], record["n_control"]) != (6, 2):
                raise ValueError("Unexpected validation budget")
    print("Rendered", list(options), flush=True)


def score(jobs, folders):
    gc.collect()
    torch.cuda.empty_cache()
    scorer = common.scorer()
    rows = {a: [] for a in folders}
    pools = {a: [] for a in (*folders, "full30", "source")}
    for _, case, _, _ in jobs:
        images = [generated(f / case["id"], a) for a, f in folders.items()]
        images.append(generated(RUN / "val" / case["id"], "full30"))
        values, pool = scorer.score(case["prompt"], source_photo(case), images, len(images)-1)
        for a, v in zip(folders, values):
            rows[a].append(v)
        for a, feature in zip(("source", *folders, "full30"), pool, strict=True):
            pools[a].append(feature.cpu())
    summary = {}
    for a, records in rows.items():
        row = dict(arm=a, n=len(records))
        row.update({k: mean(r[k] for r in records) for k in metrics.MAIN + metrics.REFERENCE})
        for ref in ("source", "full30"):
            d = metrics.distribution(torch.stack(pools[a]), torch.stack(pools[ref]))
            row.update({f"{k}_{ref}": v for k, v in d.items()})
        summary[a] = row
    return summary


def gains(row, base):
    # Fixed practical scales, set before screening. Positive is always better.
    return [(row[k]-base[k])/scale for k, scale in
            zip(OBJECTIVES, (-.05, .5, .01, .02), strict=True)]


def guarded(row, base):
    return (row["net_512"] >= base["net_512"] and row["f1"] >= base["f1"]
            and all(row[k] <= base[k] for k in ("fid_source", "fid_full30",
                                                "kid_source", "kid_full30")))


def rank(row, base):
    delta = gains(row, base)
    return mean(delta) + min(delta)


def main():
    jobs = [job for job in teacher_jobs() if job[0] == "val"]
    if len({j[1]["id"] for j in jobs}) != 24:
        raise ValueError("Expected 24 distinct validation photos")
    checkpoints = {p.name: p for p in sorted(RUN.glob("ckpt_*")) if p.is_dir()}
    if set(checkpoints) != {f"ckpt_{i:04d}" for i in range(144, 577, 144)}:
        raise ValueError("Incomplete or unexpected checkpoint set")
    options = {"move": EULER, "move_ab2_damped": dict(AB2, ab2_alpha=.5)}
    folders = dict.fromkeys(options, RUN / "val")
    generate(jobs, RUN / "val", None, options, references=True)
    for arm, path in checkpoints.items():
        options[arm] = EULER
        folders[arm] = RUN / "val" / fingerprint(path)
        generate(jobs, folders[arm], path, {arm: EULER})
    rows = score(jobs, folders)
    base = rows["move"]
    eligible = [a for a in checkpoints if guarded(rows[a], base)]
    if not eligible:
        print(rows, flush=True)
        raise RuntimeError("No checkpoint cleared the move edge and distribution guards")
    winner = max(eligible, key=lambda a: rank(rows[a], base))
    extra = winner + "_ab2"
    options[extra] = AB2
    generate(jobs, folders[winner], checkpoints[winner], {extra: AB2})
    # Match scoring batch size and position for the solver comparison.
    paired = {extra if a == winner else a: f for a, f in folders.items()}
    rows[extra] = score(jobs, paired)[extra]
    delta = gains(rows[extra], rows[winner])
    include = guarded(rows[extra], rows[winner]) and min(delta) >= 0 and max(delta) > 0
    for a, row in rows.items():
        row.update(**options[a], balanced_gain=rank(row, base), guarded=guarded(row, base),
                   selected=a == winner, screen=a == winner or (a == extra and include))
    with (OUT / "step4b_val_summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(base))
        writer.writeheader()
        writer.writerows(rows.values())
    shutil.copytree(checkpoints[winner], ADAPTER, dirs_exist_ok=True)
    digest = fingerprint(checkpoints[winner])
    if digest != fingerprint(ADAPTER):
        raise ValueError("Adapter copy mismatch")
    common.write_json(OUT / "step4b_selection.json", dict(checkpoint=winner, digest=digest,
                      include_ab2=include, validation_ids=[j[1]["id"] for j in jobs]))
    print("Selected", winner, "include_ab2", include)


if __name__ == "__main__":
    common.setup()
    main()
