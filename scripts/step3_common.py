"""Shared Phase 4 input checks, runtime settings and checkpoint I/O."""

import csv
import json
import os
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.eval_phase4_standard import CALLS, OUT, generated, key, plan
from flow_control import metrics

REF = Path("ref_runs/phase4")
RUN = Path("runs/step3")


def setup():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "3" or torch.cuda.device_count() != 1:
        raise RuntimeError("Run with CUDA_VISIBLE_DEVICES=3")
    for name, path in (("HF_HOME", "hf"), ("HF_HUB_CACHE", "hf/hub"), ("TORCH_HOME", "torch")):
        os.environ[name] = str(Path("cache", path).resolve())
    os.environ["HF_HUB_OFFLINE"] = "1"
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True, parents=True)
    print("GPU 3", torch.cuda.get_device_name(0), flush=True)


def scorer():
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return metrics.Scorer()


def ref_jobs():
    cases = json.loads(Path("data/phase4/cases.json").read_bytes())
    return [(case, seed) for case, seed, _ in plan(cases) if case["ref30"]]


def baseline(jobs):
    expected = {(c["id"], s, a) for c, s in jobs for a in CALLS}
    with (OUT / "final_phase4_rows.csv").open(newline="") as file:
        rows = [r for r in csv.DictReader(file) if r["ref30"] == "True" and r["arm"] in CALLS]
    if len(rows) != len(expected) or {key(r) for r in rows} != expected:
        raise ValueError("Missing or duplicate baseline rows")
    return {key(r): r for r in rows}


def paired(pipe, case, seed, arms=CALLS):
    p = pipe.prepare(case, seed)
    folder = REF / case["id"] / str(seed)
    hashes = p.hashes()
    for arm in arms:
        old = json.loads((folder / f"{arm}.json").read_bytes())
        if any(old[k] != v for k, v in hashes.items()):
            raise ValueError(f"Unpaired {folder}/{arm}")
    return p


def digest(image):
    return sha256(image.tobytes()).hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def table(name, rows):
    path = OUT / f"step3_{name}.csv"
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def render(pipe, p, folder, arm, kwargs, *, diagnostics=False):
    """Resume only completed images with the same code, inputs and settings."""
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / f"{arm}.json"
    options = {k: v for k, v in kwargs.items() if k != "head"}
    tag = dict(options=options, inputs=p.hashes(), diagnostics=diagnostics,
               head="conv" if "head" in kwargs else None,
               sampler=sha256(Path("src/flow_control/pipeline.py").read_bytes()).hexdigest())
    if path.exists():
        record = json.loads(path.read_bytes())
        if record["tag"] == tag and digest(generated(folder, arm)) == record["image_hash"]:
            return record
    out = pipe.sample(p, return_diagnostics=diagnostics, **kwargs)
    image, trace = out if diagnostics else (out, {})
    counts = pipe.last_counts
    if counts != (6, 6 if kwargs.get("policy") == "full" else 2) or np.asarray(image).std() < 1:
        raise ValueError(f"Invalid {folder}/{arm} sample or call counts")
    image.save(folder / f"{arm}.png", compress_level=1)
    record = dict(tag=tag, image_hash=digest(image), n_dit=counts[0], n_control=counts[1], **trace)
    write_json(path, record)
    return record
