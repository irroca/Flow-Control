"""Cache exact full30 endpoints and interpolated supervision on the move grid."""

import argparse
import time
from pathlib import Path
import sys
from statistics import mean

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import step3_common as common
from flow_control.distill import full30, move_nodes, teacher_jobs
from flow_control.pipeline import FlowControlPipeline


def collect(count):
    jobs = list(teacher_jobs(train_count=count))
    pipe = FlowControlPipeline()
    rows = []
    for i, (split, case, seed, path) in enumerate(jobs, 1):
        start = time.perf_counter()
        p = pipe.prepare(case, seed)
        hashes = p.hashes()
        elapsed = None
        if path.exists():
            from safetensors import safe_open
            with safe_open(path, framework="pt") as f:
                if f.metadata() != hashes:
                    raise ValueError(path)
            data = load_file(str(path), device="cuda")
        else:
            torch.cuda.synchronize()
            before = time.perf_counter()
            data = full30(pipe, p)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - before
            path.parent.mkdir(exist_ok=True, parents=True)
            tmp = path.with_suffix(".tmp")
            save_file(data, str(tmp), metadata=hashes)
            tmp.replace(path)
        if not (torch.equal(data["nodes"], move_nodes(pipe)) and torch.isfinite(data["target"]).all()
                and torch.equal(data["target"][0], p.z0)
                and torch.equal(data["target"][6], data["final"])):
            raise ValueError(path)
        rows.append(dict(id=case["id"], split=split, seed=seed, full30_seconds=elapsed,
                         total_seconds=time.perf_counter()-start))
        print(i, len(jobs), rows[-1], flush=True)
        times = [r["full30_seconds"] for r in rows if r["full30_seconds"] is not None]
        common.write_json(Path("runs/step4/teacher_cache/manifest.json"),
                          dict(rows=rows, mean_seconds=mean(times) if times else None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-count", type=int, default=192)
    common.setup()
    collect(parser.parse_args().train_count)
