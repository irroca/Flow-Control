"""Repository-root CLI. Doctor never initializes model weights."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch

from .heads import load_head
from .pipeline import FlowControlPipeline

ROOT = Path("results/refined")
ADAPTER = str(ROOT / "adapters/move_lora")
MOVE = dict(grid="move", policy="hold", solver="euler")
AB2 = {**MOVE, "solver": "ab2", "ab2_alpha": .5}
PRESETS = {
    "move_lora_ab2": {**AB2, "ab2_alpha": .25, "adapter": ADAPTER},
    "move_lora": dict(MOVE, adapter=ADAPTER),
    "move_ab2_conv": dict(AB2, ab2_on_head=False, head_steps=(5,),
                          head=str(ROOT / "heads/move_ab2_conv.safetensors")),
    "move_conv_retrain": dict(MOVE, head_steps=(5,),
                              head=str(ROOT / "heads/move_conv_retrain.safetensors")),
    "move_ab2_damped": AB2,
    "move": MOVE,
    "split": dict(grid="split", policy="hold", solver="euler"),
    "full": dict(grid="default", policy="full", solver="euler"),
    "full30": dict(grid="default", policy="full", solver="euler"),
}
DIGEST = "0a52aaa024bf402f401d0ae61b322d7a3cb194dfc311114a54b42a989031306c"
SUMMARY = "e5413ba4dbfcaec59733e6018239fe3c7242207f45d315fa65d423d6e4484607"


def doctor():
    checks = {"imports": True, "project": Path("pyproject.toml").is_file(),
              "source": Path("src/flow_control/__init__.py").is_file()}

    def verify(path, expected):
        checks[str(path)] = path.is_file() and sha256(path.read_bytes()).hexdigest() == expected

    verify(ROOT / "final_phase4_summary.csv", SUMMARY)
    heads = ROOT / "heads"
    names = {p.stem for p in heads.glob("*.safetensors")} | {p.stem for p in heads.glob("*.json")}
    checks["head_set"] = names == {"move_ab2_conv", "move_conv_retrain", "move_linear_retrain",
                                    "move_point_retrain", "move_spatial_t"}
    for name in sorted(names):
        meta = heads / (name + ".json")
        try:
            expected = json.loads(meta.read_bytes())["weights_sha256"]
        except (OSError, KeyError, ValueError):
            expected = None
        verify(meta.with_suffix(".safetensors"), expected)
    weights = Path(ADAPTER) / "adapter_model.safetensors"
    config = weights.parent / "adapter_config.json"
    checks["adapter_config"] = config.is_file() and sha256(config.read_bytes()).hexdigest() == (
        "b31d305c6144ce7a2d5b9d07258b1d01c710ca852a5ba2475c0fd97af43797b8"
    )
    if weights.exists() and config.is_file():
        digest = sha256(config.read_bytes())
        digest.update(weights.read_bytes())
        checks["adapter_sha256"] = digest.hexdigest() == DIGEST
    ok = all(checks.values())
    print(json.dumps(dict(ok=ok, cuda=torch.cuda.is_available(), checks=checks,
                          adapter="present" if weights.exists() else "skipped")))
    return int(not ok)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="flow-control")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Check local files and CUDA offline")
    sample = commands.add_parser("sample")
    for key in ("image", "prompt", "out"):
        sample.add_argument("--" + key, required=True)
    sample.add_argument("--preset", choices=PRESETS, default="move_lora_ab2")
    sample.add_argument("--seed", type=int, default=110721)
    sample.add_argument("--cfg-scale", type=float, default=4.5)
    sample.add_argument("--control-scale", type=float, default=.8)
    sample.add_argument("--adapter")
    sample.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    if args.command == "doctor":
        return doctor()
    options = PRESETS[args.preset].copy()
    adapter = options.pop("adapter", None)
    adapter = args.adapter or adapter
    if adapter and not (Path(adapter) / "adapter_model.safetensors").is_file():
        parser.error(f"Missing adapter weights in {adapter}. Supply --adapter or use --preset move.")
    if "head" in options:
        options["head"] = load_head(options["head"], args.device)
    pipe = FlowControlPipeline(device=args.device, adapter_path=adapter)
    start = perf_counter()
    prepared = pipe.prepare(dict(image=args.image, prompt=args.prompt), args.seed)
    scales = dict(cfg_scale=args.cfg_scale, control_scale=args.control_scale)
    if args.preset == "full30":
        image = pipe.sample_teacher30(prepared, **scales)
        expected = (30, 30)
    else:
        image = pipe.sample(prepared, **options, **scales)
        expected = (6, 6 if args.preset == "full" else 2)
    if pipe.last_counts != expected:
        raise RuntimeError(f"Expected {expected}, got {pipe.last_counts}")
    elapsed = perf_counter() - start
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    image.save(args.out)
    print(json.dumps(dict(out=args.out, preset=args.preset, counts=pipe.last_counts,
                          elapsed_s=round(elapsed, 4))))
    return 0
