"""Read-only offline checks supplementing verify_early.py and verify_late.py.

    python -B archive_tools/verify_inputs.py --stage plan inputs
    python -B archive_tools/verify_inputs.py --stage all --out new-check.json

The default layout is the local archive. --original contains the sealed study and
data. --replay contains runs/, cache/ and models/. --history is relative to
--replay and contains the new results/, retrain/ and transfer/ directories.
plan needs only the original evidence. text-base checks the 641 initial embeddings
before the edited prompts or the new training records have arrived. The optional
JSON report is created exclusively. No downloads or GPU calls are made.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import zlib

from PIL import Image, ImageOps

if __package__:
    from . import verify_early, verify_late
else:
    import verify_early
    import verify_late


PINS = {
    "configs/phase4.lock.json": "9b0b48e481ab555e9c61945fdf2d3ea8ce36fbe009f0d25f7d6304a0fa3a3f34",
    "data/cases.json": "da30c2de8afd55fb2233f4273b1a08aca3fabbdab62a87cc10800d60fc49f6da",
    "data/phase2/cases.json": "d70858884e896a712b18975c3e74e86f3050eb76fa7518136edc68c39c4ab4e5",
    "data/phase3/cases.json": "929811fe30a9ddc15017cc76a1779205eb565294b83bb7baca4343fa98fd5051",
    "data/phase3_grid/cases.json": "a0d1d7edd2cc7f3799dff7e099debc88320b5e9b40bd51584456cb58619e8540",
    "phase2/encode.py": "4454d785aeeab691d7fa5c873dbe2578f8129e8c464c42f6ad276ec5b273dce3",
    "results/phase2/snapshot.json": "1c05ce9bd3fbfb8f143dc900c3489316153dac83171a5ee661fa20e7d1e62e91",
}
COUNTS = dict(early=1056, main=6400, extra=486, students=1264, grid=1024,
              dev=832, p0=3400, features=121, text=641, edited=22)
RUN_BATCH = dict(pilot="early", budget="early", phase2="main", phase4="p0",
                 val="students", test="students", grid="grid", grid_refs="grid",
                 oracle="dev", positions="dev", relocate="dev",
                 **{f"phase2-{name}": "extra" for name in ("color", "tail", "factorial")})
CONTROL_RUNS = {"pilot", "budget", "phase2", "phase2-color"}
STAGES = ("plan", "inputs", "models", "paths", "controls", "text", "scores")


def require(ok, message):
    if not ok:
        raise ValueError(str(message))


def read(path):
    return json.loads(path.read_bytes())


def hash_file(path):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def files_under(root, folder):
    for path in (root / folder).rglob("*"):
        if path.name == ".DS_Store" or path.name.startswith("._"):
            continue
        require(not path.is_symlink(), f"Unexpected link {path}")
        if path.is_file():
            yield path.relative_to(root)


def exact_paths(actual, expected, label):
    if actual != expected:
        missing, extra = expected - actual, actual - expected
        raise ValueError(f"{label} missing {len(missing)} {sorted(map(str,missing))[:8]}, "
                         f"unexpected {len(extra)} {sorted(map(str,extra))[:8]}")


class Audit:
    def __init__(self, original, replay, history):
        self.original, self.replay, self.history = original, replay, history
        self.pins = dict(PINS)
        self.pins.update(json.loads(self.pinned("configs/phase4.lock.json")))
        self.cfg = json.loads(self.pinned("configs/phase2.json"))
        self.snapshot = json.loads(self.pinned("results/phase2/snapshot.json"))
        self.cases = {}
        for group in ("pilot", "phase2", "phase3", "phase3_grid", "phase4"):
            path = "data/cases.json" if group == "pilot" else f"data/{group}/cases.json"
            self.cases[group] = json.loads(self.pinned(path))
        self.by_id = {r["id"]: r for group in self.cases.values() for r in group}
        require(len(self.by_id) == 652, "Expected 652 distinct source IDs")
        self.outputs, _, _ = verify_early.plan(original, verify_early.STAGES)
        self.sources = {group: verify_late.Source(original, group) for group in ("phase3", "phase4")}
        for study in (*verify_late.STUDIES, "phase4"):
            parent = "phase4" if study == "phase4" else "phase3"
            source = self.sources[parent]
            for row in source.rows("phase4" if parent == "phase4" else f"phase3/{study}"):
                stem, fields, _, _ = verify_late.expected_output(source, study, row)
                require(stem not in self.outputs, f"Duplicate original output {stem}")
                self.outputs[stem] = fields
        self.batches = defaultdict(set)
        self.control_files = set()
        self.prompts = {}
        self.text_refs = {}
        self.alt_records = defaultdict(list)
        self.make_plan()

    def pinned(self, name):
        raw = (self.original / name).read_bytes()
        require(sha256(raw).hexdigest() == self.pins[name], f"Changed source {name}")
        return raw

    def make_plan(self):
        for stem, row in self.outputs.items():
            run = stem.parts[2] if stem.parts[1] == "phase3" else stem.parts[1]
            batch = self.batches[RUN_BATCH[run]]
            batch.update(stem.with_suffix(ext) for ext in (".png", ".json"))
            if run in CONTROL_RUNS:
                control = stem.parent / "control.png"
                batch.add(control)
                self.control_files.add(control)
            if "text_hash" in row:
                edited = run == "phase2-color"
                prompt = row["alt_prompt"] if edited else self.by_id[row["id"]]["prompt"]
                pair = row["text_hash"], row.get("pooled_hash")
                require(self.text_refs.setdefault(prompt, pair) == pair, f"Conflicting prompt hashes {stem}")
                if edited:
                    self.alt_records[prompt].append(stem.with_suffix(".json"))
        self.scoredir = Path("cache/phase2_scores", self.snapshot["experiment"], self.snapshot["scoring"])
        for case in self.cases["phase2"]:
            self.batches["main"].add(self.scoredir / (case["id"] + ".json"))
        for case in self.cases["phase2"] + self.cases["phase3"]:
            if case["split"] != "test":
                folder = Path("cache/phase3", case["split"], case["id"])
                batch = "dev" if case["split"] == "dev" else "features"
                self.batches[batch].update(folder / f for f in ("step.safetensors", "metadata.json"))
        for arm in ("linear", "point", "conv", "cache"):
            self.batches["features"].update(Path("retrain/results/phase3/train", arm + ext)
                                            for ext in (".safetensors", ".json"))
        self.batches["features"].add(Path("retrain/comparison.json"))
        self.train = {r["prompt"]: r["id"] for r in self.cases["phase3"] if r["split"] == "train"}
        key = self.pinned("configs/base.lock.json") + self.pinned("phase2/encode.py")
        for prompt in [self.cfg["negative"], *self.text_refs, *self.train]:
            path = Path("cache/phase2_text", sha256(key + prompt.encode()).hexdigest() + ".safetensors")
            self.prompts[prompt] = path
            self.batches["edited" if prompt in self.alt_records else "text"].add(path)
        counts = {name: len(items) for name, items in self.batches.items()}
        require(counts == COUNTS, f"Unexpected batch sizes {counts}")
        self.expected = set().union(*self.batches.values())
        require(len(self.expected) == sum(counts.values()) == 15246, "Missing or overlapping batches")
        require(len(self.control_files) == 390 and len(self.outputs) == 6860, "Incorrect render count")
        require(len(self.train) == 48 and len(self.alt_records) == 22 and len(self.text_refs) == 614,
                "Incomplete training, original or edited prompt set")

    def plan(self):
        return dict(files_excluding_records=len(self.expected), batches=COUNTS, controls=len(self.control_files),
                    generated=len(self.outputs), unique_rgb=len({r["image_hash"] for r in self.outputs.values()}),
                    teacher_samples=72, text_files=len(self.prompts), phase2_score_files=len(self.cases["phase2"]))

    def inputs(self):
        raw = (self.original / "data/phase2/captions.deflate").read_bytes()
        require(sha256(zlib.decompress(raw, -15)).hexdigest() ==
                "afe3b30e403dd7f228e2373023abbd60042a6e10ec6874d3652df034d289ebb9", "Caption cache changed")
        expected = json.loads(self.pinned("data/phase4/audit.json"))["images"]

        def inspect(case):
            payload = (self.original / case["image"]).read_bytes()
            require(sha256(payload).hexdigest() == case["sha256"], case["image"])
            with Image.open(BytesIO(payload)) as source:
                image = source.convert("RGB")
            rgb = sha256(f"{image.width}x{image.height}:".encode() + image.tobytes()).hexdigest()
            require(case.get("rgb_sha256", rgb) == rgb, case["id"])
            item = dict(id=case["id"], rgb=rgb)
            for size in (512, 1024):
                crop = ImageOps.fit(image, (size, size), Image.Resampling.LANCZOS)
                item[f"crop{size}"] = sha256(crop.tobytes()).hexdigest()
            return item
        with ThreadPoolExecutor(4) as pool:
            observed = list(pool.map(inspect, self.by_id.values()))
        require(len(expected) == 652, "Wrong source audit size")
        for a, b in zip(observed, expected, strict=True):
            require(a == b, f"Source pixels or crop differ {a['id']}")
        return dict(photos=len(observed), matched_crops=2 * len(observed), caption_cache_verified=True)

    def models(self):
        inventory = json.loads(self.pinned("results/phase4/models.json"))
        actual, counts, size = {}, {}, 0
        for name in ("base", "control", "siglip"):
            items = json.loads(self.pinned(f"configs/{name}.lock.json"))
            counts[name] = len(items)
            for item in items:
                rel = Path("models", name, item["path"])
                file = self.replay / rel
                require(str(rel) in inventory and str(rel) not in actual, rel)
                require(file.is_file() and not file.is_symlink() and file.stat().st_size == item["size"], file)
                actual[str(rel)] = hash_file(file)
                require(actual[str(rel)] == item["sha256"] == inventory[str(rel)], f"Model SHA mismatch {file}")
                size += item["size"]
        require(actual == inventory and len(actual) == 40 and size == 22020885219, "Model inventory mismatch")
        return dict(files=len(actual), bytes=size, by_model=counts, matched_lock_and_models_json=True)

    def paths(self):
        observed = set()
        for directory in ("runs", "cache/phase2_scores", "cache/phase2_text", "cache/phase3"):
            observed.update(files_under(self.replay, directory))
        observed.update(files_under(self.history, "retrain"))
        exact_paths(observed, self.expected, "Local raw outputs")
        for name, expected in self.batches.items():
            base = self.history / "transfer"
            receipt = base / (name + ".json")
            require((base / (name + ".verified")).read_text().strip() ==
                    f"{hash_file(receipt)}  {receipt.name}", f"Unverified receipt {name}")
            info = read(receipt)
            require(info["batch"] == name, f"Wrong receipt {name}")
            exact_paths(set(map(Path, info["files"])), expected, name)
            for rel in expected:
                src = self.history if rel.parts[0] == "retrain" else self.replay
                require((src / rel).stat().st_size == info["files"][str(rel)][0], f"Changed size {rel}")
        return dict(exact_file_set=True, matched_receipts=len(self.batches), matched_sizes=len(observed),
                    runs_png=sum(p.suffix == ".png" for p in observed),
                    runs_json=sum(p.parts[0] == "runs" and p.suffix == ".json" for p in observed),
                    scope="runs/, three experiment caches and retrain/. Excludes records and model files.")

    def controls(self):
        import cv2
        import numpy as np

        cv2.setNumThreads(1)
        groups = defaultdict(list)
        for path in self.control_files:
            groups[path.parts[2]].append(path)

        def compare(item):
            name, paths = item
            case = self.by_id[name]
            payload = (self.original / case["image"]).read_bytes()
            require(sha256(payload).hexdigest() == case["sha256"], case["image"])
            with Image.open(BytesIO(payload)) as im:
                rgb = np.asarray(ImageOps.fit(im.convert("RGB"), (1024, 1024), Image.Resampling.LANCZOS))
            edge = cv2.Canny(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 100, 200)
            expected = Image.fromarray(edge).convert("RGB").tobytes()
            for path in paths:
                with Image.open(self.replay / path) as image:
                    require((image.format, image.mode, image.size) == ("PNG", "RGB", (1024, 1024))
                            and image.tobytes() == expected, f"Control pixels changed {path}")
            return len(paths)
        with ThreadPoolExecutor(4) as pool:
            count = sum(pool.map(compare, sorted(groups.items())))
        return dict(regenerated_sources=len(groups), matched_control_png=count,
                    by_run=dict(Counter(path.parts[1] for path in self.control_files)))

    def text(self, base=False):
        import numpy as np
        from safetensors.numpy import load_file

        def tensors(prompt):
            path = self.replay / self.prompts[prompt]
            data = load_file(str(path))
            require(set(data) == {"tokens", "pooled"}, f"Wrong tensor keys {path}")
            for key, shape in (("tokens", (1, 333, 4096)), ("pooled", (1, 2048))):
                value = data[key]
                require(value.shape == shape and value.dtype == np.dtype("<f2") and np.isfinite(value).all(),
                        f"Bad {key} tensor {path}")
            return data
        negative = self.cfg["negative"]
        # Block concatenates the negative prompt before the positive prompt.
        initial = {key: sha256(val.tobytes()) for key, val in tensors(negative).items()}
        historical = Counter()
        current = Counter()
        for prompt, path in self.prompts.items():
            if prompt == negative or (base and prompt in self.alt_records):
                continue
            data = tensors(prompt)
            actual = []
            for key in ("tokens", "pooled"):
                h = initial[key].copy()
                h.update(data[key].tobytes())
                actual.append(h.hexdigest())
            if prompt in self.text_refs:
                for field, old, got in zip(("tokens", "pooled"), self.text_refs[prompt], actual, strict=True):
                    if old is not None:
                        require(old == got, f"Historical {field} hash changed {path}")
                        historical[field] += 1
            if base:
                continue
            if prompt in self.train:
                name = self.train[prompt]
                row = read(self.replay / "cache/phase3/train" / name / "metadata.json")
                require(row["id"] == name and [row["text_hash"], row["pooled_hash"]] == actual, name)
                current["train_pairs"] += 1
            elif prompt in self.alt_records:
                for rel in self.alt_records[prompt]:
                    row = read(self.replay / rel)
                    require(row["alt_prompt"] == prompt and [row["text_hash"], row["pooled_hash"]] == actual, rel)
                    current["edited_records"] += 1
        require(historical == dict(tokens=592 if base else 614, pooled=592), historical)
        require(base or current == dict(train_pairs=48, edited_records=88), current)
        return dict(tensor_files=641 if base else 663, historical_cfg_hashes=dict(historical),
                    replay_comparisons=dict(current), dtype="float16", negative_included=True,
                    scope="Original records omit 48 training prompt hashes and 22 edited pooled hashes. "
                          "These are cross-checked against replay metadata only in the full text stage.")

    def scores(self):
        root = self.history / "results/phase2"
        snap = read(root / "snapshot.json")
        for field in ("experiment", "manifest", "scoring", "samples", "rows"):
            require(snap[field] == self.snapshot[field], f"Changed score provenance {field}")
        for name in ("blocks.csv", "traces.json"):
            require(hash_file(root / name) == snap[Path(name).stem + "_sha256"], f"Changed replay {name}")
        with (root / "blocks.csv").open(newline="") as stream:
            blocks = list(csv.DictReader(stream))
        traces = read(root / "traces.json")
        require(len(blocks) == 320 and len(traces) == 2880, "Incomplete replay scoring snapshot")
        n = len(self.cfg["arms"])
        for i, (case, block) in enumerate(zip(self.cases["phase2"], blocks, strict=True)):
            name, seed = case["id"], self.cfg["seed_start"] + i
            cache = read(self.replay / self.scoredir / (name + ".json"))
            rows = cache["rows"]
            require(block["id"] == name and rows == traces[i*n:(i+1)*n], f"Score block differs {name}")
            scores_hash = sha256(json.dumps(rows, allow_nan=False).encode()).hexdigest()
            require(block["scores_sha256"] == scores_hash, f"Invalid cached scores {name}")
            source = sha256()
            for arm, row in zip(self.cfg["arms"], rows, strict=True):
                path = Path("runs/phase2", name, str(seed), arm)
                raw = (self.replay / path.with_suffix(".json")).read_bytes()
                source.update(raw)
                require((row["id"], row["seed"], row["arm"]) == (name, seed, arm), path)
                require(row["image_hash"] == self.outputs[path]["image_hash"], f"Changed original RGB {path}")
                require(all(row[k] == v for k, v in json.loads(raw).items()), f"Score vs raw metadata {path}")
            require(source.hexdigest() == cache["source"] == block["json_sha256"], f"Source digest {name}")
        return dict(matched_caches=len(blocks), matched_rows=len(traces), identical_original_rgb_references=True,
                    scope="Replayed cache vs raw JSON, blocks.csv and traces.json. Metrics compared separately.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=Path("."))
    parser.add_argument("--replay", type=Path, default=Path("."))
    parser.add_argument("--history", type=Path, default=Path("reproduction/20261214"))
    parser.add_argument("--stage", nargs="+", choices=(*STAGES, "text-base", "all"), default=["all"])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out and (args.out.exists() or args.out.is_symlink()):
        parser.error(f"Choose a new output path {args.out}")
    stages = STAGES if "all" in args.stage else dict.fromkeys(args.stage)
    checks, errors = {}, {}
    try:
        audit = Audit(args.original, args.replay, args.replay / args.history)
    except Exception as exc:
        errors["setup"] = f"{type(exc).__name__}: {exc}"
    else:
        for stage in stages:
            try:
                checks[stage] = audit.text(base=True) if stage == "text-base" else getattr(audit, stage)()
            except Exception as exc:
                errors[stage] = f"{type(exc).__name__}: {exc}"
    report = dict(status="failed" if errors else "verified", requested=list(stages), checks=checks, errors=errors)
    output = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(output)
    sys.stdout.write(output)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
