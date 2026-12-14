"""Validate and score all eight cells of the development cache-by-grid experiment."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageOps, ImageFont
from phase2.analyze import stats
from phase2.design import load, seed_for, fingerprint, schedule
from phase2.factorial import GRIDS, ROOT, OUT, FORWARD, identity, policy
from scripts.summarize import save

ARMS = ("full", "early", "late", "hold")
METRICS = ("net_f1", "net_512", "siglip", "hf_share", "fine", "middle", "coarse", "f1", "pred_density")
TAIL = Path("results/phase2/tail/rows.csv")


def effects(full, early, late, hold):
    return {"early": ((early - full) + (hold - late)) / 2,
            "late": ((late - full) + (hold - early)) / 2,
            "interaction": (hold - early) - (late - full),
            "hold-full": hold - full,
            "late-early": late - early}


def read_table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def analyze():
    cfg, cases = load()
    dev = [(case["id"], seed_for(cfg, i)) for i, case in enumerate(cases) if case["split"] == "dev"]
    rows = read_table(OUT / "rows.csv")
    refs = {(r["id"], r["arm"]): r for r in read_table(TAIL)}
    expected = [(name, seed, g, a) for name, seed in dev for g in GRIDS for a in ARMS]
    assert len(rows) == len(expected) == 128 and len(refs) == 144
    for r, key in zip(rows, expected, strict=True):
        assert (r["id"], int(r["seed"]), r["grid"], r["arm"]) == key
        assert int(r["n_control"]) == {"full": 6, "hold": 2, "late": 4, "early": 4}[r["arm"]]
        if r["arm"] not in FORWARD:
            orig = refs[r["id"], r["arm"] + ("_split" if r["grid"] == "split" else "")]
            assert orig["image_hash"] == r["image_hash"]
            for metric in METRICS:
                assert abs(float(orig[metric]) - float(r[metric])) < (1e-5 if metric == "siglip" else 1e-12)
    x = np.array([[float(r[m]) for m in METRICS] for r in rows]).reshape(16, 2, 4, -1)
    assert np.isfinite(x).all()
    idx = np.random.default_rng(cfg["bootstrap_seed"]).integers(16, size=(cfg["bootstrap_reps"], 16))
    contrasts = []
    summary = []
    for j, grid in enumerate(GRIDS):
        for i, arm in enumerate(ARMS):
            summary.append(dict(grid=grid, arm=arm, n=16, **dict(zip(METRICS, x[:, j, i].mean(0)))))
    for grid, panel in zip((*GRIDS, "split-default"), (x[:, 0], x[:, 1], x[:, 1]-x[:, 0]), strict=True):
        d = effects(*panel.transpose(1, 0, 2))
        np.testing.assert_allclose(d["early"] + d["late"], d["hold-full"], atol=1e-12)
        for name, delta in d.items():
            low, high = stats(delta, idx)
            for i, metric in enumerate(METRICS):
                contrasts.append(dict(grid=grid, effect=name, metric=metric, n=16, delta=delta[:, i].mean(),
                                      low=low[i], high=high[i], positive=int((delta[:, i] > 0).sum())))
    save(OUT / "summary.csv", summary)
    save(OUT / "contrasts.csv", contrasts)
    print("Matched 64 original arms and scored 64 new images, 16 dev photos.")
    print((OUT / "summary.csv").read_text())


def center_strip(case, samples, anchor):
    # The same square and native 1:1 crop for every image. No post-sharpening.
    sheet = Image.new("RGB", (1480, 674), "#f3f5f3")
    pen = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=18)
    pen.text((10, 9), case["id"] + "    /    " + case["prompt"], fill="#173743", font=font)
    for i, key in enumerate((*ARMS, "full30")):
        x = 10 + i * 294
        image = anchor if key == "full30" else samples["default", key][1]
        pen.text((x, 45), key + ("    /   30 steps" if key == "full30" else "    /   6 steps"), fill="#23665e", font=font)
        sheet.paste(image.resize((284, 284), Image.Resampling.LANCZOS), (x, 71))
        sheet.paste(image.crop((370, 370, 654, 654)), (x, 378))
    sheet.save(OUT / "crop" / (case["id"] + ".png"))


def score():
    import cv2
    import torch
    from torch.nn.functional import normalize
    from transformers import SiglipModel, SiglipProcessor
    from phase2 import tail, run
    from phase2.detail import measure
    from phase2.coarse import reduced
    from scripts.edges import compare, edges
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    cfg, cases = load()
    exp = identity(cfg)
    model = SiglipModel.from_pretrained("models/siglip", local_files_only=True, use_safetensors=True).float().eval()
    processor = SiglipProcessor.from_pretrained("models/siglip", local_files_only=True)
    rows = []
    (OUT / "crop").mkdir(exist_ok=True, parents=True)
    for i, c in enumerate(cases):
        if c["split"] != "dev":
            continue
        seed = seed_for(cfg, i)
        rel = Path(c["id"]) / str(seed)
        def read_pair(folder, filename, experiment, arm):
            p = folder / rel / filename
            r = json.loads(p.with_suffix(".json").read_bytes())
            assert r["experiment"] == experiment and (r["id"], r["seed"], r["arm"]) == (c["id"], seed, arm)
            with Image.open(p.with_suffix(".png")) as source:
                im = source.convert("RGB")
            assert im.size == (1024, 1024) and sha256(im.tobytes()).hexdigest() == r["image_hash"]
            return r, im
        samples = {}
        for g in GRIDS:
            for a in ARMS:
                if a in FORWARD:
                    r, im = read_pair(ROOT, g + "_" + a, exp, a)
                    assert r["grid"] == g and (r["computed_dit"], r["computed_control"]) == (6, 4)
                    spec = policy(r["sigmas"], a, cfg["control"])
                else:
                    folder, version = (run.ROOT, fingerprint(cfg)) if g == "default" else (tail.ROOT, tail.identity(cfg))
                    r, im = read_pair(folder, a, version, a)
                    spec = schedule(r["sigmas"], a, cfg["control"])
                assert all(r[k] == v for k, v in spec.items())
                samples[g, a] = (r, im)
            for a, ref in (("late", "full"), ("early", "hold")):
                assert samples[g, a][0]["update_norms"][:4] == samples[g, ref][0]["update_norms"][:4]
            assert len({tuple(samples[g, a][0]["sigmas"]) for a in ARMS}) == 1
        anchor, ref_image = read_pair(tail.ROOT, "full30", tail.identity(cfg), "full30")
        for k in ("noise_hash", "condition_hash", "text_hash", "pooled_hash"):
            assert all(r[k] == anchor[k] for r, _ in samples.values())
        assert sha256(Path(c["image"]).read_bytes()).hexdigest() == c["sha256"]
        with Image.open(c["image"]) as source:
            original = np.asarray(ImageOps.fit(source.convert("RGB"), (1024, 1024), Image.Resampling.LANCZOS))
        ref, small = edges(original), reduced(original, 512)
        inputs = processor(text=[c["prompt"].lower()], images=[im for _, im in samples.values()],
                           padding="max_length", truncation=True, max_length=64, return_tensors="pt")
        with torch.inference_mode():
            res = model(**inputs)
            similarity = (normalize(res.image_embeds, dim=-1) @ normalize(res.text_embeds, dim=-1).T).numpy()[:, 0]
        for ((grid, arm), (r, im)), s in zip(samples.items(), similarity, strict=True):
            rgb = np.asarray(im)
            m = compare(ref, edges(rgb), 2)
            assert m["excess_f1"] == r["excess_f1"]
            rows.append(dict(id=c["id"], seed=seed, grid=grid, arm=arm, image_hash=r["image_hash"],
                             n_control=r["n_control"], net_f1=m["excess_f1"], siglip=float(s), f1=m["f1"],
                             net_512=compare(small, reduced(rgb, 512), 1)["excess_f1"],
                             pred_density=m["pred_density"], **measure(rgb)))
        center_strip(c, samples, ref_image)
        print(i + 1, c["id"], flush=True)
    save(OUT / "rows.csv", rows)
    (OUT / "verification.json").write_text(json.dumps(dict(experiment=exp, main=fingerprint(cfg),
        tail=tail.identity(cfg), photos=len(rows)//8, new=len(rows)//2, paired=len(rows)//2,
        score_script=sha256(Path(__file__).read_bytes()).hexdigest(),
        rows_sha256=sha256((OUT/"rows.csv").read_bytes()).hexdigest()), indent=2) + "\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--analyze-only", action="store_true")
    if not parser.parse_args().analyze_only:
        score()
    analyze()
