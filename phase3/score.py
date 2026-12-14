"""Score paired Phase 3 RGB outputs on CPU and export one comparison sheet per seed."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import textwrap

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import torch
from torch.nn.functional import normalize
from transformers import SiglipModel, SiglipProcessor

from phase2.coarse import reduced
from phase2.design import load, seed_for
from phase2.detail import measure, write_table
from phase3.data import jobs
from scripts.edges import compare, edges

HASHES = ("noise_hash", "condition_hash", "text_hash", "pooled_hash")
FIELDS = ("id", "seed", "arm", "image_hash", *HASHES, "n_dit", "n_control")


def evaluation_jobs(split, replicas):
    if split not in ("dev", "val", "test") or type(replicas) is not int or replicas < 1:
        raise ValueError("Expected dev, val or test and a positive integer replica count")
    if split == "dev":
        cfg, cases = load()
        return [(c, seed_for(cfg, i)) for i, c in enumerate(cases) if c["split"] == "dev"]
    return list(jobs(split, replicas))


def inputs(folder, case, seed, arms):
    rows, images = [], []
    for arm in arms:
        path = folder / (arm + ".json")
        meta = json.loads(path.read_bytes())
        if (meta["id"], meta["seed"], meta["arm"]) != (case["id"], seed, arm):
            raise ValueError(f"Unexpected image/seed/arm in {path}")
        if any(not meta[k] or (rows and meta[k] != rows[0][k]) for k in HASHES):
            raise ValueError(f"Unpaired inputs in {path}")
        with Image.open(folder / (arm + ".png")) as file:
            image = file.convert("RGB")
        if image.size != (1024, 1024) or sha256(image.tobytes()).hexdigest() != meta["image_hash"]:
            raise ValueError(f"Invalid image size or RGB hash at {path}")
        images.append(image)
        rows.append({k: meta[k] for k in FIELDS})
    payload = Path(case["image"]).read_bytes()
    if sha256(payload).hexdigest() != case["sha256"]:
        raise ValueError(f"Wrong reference for {case['id']}")
    with Image.open(BytesIO(payload)) as im:
        ref = np.asarray(ImageOps.fit(im.convert("RGB"), (1024, 1024), Image.Resampling.LANCZOS))
    return rows, images, ref


def sheet(path, case, seed, control, images, rows):
    count = len(rows) + 1
    cols = min(5, count)
    lines = textwrap.wrap(f"{case['id']}   seed {seed}   {case['prompt']}", width=cols * 28)
    top = 16 + 24 * len(lines)
    canvas = Image.new("RGB", (310 * cols + 14, top + 360 * ((count + cols - 1) // cols)), "#faf9f5")
    draw = ImageDraw.Draw(canvas)
    title, label = ImageFont.load_default(size=17), ImageFont.load_default(size=14)
    for i, line in enumerate(lines):
        draw.text((12, 8 + 24 * i), line, font=title, fill="#13364b")
    for j, im in enumerate([Image.fromarray(control), *images]):
        x, y = 12 + 310 * (j % cols), top + 360 * (j // cols)
        canvas.paste(im.resize((300, 300), Image.Resampling.LANCZOS), (x, y + 24))
        arm = rows[j - 1]["arm"] if j else "Canny"
        draw.text((x, y), arm, font=title, fill="#163646")
        if j:
            metrics = "net {net_f1:.3f}   512 {net_512:.3f}   text {siglip:.3f}".format(**rows[j - 1])
            draw.text((x, y + 330), metrics, font=label, fill="#27675e")
    canvas.save(path, quality=91)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    plan = json.loads(parser.parse_args().plan.read_bytes())
    name, arms = plan["name"], plan["arms"]
    if not arms or len(set(arms)) != len(arms):
        raise ValueError("Plan needs a nonempty list of unique arms")
    todo = evaluation_jobs(plan["split"], plan["replicas"])
    root, out = Path("runs/phase3") / name, Path("results/phase3") / name
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    processor = SiglipProcessor.from_pretrained("models/siglip", local_files_only=True)
    model = SiglipModel.from_pretrained("models/siglip", local_files_only=True,
                                        use_safetensors=True).cpu().float().eval()
    results = []
    for i, (case, seed) in enumerate(todo, 1):
        rows, images, source = inputs(root / case["id"] / str(seed), case, seed, arms)
        ref, small = edges(source), reduced(source, 512)
        batch = processor(text=[case["prompt"].lower()], images=images, padding="max_length",
                          truncation=True, max_length=64, return_tensors="pt")
        result = model(**batch)
        sim = normalize(result.image_embeds, dim=-1) @ normalize(result.text_embeds, dim=-1).T
        if not torch.isfinite(sim).all():
            raise ValueError(f"Nonfinite SigLIP result for {case['id']} seed {seed}")
        for row, image, score in zip(rows, images, sim[:, 0].tolist(), strict=True):
            rgb = np.asarray(image)
            large = compare(ref, edges(rgb), 2)
            half = compare(small, reduced(rgb, 512), 1)
            row.update(split=case["split"], net_f1=large["excess_f1"], net_512=half["excess_f1"],
                       siglip=score, f1=large["f1"], pred_density=large["pred_density"], **measure(rgb))
        sheet(out / "sheets" / f"{case['id']}_{seed}.jpg", case, seed, ref, images, rows)
        results.extend(rows)
        print(f"Scored {i}/{len(todo)} {case['id']} {seed}", flush=True)
    write_table(out / "rows.csv.tmp", results)
    (out / "rows.csv.tmp").replace(out / "rows.csv")


if __name__ == "__main__":
    main()
