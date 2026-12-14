"""Score completed generation groups. Use python -m phase4.score --watch to wait for all 400."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import textwrap
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.nn.functional import normalize
from transformers import SiglipModel, SiglipProcessor

from phase3.score import HASHES, FIELDS, inputs, reduced, edges, compare, measure, write_table
from phase4.design import BASE, CALLS

OUT = Path("results/phase4")
RUN = Path("runs/phase4")
METRICS = ("net_f1", "net_512", "siglip", "f1", "pred_density", "hf_share", "fine", "middle", "coarse")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def scoring_key():
    paths = [Path(__file__), Path("phase4/design.py"), Path("phase3/score.py"), Path("phase2/coarse.py"),
             Path("phase2/detail.py"), Path("scripts/edges.py"), Path("configs/siglip.lock.json")]
    return sha256("".join(map(digest, paths)).encode()).hexdigest()


def validate_plan(plan):
    ids = Counter(c["id"] for c, _, _ in plan)
    if (len(ids) != 200 or set(ids.values()) != {2} or
            len({(c["id"], seed) for c, seed, _ in plan}) != 400 or
            sum(len(a) for _, _, a in plan) != 1700):
        raise ValueError("Expected 200 distinct test images, two seeds each, 1700 outputs")
    seen = {}
    for c, _, arms in plan:
        expected = tuple(BASE) + (("full30",) if c["ref30"] else ())
        if c["split"] != "test" or tuple(arms) != expected or seen.setdefault(c["id"], c) != c:
            raise ValueError(f'Unexpected split, arms or changed case for {c["id"]}')


def sheet(path, case, seed, control, images, rows):
    """The Phase 3 caption and cells, all on one row, including full30 when scheduled."""
    cols = len(rows)+1
    lines = textwrap.wrap(f"{case['id']}   seed {seed}   {case['prompt']}", width=cols*28)
    top = 16 + 24*len(lines)
    canvas = Image.new("RGB", (310*cols+14, top+360), "#faf9f5")
    draw = ImageDraw.Draw(canvas)
    title, label = ImageFont.load_default(size=17), ImageFont.load_default(size=14)
    for i, line in enumerate(lines):
        draw.text((12, 8+24*i), line, font=title, fill="#13364b")
    for j, im in enumerate([Image.fromarray(control), *images]):
        x = 12+310*j
        canvas.paste(im.resize((300,300), Image.Resampling.LANCZOS), (x, canvas.height-336))
        draw.text((x,top), rows[j-1]["arm"] if j else "Canny", font=title, fill="#163646")
        if j:
            text = "net {net_f1:.3f}   512 {net_512:.3f}   text {siglip:.3f}".format(**rows[j-1])
            draw.text((x,top+330), text, font=label, fill="#27675e")
    tmp = path.with_suffix(".jpg.tmp")
    canvas.save(tmp, format="JPEG", quality=91)
    tmp.replace(path)


def model_cpu():
    processor = SiglipProcessor.from_pretrained("models/siglip", local_files_only=True)
    model = SiglipModel.from_pretrained("models/siglip", local_files_only=True, use_safetensors=True)
    return processor, model.cpu().float().eval()


@torch.inference_mode()
def score_group(case, rows, images, source, processor, model):
    ref, small = edges(source), reduced(source,512)
    batch = processor(text=[case["prompt"].lower()], images=images, padding="max_length",
                      truncation=True, max_length=64, return_tensors="pt")
    result = model(**batch)
    sim = normalize(result.image_embeds,dim=-1) @ normalize(result.text_embeds,dim=-1).T
    if sim.shape != (len(rows),1) or not torch.isfinite(sim).all():
        raise ValueError(f'Bad SigLIP scores for {case["id"]}')
    for row,image,score in zip(rows,images,sim[:,0].tolist(),strict=True):
        rgb = np.asarray(image)
        large = compare(ref,edges(rgb),2)
        half = compare(small,reduced(rgb,512),1)
        row.update(split=case["split"], net_f1=large["excess_f1"], net_512=half["excess_f1"],
                   siglip=score, f1=large["f1"], pred_density=large["pred_density"], **measure(rgb))
    return ref


def validate_rows(rows, trace, arms):
    if [r["arm"] for r in rows] != list(arms):
        raise ValueError("Incomplete or reordered score block")
    for r in rows:
        info = trace["arms"][r["arm"]]
        if (any(r[k]!=trace[k] for k in ("id","seed",*HASHES)) or r["image_hash"]!=info["rgb"] or
                [r["n_dit"],r["n_control"],int(r["arm"]=="move_conv")]!=info["calls"] or
                info["calls"]!=CALLS[r["arm"]] or
                r["split"]!="test" or set(r)!={*FIELDS,"split",*METRICS} or
                not all(np.isfinite(r[k]) for k in METRICS)):
            raise ValueError(f'Inconsistent trace or score for {r["id"]}/{r["seed"]}/{r["arm"]}')


def row_hash(rows):
    return sha256(json.dumps(rows,sort_keys=True,allow_nan=False).encode()).hexdigest()


def process(job, key, models):
    """A missing trace is pending. A published trace must describe a complete valid group."""
    case, seed, arms = job
    stem = f"{case['id']}_{seed}"
    marker = OUT/"trace"/(stem+".json")
    if not marker.is_file():
        return None
    raw = marker.read_bytes()
    trace = json.loads(raw)
    if (trace["id"]!=case["id"] or trace["seed"]!=seed or not trace["lock"] or
            set(trace["arms"])!=set(arms)):
        raise ValueError(f"Unexpected trace {marker}")
    folder = RUN/case["id"]/str(seed)
    for a in arms:
        if digest(folder/(a+".json")) != trace["arms"][a]["metadata"]:
            raise ValueError(f"Changed metadata for {stem}/{a}")
    source = dict(trace=sha256(raw).hexdigest(), scoring=key,
                  case=sha256(json.dumps(case,sort_keys=True).encode()).hexdigest(),
                  png={a:digest(folder/(a+".png")) for a in arms})
    dest = OUT/"scores"/(stem+".json")
    image = OUT/"sheets"/(stem+".jpg")
    if dest.is_file() and image.is_file():
        try:
            cached = json.loads(dest.read_bytes())
            if (cached["source"]==source and cached["sheet"]==digest(image)
                    and cached["rows_sha256"]==row_hash(cached["rows"])):
                validate_rows(cached["rows"],trace,arms)
                return cached["rows"], source["trace"], trace["lock"]
        except (ValueError, KeyError, TypeError):
            pass  # An interrupted or malformed cache is safely rebuilt from the committed group.
    rows, images, ref = inputs(folder,case,seed,arms)
    if not models:
        models.extend(model_cpu())
    control = score_group(case, rows, images, ref, *models)
    validate_rows(rows,trace,arms)
    if marker.read_bytes()!=raw:
        raise ValueError(f"Trace changed during scoring: {stem}")
    sheet(image,case,seed,control,images,rows)
    payload = dict(source=source, sheet=digest(image), rows=rows, rows_sha256=row_hash(rows))
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload,allow_nan=False)+"\n")
    tmp.replace(dest)
    return rows, source["trace"], trace["lock"]


def run(plan, watch=False, poll=5):
    validate_plan(plan)
    for folder in ("scores","sheets"):
        (OUT/folder).mkdir(exist_ok=True,parents=True)
    key = scoring_key()
    pending, done, models = set(range(len(plan))), {}, []
    while pending:
        for i in sorted(pending):
            group = process(plan[i],key,models)
            if group is None:
                continue
            done[i] = group
            pending.remove(i)
            print(f"Verified {len(done)}/{len(plan)}  {plan[i][0]['id']}  {plan[i][1]}",flush=True)
        if pending:
            if not watch:
                print(f"{len(pending)} groups pending. No aggregate written.")
                return False
            time.sleep(poll)
    rows = []
    for i,(case,seed,arms) in enumerate(plan):
        block, expected, lock = done[i]
        path = OUT/"trace"/f"{case['id']}_{seed}.json"
        if lock!=done[0][2] or digest(path)!=expected:
            raise ValueError(f"Mixed experiments or changed trace at {path}")
        rows.extend(block)
    if len(rows)!=1700 or len({(r["id"],r["seed"],r["arm"]) for r in rows})!=1700 or scoring_key()!=key:
        raise ValueError("Invalid complete panel or changed score implementation")
    tmp = OUT/"rows.csv.tmp"
    write_table(tmp,rows)
    tmp.replace(OUT/"rows.csv")
    print("Verified and wrote 1700 scores.")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--watch",action="store_true",help="Keep scanning until all committed groups pass")
    args = ap.parse_args()
    from phase4.design import jobs, arms
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    run([(case,seed,tuple(arms(case))) for case,seed in jobs()],watch=args.watch)


if __name__=="__main__":
    main()
