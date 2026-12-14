"""Read-only audit. Re-score PNGs in singleton SigLIP batches and re-extract edges from RGB."""
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from phase3.score import inputs, edges, reduced, compare, measure
from phase4.design import RUNS, OUT, arms, jobs
from phase4.score import model_cpu

# Cover four- and five-arm groups on each side of the manifest, taking both seeds.
INDICES = [0,1,64,65,128,129,196,197]


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    processor, model = model_cpu()
    errors = {}
    checked = 0
    for pos,(case,seed) in enumerate(jobs()):
        if pos//2 not in INDICES:
            continue
        rows,images,ref=inputs(RUNS/case["id"]/str(seed),case,seed,arms(case))
        cached=json.loads((OUT/"scores"/f'{case["id"]}_{seed}.json').read_bytes())["rows"]
        for row,image,old in zip(rows,images,cached,strict=True):
            for key,value in row.items():
                if old[key]!=value:
                    raise ValueError(f"Source mismatch {key}")
            batch=processor(text=[case["prompt"].lower()],images=[image],padding="max_length",
                            truncation=True,max_length=64,return_tensors="pt")
            features=model(**batch)
            x=features.image_embeds.double()[0]
            t=features.text_embeds.double()[0]
            similarity=(x@t)/(x.norm()*t.norm())
            rgb=np.asarray(image)
            f=compare(edges(ref),edges(rgb),radius=2)
            h=compare(reduced(ref,512),reduced(rgb,512),radius=1)
            got=dict(siglip=similarity.item(),net_512=h["excess_f1"],net_f1=f["excess_f1"],
                     f1=f["f1"],pred_density=f["pred_density"],**measure(rgb))
            for key,value in got.items():
                diff=abs(value-old[key])
                if not np.isfinite(diff) or diff>(2e-6 if key=="siglip" else 1e-12):
                    raise ValueError(f"{row['id']} {key} error {diff}")
                errors[key]=max(errors.get(key,0.),diff)
            checked+=1
    assert checked==72
    report=dict(photo_indices=INDICES,groups=len(INDICES)*2,images=checked,max_absolute_error=errors,
                siglip_batch=1,cosine_dtype="float64",tolerance=dict(siglip=2e-6,other=1e-12))
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__": main()
