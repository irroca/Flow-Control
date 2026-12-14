"""Validate precomputed prompts in a direct, non-cached reference pipeline on CUDA."""
from pathlib import Path
import json
import torch
from phase2.design import load,seed_for
from phase2.encode import read
from scripts.generate import load_pipe,run_one,preprocess
import hashlib

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    cfg,cases=load()
    pipe=load_pipe()
    c=cases[0]
    seed=seed_for(cfg,0)
    a,na,b,nb=pipe.encode_prompt(prompt=c['prompt'],prompt_2=None,prompt_3=None,negative_prompt=cfg['negative'],
                                device=torch.device('cuda'),do_classifier_free_guidance=True)
    assert all(torch.equal(x,y) for x,y in zip((a,b,na,nb),(*read(c['prompt']),*read(cfg['negative'])),strict=True))
    im=run_one(pipe,cfg,c,seed,dict(n=6),preprocess(c,cfg),stock=True)
    row=json.loads((Path('runs/phase2')/c['id']/str(seed)/'full.json').read_bytes())
    actual=hashlib.sha256(im.tobytes()).hexdigest()
    assert actual==row['image_hash']
    out=dict(id=c['id'],seed=seed,prompt_tensors_equal=4,stock_rgb_sha256=actual,cached_rgb_sha256=row['image_hash'])
    (Path('results/phase2')/'stock.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)

if __name__=='__main__':
    main()
