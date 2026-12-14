"""Single GPU randomized complete blocks. Keep timed region identical to the pilot."""
import csv
import json
import os
import random
from pathlib import Path
import torch
from scripts import generate
from scripts.budget import strengths
from scripts.latency import gpu_clients

def main():
    if gpu_clients():
        raise SystemExit('GPU not idle')
    generate.strengths = strengths
    torch.set_num_threads(2)
    cfg = json.loads(Path('configs/budget.json').read_text())
    case = next(c for c in json.loads(Path('data/cases.json').read_text()) if c['id']=='dog')
    arms = {**json.loads(Path('configs/pilot.json').read_text())['arms'], **cfg['arms']}
    pipe = generate.load_pipe()
    control = generate.preprocess(case,cfg)
    def one(arm):
        return generate.run_one(pipe,cfg,case,317,arms[arm],control)[1]
    for arm in ('base6','front6','off6'):
        one(arm)
    dest = Path('results/phase2')
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/'latency.csv').open('x',newline='') as f:
        keys='round arm clients_before clients_after gpu seconds denoise_s peak_gib n_dit n_control image_hash'.split()
        writer = csv.DictWriter(f,keys,extrasaction='ignore')
        writer.writeheader()
        rng = random.Random(865)
        for i in range(7):
            order = ['base4','front6','back6','base6','off6','base30']
            rng.shuffle(order)
            for arm in order:
                before=gpu_clients()
                if before!=1:
                    raise SystemExit('Other compute process detected')
                stats=one(arm)
                after=gpu_clients()
                stats.update(round=i+1,arm=arm,clients_before=before,clients_after=after,
                             gpu=os.environ['CUDA_VISIBLE_DEVICES'])
                writer.writerow(stats)
                f.flush()
                print(i+1,arm,stats['seconds'],before,after,flush=True)
                if after!=1:
                    raise SystemExit('Other compute process detected')

if __name__ == '__main__':
    main()
