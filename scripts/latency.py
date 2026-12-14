"""Single-device, same-input latency cross-check. Record concurrent GPU processes around each call."""
import csv
import json
from pathlib import Path
import os
import subprocess
import time

import torch
from scripts import generate
from scripts.budget import strengths


def gpu_clients():
    device=os.environ['CUDA_VISIBLE_DEVICES']
    assert device.isdigit()
    raw=subprocess.check_output(['nvidia-smi','-i',device,'--query-compute-apps=used_gpu_memory',
                                  '--format=csv,noheader,nounits'],text=True)
    return len([x for x in raw.splitlines() if x.strip()])


if __name__ == '__main__':
    if gpu_clients():
        raise SystemExit('Select an idle GPU for the isolated timing check.')
    generate.strengths = strengths
    c=json.loads(Path('data/cases.json').read_text())[2]
    cfg=json.loads(Path('configs/pilot.json').read_text())
    alt=json.loads(Path('configs/budget.json').read_text())
    arms={**cfg['arms'],**alt['arms']}
    pipe=generate.load_pipe()
    ctrl=generate.preprocess(c,cfg)
    def one(arm):
        return generate.run_one(pipe,cfg,c,317,arms[arm],ctrl)[1]
    one('base8')
    one('base4')
    order=['base4','front6','base8','skip8','early4','base30']
    out=Path('results/latency.csv')
    with out.open('w',newline='') as f:
        keys=['round','arm','clients_before','clients_after','gpu','seconds','denoise_s','peak_gib','n_dit','n_control','image_hash']
        writer=csv.DictWriter(f,keys,extrasaction='ignore')
        writer.writeheader()
        for i in range(3):
            for arm in order:
                before=gpu_clients()
                if before!=1:
                    raise SystemExit('Other compute process detected. Timing stopped.')
                stats=one(arm)
                after=gpu_clients()
                stats.update(round=i+1,arm=arm,clients_before=before,clients_after=after,
                             gpu=os.environ['CUDA_VISIBLE_DEVICES'])
                writer.writerow(stats)
                f.flush()
                print(i+1,arm,stats['seconds'],before,after,flush=True)
            order=order[2:]+order[:2]
