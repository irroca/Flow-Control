"""Isolated comparison of the new policies, batch 1 with cached conditioning and no shared steps."""
import argparse
from pathlib import Path
import os
import csv
import random
import torch
from phase2.design import load,seed_for
from phase2.run import Block,model
from scripts.latency import gpu_clients

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--shared',action='store_true',help='log co-tenants, do not claim exclusive timing')
    args=ap.parse_args()
    if not args.shared and gpu_clients():
        raise SystemExit('Select an idle GPU')
    cfg,cases=load()
    torch.set_num_threads(2)
    block=Block(model(),cfg,cases[0],seed_for(cfg,0))
    arms=['off','front','back_eq','spread','hold','full']
    def run(arm):
        block.tensors.clear()
        image,row=block.infer(arm)
        if row['computed_dit']!=6 or row['computed_control']!=row['n_control'] or row['diagnostic_dit']:
            raise ValueError('Unexpected number of forwards')
        return row
    for arm in ['full','hold','front']:
        run(arm)
    rng=random.Random(3578)
    dest=Path('results/phase2')/('timing_shared.csv' if args.shared else 'timing.csv')
    with dest.open('x',newline='') as f:
        keys='round arm clients_before clients_after gpu seconds peak_gib computed_dit computed_control image_hash'.split()
        writer=csv.DictWriter(f,keys,extrasaction='ignore')
        writer.writeheader()
        for round_no in range(1,8):
            rng.shuffle(arms)
            for arm in arms:
                before=gpu_clients()
                if not args.shared and before!=1: raise SystemExit('Unexpected compute client')
                r=run(arm)
                after=gpu_clients()
                writer.writerow(dict(r,round=round_no,clients_before=before,clients_after=after))
                f.flush()
                print(round_no,arm,r['seconds'],before,after,flush=True)
                if not args.shared and after!=1: raise SystemExit('Unexpected compute client')
if __name__=='__main__':
    main()
