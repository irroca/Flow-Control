"""Average seeds within reference images. Bootstrap paired image-level differences."""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
import numpy as np

METRICS = ('f1','excess_f1','precision','recall','siglip','margin','shift_f1','pred_density',
           'target_density','seconds','denoise_s','peak_gib','path_ratio')
CONTRASTS = {
    **{arm+'-base4': {arm:1,'base4':-1}
       for arm in ('front5','front6','spread6','back6','front7','off8','base6','off6')},
    **{'front6-'+arm: {'front6':1,arm:-1}
       for arm in ('base6','off6','back6','spread6','early4')},
    'split4-base4': {'split4':1, 'base4':-1},
    'base4-base30': {'base4':1,'base30':-1},
    'base8-base30': {'base8':1,'base30':-1},
    'split4-base30': {'split4':1,'base30':-1},
    'flat4-base4': {'flat4':1,'base4':-1},
    'early4-base4': {'early4':1,'base4':-1},
    'late4-base4': {'late4':1,'base4':-1},
    'skip8-base8': {'skip8':1,'base8':-1},
    'base30-off30': {'base30':1,'off30':-1},
    'base4-off4': {'base4':1,'off4':-1},
    'offsplit4-off4': {'offsplit4':1,'off4':-1},
    'control_gain_4_vs_30': {'base4':1,'off4':-1,'base30':-1,'off30':1},
    'control_gain_split_vs_4': {'split4':1,'offsplit4':-1,'base4':-1,'off4':1}
}


def save(file, rows):
    if not rows:
        if file.exists():
            file.unlink()
        return
    with file.open('w',newline='') as f:
        w = csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize(rows,out):
    grouped = defaultdict(list)
    by_pair = defaultdict(dict)
    for row in rows:
        key = row['split'],row['id'],row['seed']
        if row['arm'] in by_pair[key]:
            raise ValueError(f'Duplicate {key} {row["arm"]}')
        by_pair[key][row['arm']] = row
        grouped[row['split'],row['arm']].append(row)
    summary, contrasts, per_case = [], [], []
    for (split,arm), block in grouped.items():
        names = sorted(set(b['id'] for b in block))
        macro = []
        for name in names:
            sub = [r for r in block if r['id']==name]
            fields = {k:float(np.mean([r[k] for r in sub])) for k in METRICS}
            macro.append(fields)
            per_case.append(dict(split=split,id=name,arm=arm,n=len(sub),**fields))
        summary.append(dict(split=split,arm=arm,images=len(names),n=len(block),
                    **{k:float(np.mean([v[k] for v in macro])) for k in METRICS},
                    median_s=float(np.median([r['seconds'] for r in block])),
                    p90_s=float(np.percentile([r['seconds'] for r in block],90)),
                    peak_max=float(max(r['peak_gib'] for r in block)),
                    n_dit=block[0]['n_dit'],n_control=block[0]['n_control']))
    for split in sorted({r['split'] for r in rows}):
        for contrast,coeff in CONTRASTS.items():
            vals = defaultdict(list)
            for (group,name,seed),pair in by_pair.items():
                if group != split or not coeff.keys() <= pair.keys():
                    continue
                vals[name].append([sum(pair[a][k]*w for a,w in coeff.items()) for k in METRICS])
            if not vals:
                continue
            diffs = np.array([np.mean(vals[k],axis=0) for k in sorted(vals)])
            indices = np.random.default_rng(971).integers(0,len(vals),size=(10000,len(vals)))
            lo,hi = np.percentile(diffs[indices].mean(axis=1),[2.5,97.5],axis=0)
            for i,m in enumerate(METRICS):
                contrasts.append(dict(split=split,contrast=contrast,metric=m,images=len(vals),
                    pairs=sum(map(len,vals.values())),delta=diffs[:,i].mean(),low=lo[i],high=hi[i],
                    positive=int((diffs[:,i]>0).sum())))
    save(out/'summary.csv',summary)
    save(out/'contrasts.csv',contrasts)
    save(out/'per_image.csv',per_case)
    for row in summary:
        print('{split:4s} {arm:10s} {images:2d} inputs   F1 {f1:.4f}   excess {excess_f1:.4f}   '
              'SigLIP {siglip:.4f}   median {median_s:.3f}s'.format(**row))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('results/pilot'))
    dest = parser.parse_args().out
    summarize(json.loads((dest/'traces.json').read_text()),dest)
