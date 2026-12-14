"""Matched rounds only. No proportional conversion between model calls and latency."""
import csv
from pathlib import Path
import numpy as np
from scripts.summarize import save

OUT=Path('results/phase2')
def main():
    hashes={r['arm']:r['image_hash'] for r in csv.DictReader((OUT/'rows.csv').open()) if r['seed']=='61453'}
    for name in ['timing','timing_shared']:
        path=OUT/(name+'.csv')
        if not path.exists(): continue
        rows=list(csv.DictReader(path.open()))
        rounds={}
        for r in rows:
            key=int(r['round'])
            group=rounds.setdefault(key,{})
            assert r['arm'] not in group
            assert hashes[r['arm']]==r['image_hash']
            group[r['arm']]=r
        arms=['off','front','back_eq','spread','hold','full']
        blocks=[g for g in rounds.values() if set(g)==set(arms)]
        if len(blocks)<7:
            print('Incomplete measurement, retained as diagnostic only',name,len(blocks))
            continue
        assert len(blocks)==7 and len(rows)==42
        clients=[int(r[k]) for r in rows for k in ('clients_before','clients_after')]
        if name=='timing' and set(clients)!={1}: raise ValueError('Invalid solo claim')
        times={a:np.array([float(g[a]['seconds']) for g in blocks]) for a in arms}
        report=[]
        for a,x in times.items():
            y=times['full']
            report.append(dict(arm=a,n=len(blocks),median=np.median(x),min=x.min(),max=x.max(),
                          p90=np.percentile(x,90),median_paired_saving=np.median(1-x/y),faster=int((x<y).sum()),
                          clients_min=min(clients),clients_max=max(clients),
                          peak_gib=max(float(g[a]['peak_gib']) for g in blocks)))
        save(OUT/(name+'_summary.csv'),report)
        print((OUT/(name+'_summary.csv')).read_text())

if __name__=='__main__':
    main()
