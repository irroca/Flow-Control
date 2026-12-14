"""Repeated-arm checks and threshold sensitivity. Always retain the original conditioning map."""
import csv
import json
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
from scripts.edges import compare
from scripts.summarize import save


def checks():
    cv2.setNumThreads(1)
    outputs = Path('results')
    roots = ['pilot','budget']
    linked = []
    stats = []
    for name in roots:
        labels = json.loads(Path('configs',name+'.json').read_text())['arms']
        rows = json.loads((outputs/name/'traces.json').read_text())
        assert len(rows) == 24*len(labels)
        pairs = {(r['id'],r['seed'],r['arm']):r for r in rows}
        linked.append(pairs)
        for (case,seed,arm),r in pairs.items():
            if r['split'] != 'test':
                continue
            path = Path('runs',name,case,str(seed))
            ref = cv2.imread(str(path/'control.png'),cv2.IMREAD_GRAYSCALE)
            gray = cv2.cvtColor(cv2.imread(str(path/(arm+'.png'))),cv2.COLOR_BGR2GRAY)
            for low,high,radius in [(100,200,1),(100,200,2),(100,200,4),(50,100,2)]:
                pred = cv2.Canny(gray,low,high)
                values = compare(ref,pred,radius)
                if low == 100 and radius == 2:
                    assert abs(values['f1'] - r['f1']) < 1e-9
                stats.append(dict(run=name,id=case,seed=seed,arm=arm,low=low,high=high,
                                  radius=radius,**values))
    paired=[]
    for key in sorted(linked[0].keys() & linked[1].keys()):
        a,b = [l[key] for l in linked]
        assert a['condition_hash']==b['condition_hash'] and a['noise_hash']==b['noise_hash']
        paired.append(dict(id=key[0],seed=key[1],arm=key[2],same_pixels=int(a['image_hash']==b['image_hash']),
                           f1_change=b['f1']-a['f1'],seconds1=a['seconds'],seconds2=b['seconds']))
    assert len(paired)==48
    print('Identical reruns',sum(x['same_pixels'] for x in paired),'/',len(paired))
    save(outputs/'repeat.csv',paired)
    save(outputs/'sensitivity_rows.csv',stats)
    groups=defaultdict(list)
    for s in stats:
        groups[(s['run'],s['arm'],s['low'],s['high'],s['radius'])].append(s)
    table=[]
    for (run,arm,low,high,radius),g in groups.items():
        assert len(g)==16
        table.append(dict(run=run,arm=arm,low=low,high=high,radius=radius,
                          **{k:np.mean([s[k] for s in g]) for k in ('f1','excess_f1','precision','recall')}))
    save(outputs/'sensitivity.csv',table)


if __name__=='__main__':
    checks()
