"""Paired, image-level analysis. Never treat repeated measures as independent images."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from scripts.summarize import save
from phase2.design import load,seed_for,fingerprint,schedule
from scripts.grids import default_grid

OUT=Path('results/phase2')
PAIRS=[('front',b) for b in ('back_eq','back','mid_eq','mid','spread','off','full')]+[
       ('mid','mid_eq'),('back','back_eq'),('mid','back'),('mid_eq','back_eq'),
       ('full','off'),('hold','spread'),('hold','front'),('hold','full'),('hold','off'),
       ('spread','off'),('back','off'),('back_eq','off'),('mid_eq','off'),('mid','off')]
CORE=['net_f1','siglip','f1','precision','recall','shift_f1','pred_density','path_ratio',
      'net_px1','net_px4','net_weak','f1_px1','f1_px4','f1_weak']
PRIMARY='front-back_eq'

def stats(diffs,indices):
    samples=np.empty((len(indices),diffs.shape[1]))
    for lo in range(0,len(samples),256):
        idx=indices[lo:lo+256]
        samples[lo:lo+len(idx)]=diffs[idx].mean(axis=1)
    return np.percentile(samples,[2.5,97.5],axis=0)

def strata(blocks):
    ordered=sorted(blocks,key=lambda k:(blocks[k]['front']['density'],k))
    return {'all':ordered,**{label:list(chunk) for label,chunk in zip(('low','mid','high'),np.array_split(ordered,3))}}

def verify(rows,cfg,cases):
    ident=fingerprint(cfg)
    expected={c['id']:(c['split'],seed_for(cfg,i)) for i,c in enumerate(cases)}
    blocks=defaultdict(dict)
    for r in rows:
        name,arm=r['id'],r['arm']
        if name not in expected or (r['split'],r['seed'])!=expected[name] or r['experiment']!=ident:
            raise ValueError('Unknown image, seed, split or generation hash')
        if arm in blocks[name] or arm not in cfg['arms']:
            raise ValueError('Duplicate or unknown arm')
        if not all(np.isfinite(r[k]) for k in CORE) or abs(r['net_f1']-r['f1']+r['shift_f1'])>1e-12:
            raise ValueError('Invalid metric')
        if r['density']!=r['target_density'] or not np.allclose(default_grid(6),r['sigmas'],atol=2e-7,rtol=0):
            raise ValueError('Unexpected density or sigmas')
        spec=schedule(r['sigmas'],arm,cfg['control'])
        if any(r[k]!=v for k,v in spec.items()):
            raise ValueError('Schedule mismatch')
        blocks[name][arm]=r
    if set(blocks)!=set(expected):
        raise ValueError('Incomplete evaluation set')
    for name,b in blocks.items():
        if set(b)!=set(cfg['arms']):
            raise ValueError('Incomplete arm set')
        for k in ('noise_hash','condition_hash','text_hash','pooled_hash','density'):
            if len({v[k] for v in b.values()})!=1:
                raise ValueError(f'Unpaired {name} {k}')
    return blocks

def analyze(rows,cfg,cases,out,dev_only=False):
    if dev_only:
        cases=[c for c in cases if c['split']=='dev']
    blocks=verify(rows,cfg,cases)
    summary=[]; contrasts=[]; examples=[]; probes=[]; color=[]
    for split in ('dev','test'):
        b={k:d for k,d in blocks.items() if d['front']['split']==split}
        if not b:
            continue
        print(split,len(b))
        groups=strata(b)
        for group,names in groups.items():
            n=len(names)
            indices=np.random.default_rng(cfg['bootstrap_seed']).integers(n,size=(cfg['bootstrap_reps'],n))
            metrics=CORE if group=='all' else CORE[:3]
            data={a:np.array([[b[k][a][m] for m in metrics] for k in names]) for a in cfg['arms']}
            for a,x in data.items():
                r=b[names[0]][a]
                s=dict(split=split,group=group,arm=a,n=n,area=r['area'],n_control=r['n_control'],
                       applications=sum(w>0 for w in r['applied']),**dict.fromkeys(CORE,''))
                s.update(dict(zip(metrics,x.mean(0))))
                summary.append(s)
                if group=='all':
                    print('%8s F1 %.4f net %.4f SigLIP %.4f'%(a,s['f1'],s['net_f1'],s['siglip']))
            for a,c in PAIRS:
                delta=data[a]-data[c]
                lo,hi=stats(delta,indices)
                for j,m in enumerate(metrics):
                    x=delta[:,j]
                    contrasts.append(dict(split=split,group=group,contrast=a+'-'+c,metric=m,n=n,
                            delta=x.mean(),low=lo[j],high=hi[j],median=np.median(x),
                            wins=int((x>0).sum()),ties=int((x==0).sum()),losses=int((x<0).sum()),
                            min_id=names[x.argmin()],max_id=names[x.argmax()]))
            if group!='all':
                for k in names:
                    for r in b[k].values(): r['density_group']=group
                    ex=dict(split=split,id=k,seed=b[k]['front']['seed'],density_group=group,density=b[k]['front']['density'])
                    for a,c in PAIRS:
                        for m in CORE[:3]:
                            ex[a+'-'+c+'_'+m]=b[k][a][m]-b[k][c][m]
                    examples.append(ex)
        subset=[k for k in b if b[k]['front']['color_margin'] is not None]
        if subset:
            indices=np.random.default_rng(cfg['bootstrap_seed']).integers(len(subset),size=(cfg['bootstrap_reps'],len(subset)))
            for a in cfg['arms']:
                x=np.array([b[k][a]['color_margin'] for k in subset])
                lo,hi=stats(x[:,None],indices)[:,0]
                color.append(dict(split=split,arm=a,n=len(subset),correct=int((x>0).sum()),mean=x.mean(),low=lo,high=hi))
        if split=='dev':
            ss=b[next(iter(b))]['full']['sigmas']
            x=np.array([block['full']['probe'] for block in b.values()])
            if x.shape!=(len(b),6,3) or not np.isfinite(x).all():
                raise ValueError('Incomplete or invalid probe')
            for i in range(6):
                step=ss[i]-ss[i+1]
                np.testing.assert_allclose(x[:,i,0]*step,x[:,i,1],rtol=1e-5)
                probes.append(dict(step=i+1,sigma=ss[i],delta_sigma=step,n=len(b),dv_rms=x[:,i,0].mean(),
                                   impulse=x[:,i,1].mean(),impulse_median=np.median(x[:,i,1]),
                                   off_rms=x[:,i,2].mean(),relative_dv=np.mean(x[:,i,0]/x[:,i,2])))
    out.mkdir(exist_ok=True,parents=True)
    save(out/'summary.csv',summary)
    save(out/'contrasts.csv',contrasts)
    save(out/'per_image.csv',examples)
    save(out/'probe.csv',probes)
    save(out/'color_foils.csv',color)
    save(out/'rows.csv',[{k:v for k,v in r.items() if not isinstance(v,list)} for r in rows])
    if not dev_only:
        p={r['metric']:r for r in contrasts if r['contrast']==PRIMARY and r['group']=='all' and r['split']=='test'}
        outcome={'contrast':PRIMARY,'n':len(cases)-16,'structure':bool(p['net_f1']['low']>0),
                 'text':bool(p['siglip']['low']>-.005),'rules':{'net_f1_lower_gt':0,'siglip_lower_gt':-.005}}
        (out/'decision.json').write_text(json.dumps(outcome,indent=2)+'\n')
        print(outcome)
    return summary,contrasts

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--dev',action='store_true',help='separate analysis of 16 dev examples from scorer cache')
    args=ap.parse_args()
    cfg,cases=load()
    if args.dev:
        base=Path('cache/phase2_scores')/fingerprint(cfg)
        dirs=list(base.glob('*'))
        if len(dirs)!=1: raise ValueError('Ambiguous score cache')
        rows=[r for c in cases if c['split']=='dev' for r in json.loads((dirs[0]/(c['id']+'.json')).read_bytes())['rows']]
        analyze(rows,cfg,cases,Path('results/phase2-dev'),True)
    else:
        from phase2.seal import read_snapshot
        analyze(read_snapshot(cfg,cases),cfg,cases,OUT)
