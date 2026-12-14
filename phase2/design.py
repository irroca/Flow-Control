"""Pre-specified paired control schedules for a six-step FlowMatch Euler trajectory."""
import hashlib
import json
import math
from pathlib import Path
from scripts.grids import default_grid

MASKS = {'front':(0,1), 'mid':(2,3), 'back':(4,5), 'spread':(0,3),
         'hold':(0,3), 'full':tuple(range(6)), 'off':()}
PLAN = Path('configs/phase2.json')

def load():
    cfg = json.loads(PLAN.read_bytes())
    raw = Path(cfg['manifest']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != cfg['manifest_sha256']:
        raise ValueError('Different input manifest')
    cases = json.loads(raw)
    if (len(cases)!=320 or [c['split'] for c in cases] != ['dev']*16+['test']*304
        or len({c['id'] for c in cases})!=320 or len({c['rgb_sha256'] for c in cases})!=320):
        raise ValueError('Check split and uniqueness')
    return cfg,cases

def seed_for(cfg, i):
    return cfg['seed_start'] + i

def schedule(sigmas, arm, scale=.8):
    if (len(sigmas)!=7 or sigmas[0]!=1 or sigmas[-1]!=0 or not math.isfinite(scale) or scale<=0
        or not all(a>b for a,b in zip(sigmas,sigmas[1:]))):
        raise ValueError('Need six strictly decreasing intervals from 1 to 0 and positive scale')
    base = arm.removesuffix('_eq')
    pos = MASKS[base]
    ds = [a-b for a,b in zip(sigmas,sigmas[1:])]
    if arm.endswith('_eq'):
        if base not in ('mid','back'):
            raise ValueError(arm)
        scale *= sum(ds[:2]) / sum(ds[i] for i in pos)
    fresh = [scale if i in pos else 0. for i in range(6)]
    applied = [scale]*6 if base=='hold' else fresh[:]
    return dict(weights=fresh, applied=applied, n_control=len(pos),
                area=sum(w*h for w,h in zip(applied,ds)), reuse=(arm=='hold'))

def fingerprint(cfg):
    h = hashlib.sha256(json.dumps(cfg,sort_keys=True).encode())
    for p in ['phase2/design.py','phase2/run.py','phase2/encode.py','scripts/generate.py',
              'scripts/edges.py','scripts/grids.py','configs/base.lock.json','configs/control.lock.json']:
        h.update(Path(p).read_bytes())
    return h.hexdigest()

if __name__=='__main__':
    cfg,_=load()
    for name in cfg['arms']:
        print(name,schedule(default_grid(6),name,cfg['control']))
