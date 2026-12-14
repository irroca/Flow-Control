"""Analytic control experiment. No learned weights, real images or Monte Carlo."""
import csv
import json
from pathlib import Path
import sys
from scripts.grids import default_grid, raw_sigmas, shift


def euler_std(sigmas, tau):
    """Data | c ~ N(mu_c,tau^2). Propagate one centered noise standard deviation."""
    scale = 1.0
    for a,b in zip(sigmas,sigmas[1:]):
        variance = a*a + (1-a)**2 * tau**2
        k = (a - (1-a)*tau**2)/variance
        scale *= 1+(b-a)*k
    return abs(scale)


def run(out):
    arms = json.loads(Path('configs/pilot.json').read_text())['arms']
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['tau','arm','max_step','std','std_ratio','wasserstein_2'])
    for tau in [.125,.25,.5,1.,2.,4.]:
        for name,arm in arms.items():
            if 'policy' in arm:
                continue
            raw = raw_sigmas(arm['n'], arm.get('grid','default'))
            ss = default_grid(arm['n']) if raw is None else [shift(x,3.) for x in raw] + [0.]
            s = euler_std(ss,tau)
            writer.writerow([tau,name,*[f'{v:.7f}' for v in (
                max(a-b for a,b in zip(ss,ss[1:])),s,s/tau,abs(tau-s))]])


if __name__ == '__main__':
    run(sys.stdout)
