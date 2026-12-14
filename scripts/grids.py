"""Non-dynamic FlowMatchEulerDiscreteScheduler grids (Diffusers 0.36.0)."""
import math


def shift(s, k):
    return k * s / (1 + (k - 1) * s)


def default_grid(n, k=3.0, train_steps=1000):
    # Scheduler builds sigma_min from the training grid, then shifts at inference.
    if n < 2 or k <= 0:
        raise ValueError('Expected at least two steps and a positive shift')
    lower = shift(1 / train_steps, k)
    return [shift(1 - i * (1 - lower) / (n - 1), k) for i in range(n)] + [0.0]


def raw_sigmas(n, grid='default', k=3.0, train_steps=1000):
    """None uses the untouched default. Custom sigmas are PRE-shift, omit final 0."""
    if grid == 'default':
        return None
    if grid == 'uniform':
        wanted = [1 - i / n for i in range(n)]
    elif grid == 'split':
        if n < 3:
            raise ValueError('Need at least 3 points')
        wanted = default_grid(n, k, train_steps)[:-1]
        # Retain all nodes except the very last nonzero evaluation.
        wanted[-1] = wanted[-2] / 2
    else:
        raise ValueError(grid)
    return [shift(x, 1 / k) for x in wanted]


def strengths(sigmas, policy='constant', scale=0.8):
    """Time increases toward the noise end. Euler integrates from sigma 1 to 0."""
    pairs = list(zip(sigmas, sigmas[1:]))
    if not pairs or not all(a > b >= 0 for a, b in pairs) or sigmas[-1] != 0:
        raise ValueError('Expected decreasing sigmas ending in zero')
    if policy == 'constant':
        return [scale for _ in pairs]
    if policy == 'off':
        return [0.0 for _ in pairs]
    if policy == 'prefix':
        return [scale if i < len(pairs) // 2 else 0.0 for i in range(len(pairs))]
    slope = {'early': 0.4, 'late': -0.4}[policy]
    vals = [scale * (1 + slope * ((a + b) / sigmas[0] - 1)) for a,b in pairs]
    area = sum((a-b)*w for (a,b),w in zip(pairs, vals))
    assert math.isclose(area, scale * sigmas[0], abs_tol=1e-6)
    return vals


if __name__ == '__main__':
    import json
    cfg = json.load(open('configs/pilot.json'))
    for name, arm in cfg['arms'].items():
        n = arm['n']
        raw = raw_sigmas(n, arm.get('grid','default'))
        ss = default_grid(n) if raw is None else [shift(s,3) for s in raw]+[0.]
        w = strengths(ss,arm.get('policy','constant'),cfg['control'])
        delta = [a-b for a,b in zip(ss,ss[1:])]
        print(name, 'max_step',round(max(delta),5),'area',round(sum(x*y for x,y in zip(delta,w)),5),
              'sigma', [round(x,5) for x in ss])
