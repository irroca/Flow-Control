"""Second experiment. Extend the pilot's schedule provider without changing its frozen runner."""
from scripts import generate
from scripts.grids import strengths as original


def strengths(sigmas, policy='constant', scale=0.8):
    if not isinstance(policy,list):
        return original(sigmas,policy,scale)
    if len(policy) != len(sigmas)-1 or set(policy)-{0,1}:
        raise ValueError('Pass one binary control flag per Euler evaluation')
    return [scale*x for x in policy]


if __name__ == '__main__':
    generate.strengths = strengths
    generate.main()
