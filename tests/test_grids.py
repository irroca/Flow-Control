import unittest
from scripts.grids import default_grid, raw_sigmas, shift, strengths


class Grids(unittest.TestCase):
    def test_inversion(self):
        for k in [1., 3., 4.]:
            grid = [shift(v,k) for v in raw_sigmas(4,'uniform',k)]
            for val, want in zip(grid,[1,.75,.5,.25]):
                self.assertAlmostEqual(val, want)
            self.assertIsNone(raw_sigmas(4,k=k))
        x = default_grid(4)
        y = [shift(v,3) for v in raw_sigmas(4,'split')]
        for val, want in zip(y, x[:3]+[x[2]/2]):
            self.assertAlmostEqual(val, want)
        self.assertLess(x[-2], .01)

    def test_area(self):
        for n in [4,8,30]:
            x = default_grid(n)
            for pol in ['early','late','constant']:
                w = strengths(x,pol)
                self.assertAlmostEqual(sum((a-b)*v for a,b,v in zip(x,x[1:],w)), .8)
            self.assertGreater(strengths(x,'early')[0],.8)
            self.assertLess(strengths(x,'late')[0],.8)
            self.assertEqual(sum(v>0 for v in strengths(x,'prefix')),n//2)
            self.assertEqual(sum(strengths(x,'off')),0)
        with self.assertRaises(ValueError):
            strengths([1, 1, 0])


class GaussianODE(unittest.TestCase):
    def test_exact_and_convergence(self):
        from scripts.gaussian import euler_std
        self.assertEqual(euler_std([1.,0.],1.),0.)
        self.assertAlmostEqual(euler_std([1.,.5,0.],1.),.5)
        for tau in [.25,1.,2.]:
            x = [1-i/10000 for i in range(10001)]
            self.assertLess(abs(euler_std(x,tau) - tau), .001)
