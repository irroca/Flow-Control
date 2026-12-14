import unittest
from scripts.grids import default_grid
from phase3.relocate import grid

class GridTests(unittest.TestCase):
    def test_move_preserves_noise_at_control_refresh(self):
        original=default_grid(6)
        for arm,n in (("hold",6),("conv",6),("first2",7),("merged",5),("move",6),("move_conv",6)):
            ss,idx,step=grid(original,arm)
            self.assertEqual(len(ss),n+1)
            self.assertEqual([ss[j] for j in idx],[1.,original[3]])
            self.assertEqual(ss[step],original[4])
            self.assertEqual(ss[-1],0.)
            self.assertTrue(all(a>b for a,b in zip(ss,ss[1:])))
        self.assertEqual(grid(original,"move")[0],grid(original,"first2")[0][:-2]+[0.])
        self.assertEqual(grid(original,"hold")[0],original)
        self.assertNotEqual(grid(original,"move")[0],original)

    def test_reject_unknown_schedule(self):
        with self.assertRaises(ValueError): grid(default_grid(6),"oops")

