import unittest
import numpy as np
from phase2.factorial import policy
from phase2.factor_score import effects
from scripts.grids import default_grid


class StageTests(unittest.TestCase):
    def test_refreshed_and_applied(self):
        grid = default_grid(6)
        for last in (grid[-2], grid[-3]/2):
            ss = [*grid[:-2], last, 0.]
            for arm, expected in (("early", [1,4,5,6]), ("late", [1,2,3,4])):
                p = policy(ss, arm, .8)
                self.assertEqual([i+1 for i,w in enumerate(p["weights"]) if w], expected)
                self.assertEqual(p["applied"], [.8]*6)
                self.assertAlmostEqual(p["area"], .8)
                self.assertTrue(p["reuse"])
                self.assertEqual(p["n_control"], 4)

    def test_joint_effect_and_interaction(self):
        a = np.array([2., 12.])
        e = effects(a, a+1, a+3, a+6)
        for name, target in (("early",2), ("late",4), ("interaction",2), ("late-early",2), ("hold-full",6)):
            np.testing.assert_array_equal(e[name], [target]*2)
        np.testing.assert_array_equal(e["early"]+e["late"], e["hold-full"])

    def test_no_interaction(self):
        self.assertEqual(effects(1, 3, 0, 2)["interaction"], 0)
        self.assertEqual(effects(1, 3, 0, 2)["late"], -1)


if __name__ == "__main__":
    unittest.main()
