"""Grid blind assignment and independent vote accounting without accessing generated images."""
from collections import Counter
import unittest

from phase3 import blind, gridblind as grid


class GridBlindTest(unittest.TestCase):
    def test_balance_and_separation(self):
        first = blind.assign(20261213)
        cases = grid.assign()
        self.assertEqual(cases, grid.assign())
        self.assertEqual(len({c["id"] for c, *_ in cases}), 32)
        self.assertTrue({c["id"] for c, *_ in cases}.isdisjoint(c["id"] for c, *_ in first))
        self.assertEqual(Counter((rep, left) for _, _, rep, left in cases),
                         {(rep, arm): 8 for rep in (0, 1) for arm in ("move_conv", "split")})
        self.assertNotEqual(grid.OUT, blind.OUT)
        self.assertEqual(blind.assign(20261213), first)

    def test_reject_mixed_studies(self):
        items = [dict(id=c["id"], seed=s, replica=r, left=a, right="split" if a == "move_conv" else "move_conv")
                 for c, s, r, a in grid.assign()]
        key = dict(items=items, study=blind.identifier(items), plan=grid.STUDY, random_seed=grid.SEED)
        answer = dict(study=key["study"], session="b" * 32, votes=[{"structure": "left"}] * 32)
        counts = grid.summarize(key, [answer])["counts"]["structure"]
        self.assertEqual(counts, dict(move_conv=16, split=16, tie=0, skip=0, unanswered=0))
        with self.assertRaises(ValueError):
            grid.summarize(key, [dict(answer, study="first")])
        with self.assertRaises(ValueError):
            grid.summarize(dict(key, plan={"name": "test"}), [answer])
        items[0]["left"] = "conv"
        with self.assertRaises(ValueError):
            grid.check_key(dict(key, study=blind.identifier(items)))
        self.assertEqual(blind.ARMS, ("conv", "split"))


if __name__ == "__main__":
    unittest.main()
