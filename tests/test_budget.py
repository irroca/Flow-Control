import json
from pathlib import Path
import unittest


class Budget(unittest.TestCase):
    def test_count_and_positions(self):
        from scripts.budget import strengths
        from scripts.grids import default_grid
        arms=json.loads(Path('configs/budget.json').read_text())['arms']
        for label, arm in arms.items():
            n=arm['n']
            values=strengths(default_grid(n), arm.get('policy','constant'))
            if label not in ('base6','off6'):
                self.assertEqual(n+sum(w>0 for w in values),8)
        with self.assertRaises(ValueError):
            strengths(default_grid(6),[1,0])
