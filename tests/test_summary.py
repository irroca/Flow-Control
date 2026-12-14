import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from scripts.summarize import METRICS, summarize


class Summary(unittest.TestCase):
    def test_matched_bootstrap(self):
        rows=[]
        for name, seeds, value in [('a',[1,2],.3),('b',[1],.1)]:
            for seed in seeds:
                for arm, delta in [('base4',0.),('split4',value),('off4',0.),('offsplit4',.1)]:
                    row=dict(split='dev',id=name,seed=seed,arm=arm,n_dit=4,n_control=4)
                    row.update({k:delta for k in METRICS})
                    rows.append(row)
        with TemporaryDirectory() as d:
            summarize(rows,Path(d))
            with (Path(d)/'contrasts.csv').open() as f:
                table = {r['contrast']:r for r in csv.DictReader(f) if r['metric']=='f1'}
            first = table['split4-base4']
            self.assertAlmostEqual(float(first['delta']),.2)
            self.assertEqual(int(first['images']),2)
            self.assertEqual(int(first['pairs']),3)
            self.assertAlmostEqual(float(first['low']),.1)
            self.assertAlmostEqual(float(table['control_gain_split_vs_4']['delta']),.1)
        with self.assertRaises(ValueError):
            summarize(rows+rows,Path('.'))
