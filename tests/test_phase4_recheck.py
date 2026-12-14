"""Check the independent bootstrap on artificial input and reject swapped estimates."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tests.test_phase4_stats import synthetic
from phase4 import design, stats
from phase4.recheck import recheck


class TestIndependentCheck(unittest.TestCase):
    def test_two_panels_and_damage(self):
        _, data = synthetic()
        cases = design.cases()
        for r in data:
            i = int(r["id"][1:])
            r["id"] = cases[i]["id"]
            r["seed"] = str(int(r["seed"])-5000+design.SEED)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with (folder/"rows.csv").open("w",newline="") as stream:
                writer=csv.DictWriter(stream,fieldnames=data[0].keys())
                writer.writeheader()
                writer.writerows(data[::-1])
            stats.run(folder,design.jobs())
            got = recheck(folder)
            self.assertEqual([e["rank"] for e in got["main"]["examples"]], [1,100,200])
            self.assertEqual([e["rank"] for e in got["reference"]["examples"]], [1,25,50])
            self.assertEqual(got["main"]["joint_wins_both_seeds"],40)
            path = folder/"decision.json"
            doc = json.loads(path.read_bytes())
            doc["ref30_gap_recovery"]["net_512"]["ratio"] = 0.99
            path.write_text(json.dumps(doc))
            with self.assertRaises(AssertionError):
                recheck(folder)

