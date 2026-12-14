"""Test photo-level paired inference with synthetic records only."""
import unittest
from unittest.mock import patch

import numpy as np

from phase3.aggregate import HASHES, METRICS, PRIMARY, aggregate, expected_jobs


class AggregateTest(unittest.TestCase):
    def setUp(self):
        self.plan = dict(split="test", arms=["a", "b", "c"], replicas=2)
        self.keys = [(name, seed) for name in ("x", "y", "z") for seed in (11, 22)]
        self.rows = []
        for (name, seed), v in zip(self.keys, (.75, -.25, -.25, -.75, .5, -.5)):
            for arm in self.plan["arms"]:
                row = dict(id=name, seed=str(seed), arm=arm, split="test", n_dit="6", n_control="2",
                           image_hash=f"img-{arm}", **{k: f"{k}-{name}-{seed}" for k in HASHES})
                row.update(dict.fromkeys(METRICS, "0.25"))
                row["net_512"] = str(v if arm == "a" else 0.)
                self.rows.append(row)

    def run_table(self, rows):
        with patch("phase3.aggregate.expected_jobs", return_value=self.keys):
            return aggregate(rows, self.plan)

    def test_average_before_bootstrap_and_count_photos(self):
        means, paired, individual = self.run_table(self.rows)
        self.assertEqual(len(means), 3)
        self.assertEqual(len(paired), 6 * len(PRIMARY))
        self.assertEqual(len(individual), 9)
        self.assertEqual(means[0]["n_images"], 3)
        self.assertEqual(means[0]["n_seeds"], 2)
        self.assertEqual(means[0]["n_control"], 2)
        d = np.array([.25, -.50, .0])
        self.assertEqual([r["net_512"] for r in individual if r["arm"] == "a"], d.tolist())
        self.assertAlmostEqual(means[0]["net_512"], d.mean())
        row = paired[0]
        self.assertEqual((row["arm_a"], row["arm_b"], row["metric"]), ("a", "b", "net_512"))
        self.assertEqual([row[k] for k in ("wins", "ties", "losses")], [1, 1, 1])
        idx = np.random.default_rng(971).integers(3, size=(20_000, 3))
        expected = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
        np.testing.assert_allclose([row["low"], row["high"]], expected)
        self.assertAlmostEqual(row["delta"], d.mean())
        self.assertTrue(all(r["ties"] == 3 for r in paired if r["metric"] == "siglip"))
        reverse = next(r for r in paired if (r["arm_a"], r["arm_b"], r["metric"]) == ("b", "a", "net_512"))
        self.assertAlmostEqual(row["delta"], -reverse["delta"])
        self.assertAlmostEqual(row["low"], -reverse["high"])
        self.assertAlmostEqual(row["high"], -reverse["low"])
        self.assertEqual((means, paired, individual), self.run_table(reversed(self.rows)))

    def test_reject_incomplete_duplicate_or_changed_rows(self):
        for rows in (self.rows[:-1], self.rows[3:], self.rows[6:], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                self.run_table(rows)
        for k, value in [("seed", "88"), ("id", "other"), ("arm", "extra"), ("split", "dev"),
                         ("n_dit", "7"), ("n_control", "-1"), ("net_512", "nan"), ("siglip", "inf"),
                         ("image_hash", ""), *((h, "changed") for h in HASHES)]:
            with self.subTest(key=k), self.assertRaises(ValueError):
                self.run_table([dict(self.rows[0], **{k: value}), *self.rows[1:]])

    def test_manifest_jobs(self):
        dev = expected_jobs(dict(split="dev", replicas=1))
        self.assertEqual(len(dev), 16)
        self.assertEqual(len(set(dev)), 16)
        with patch("phase3.aggregate.jobs", return_value=[({"id": "abc"}, 15)]) as jobs:
            self.assertEqual(expected_jobs(dict(split="val", replicas=3)), [("abc", 15)])
            jobs.assert_called_once_with("val", 3)


if __name__ == "__main__":
    unittest.main()
