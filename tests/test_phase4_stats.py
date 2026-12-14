"""Synthetic coverage of the frozen Phase 4 table shape, pairing and decisions."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from phase4 import design, stats


def synthetic():
    jobs, rows = [], []
    changes = (((3, 3, 1), (3, 3, 1)), ((3, 3, 1), (-1, 1, -1)),
               ((1, -1, -4), (1, 3, -4)), ((0, 1, 0), (0, 1, 0)), ((-2, 0, 0), (-2, 0, 0)))
    for i in range(200):
        case = dict(id=f"p{i}", split="test", ref30=i % 4 == 0)
        for j in range(2):
            seed = 5000 + i + 1000 * j
            jobs.append((case, seed))
            effects = {"split": (0, 0, 0), "move": (1, 0, 0), "full": (2, 2, 2),
                       "move_conv": changes[i % 5][j], "full30": (4 + i % 3, (-1) ** (i // 4), 0)}
            for arm in design.arms(case):
                dit, ctrl, _ = design.CALLS[arm]
                row = dict(id=case["id"], split="test", seed=str(seed), arm=arm,
                           n_dit=str(dit), n_control=str(ctrl), image_hash=f"{seed}-{arm}",
                           noise_hash=str(seed), condition_hash=f"c{seed}", text_hash=f"t{i}", pooled_hash=f"p{i}")
                row.update(dict.fromkeys(stats.METRICS, "0.25"))
                row.update({m: str((v + i % 3 + j) / 64) for m, v in zip(stats.PRIMARY, effects[arm])})
                rows.append(row)
    return jobs, rows


class Phase4Statistics(unittest.TestCase):
    def setUp(self):
        self.jobs, self.rows = synthetic()

    def test_complete_tables_and_decision(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            with (out / "rows.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, self.rows[0].keys())
                writer.writeheader()
                writer.writerows(reversed(self.rows))
            stats.run(out, iter(self.jobs))
            report = json.loads((out / "decision.json").read_text())
            for prefix, n, arms in (("", 200, 4), ("ref_", 50, 5)):
                for name, size in (("means", arms), ("paired", arms * (arms - 1) * 3),
                                   ("per_image", n * arms)):
                    with (out / f"{prefix}{name}.csv").open(newline="") as f:
                        records = list(csv.DictReader(f))
                    self.assertEqual(len(records), size)
                    if name == "per_image":
                        self.assertEqual([r["id"] for r in records[:n]],
                                         [f"p{i}" for i in range(0, 200, 4 if prefix else 1)])
                        self.assertTrue(all(r["n_seeds"] == "2" for r in records))
                    else:
                        self.assertTrue(all(int(r["n_images"]) == n for r in records))

        self.assertTrue(report["primary_pass"])
        self.assertTrue(report["structure_up_text_noninferior"])
        self.assertLess(report["primary"]["net_f1"]["delta"], 0)
        self.assertEqual(report["consistency"], dict(
            joint_wins=120, all_three_wins=40, joint_wins_by_seed=[80, 80], joint_wins_both_seeds=40,
            sign_reversals=dict(net_512=40, siglip=40, net_f1=40)))
        main = report["primary"]["net_512"]
        self.assertEqual([main[k] for k in ("wins", "ties", "losses")], [120, 40, 40])
        d = np.tile([3, 1, 1, 0, -2], 40) / 64
        idx = np.random.default_rng(971).integers(200, size=(20_000, 200))
        np.testing.assert_allclose([main["low"], main["high"]], np.percentile(d[idx].mean(1), [2.5, 97.5]))
        self.assertAlmostEqual(main["delta"], d.mean())
        for label, expected in (("move_conv-full", d.mean() - 2 / 64), ("move_conv-move", d.mean() - 1 / 64),
                                ("move-split", 1 / 64), ("move_conv-full30", d[::4].mean() - 4.98 / 64)):
            desc = report["descriptive"][label]["net_512"]
            self.assertAlmostEqual(desc["delta"], expected)
            self.assertEqual(desc["n_images"], 50 if label.endswith("full30") else 200)

        gaps = report["ref30_gap_recovery"]
        gap = (4 + np.arange(0, 200, 4) % 3) / 64
        idx = np.random.default_rng(971).integers(50, size=(20_000, 50))
        ratios = d[::4][idx].mean(1) / gap[idx].mean(1)
        self.assertAlmostEqual(gaps["net_512"]["ratio"], d[::4].mean() / gap.mean())
        np.testing.assert_allclose([gaps["net_512"]["low"], gaps["net_512"]["high"]],
                                   np.percentile(ratios, [2.5, 97.5]))
        for metric in ("siglip", "net_f1"):
            self.assertEqual(gaps[metric]["status"], "no_confirmed_positive_gap")
            self.assertIsNone(gaps[metric]["ratio"])

    def test_secondary_gate_cannot_replace_primary(self):
        for row in self.rows:
            if row["arm"] == "split":
                row["siglip"] = "0"
        for value, eligible in (("0", True), ("-0.003", True), ("-0.005", False), ("-0.006", False)):
            with self.subTest(value=value):
                for row in self.rows:
                    if row["arm"] == "move_conv":
                        row["siglip"] = value
                _, _, report = stats.analyze(self.rows, self.jobs)
                self.assertFalse(report["primary_pass"])
                self.assertEqual(report["structure_up_text_noninferior"], eligible)
        for row in self.rows:
            if row["arm"] == "move_conv":
                row["siglip"] = "0.003"
            if row["arm"] in ("move_conv", "split"):
                row["net_512"] = "0"
        _, _, report = stats.analyze(self.rows, self.jobs)
        self.assertFalse(report["primary_pass"])
        self.assertFalse(report["structure_up_text_noninferior"])

    def test_replicas_share_only_text_hashes_even_if_every_arm_matches(self):
        for key in stats.HASHES:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "different latent"):
                value = self.rows[0][key] if key in ("noise_hash", "condition_hash") else "changed"
                rows = [dict(row, **{key: value}) if row["seed"] == "6000" else row for row in self.rows]
                stats.validate(rows, self.jobs)

    def test_reject_missing_unpaired_duplicate_or_unplanned_records(self):
        self.assertEqual(len(self.rows), 1700)
        for rows in (self.rows[:4] + self.rows[5:], self.rows[:-1], self.rows + [self.rows[0]],
                     self.rows + [dict(self.rows[4], id="p1", seed="5001")]):
            with self.assertRaises(ValueError):
                stats.analyze(rows, self.jobs)
        for index, field, value in [(0, "arm", "unknown"), (0, "split", "dev"), (0, "seed", "99"),
                                    (0, "image_hash", ""), (0, "net_512", "nan"), (4, "siglip", "inf"),
                                    (4, "text_hash", "other"), (4, "n_control", "6"),
                                    (5, "noise_hash", "5000"), (5, "condition_hash", "c5000"),
                                    (5, "pooled_hash", "other")]:
            with self.subTest(field=field, index=index), self.assertRaises(ValueError):
                rows = self.rows.copy()
                rows[index] = dict(rows[index], **{field: value})
                stats.analyze(rows, self.jobs)
        for jobs in (self.jobs[1:], [self.jobs[0], *self.jobs[:-1]],
                     [(dict(c, ref30=i // 2 % 4 == 1), s) for i, (c, s) in enumerate(self.jobs)]):
            with self.assertRaises(ValueError):
                stats.analyze(self.rows, jobs)


if __name__ == "__main__":
    unittest.main()
