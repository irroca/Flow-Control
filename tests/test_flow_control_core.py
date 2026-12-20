"""Compatibility checks against the frozen Phase 3 and 4 artifacts."""

import csv
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from phase2.detail import measure
from phase3 import learner
from phase3.relocate import grid
from phase4 import design
from scripts import grids
from scripts.edges import compare, edges

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flow_control import heads, metrics, schedules, stats  # noqa: E402


class Schedules(unittest.TestCase):
    def test_legacy_grids_and_refresh(self):
        for k in (1, 2.5, 3, 5):
            for n in (4, 6, 30):
                default = grids.default_grid(n, k)
                self.assertEqual(schedules.sigma_grid(n, k=k), default)
                split = [grids.shift(s, k) for s in grids.raw_sigmas(n, "split", k)] + [0.0]
                np.testing.assert_allclose(schedules.sigma_grid(n, "split", k), split, atol=1e-15)
                self.assertEqual(schedules.sigma_grid(n, "move", k), grid(default, "move")[0])
                np.testing.assert_allclose(
                    schedules.sigma_grid(n, "uniform", k), np.linspace(1, 0, n + 1)
                )
        for name, index in (("default", 3), ("split", 3), ("move", 4)):
            sigmas = schedules.sigma_grid(6, name)
            self.assertEqual(schedules.refresh_indices(sigmas), (0, index))
            self.assertAlmostEqual(sigmas[index], 0.6683266932270915)
        for policy, expected in dict(front=(0, 1), spread=(0, 3), off=(), full=tuple(range(6))).items():
            self.assertEqual(schedules.refresh_indices(sigmas, policy), expected)
        self.assertEqual(schedules.control_sources(sigmas, "hold"), (0, 0, 0, 0, 4, 4))
        self.assertEqual(schedules.control_sources(sigmas, "spread"), (0, None, None, 3, None, None))

    def test_invalid(self):
        for args in [
            (1,),
            (2, "move"),
            (True,),
            (6.0,),
            (6, "bad"),
            (6, "split", 0),
            (6, "default", float("inf")),
            (6, "default", 3, 1),
        ]:
            with self.assertRaises(ValueError):
                schedules.sigma_grid(*args)
        for values in [[], [1, 0], [1, 0.4, 0.4, 0], [1, np.nan, 0], [0.9, 0.4, 0], [1, 0.1, 0.2]]:
            with self.assertRaises(ValueError):
                schedules.refresh_indices(values)
        with self.assertRaises(ValueError):
            schedules.refresh_indices([1, 0.5, 0], "unknown")


class Heads(unittest.TestCase):
    def setUp(self):
        self.x = {key: torch.randn(2, 16, 7, 9) for key in learner.KEYS}

    def test_zero_residual_and_identity(self):
        for kind, count in dict(scalar=5, point=1296, spatial=87808, spatial_t=None).items():
            net = heads.VelocityHead(kind)
            total = sum(p.numel() for p in net.parameters())
            if count:
                self.assertEqual(total, count)
            else:
                self.assertTrue(95000 <= total <= 120000)
            self.assertTrue(torch.equal(heads.correct(net, self.x, 0.5, 0.2), self.x["v"]))

    def test_phase3_weights_and_feature_order(self):
        for arm in ("conv", "linear", "cache", "point"):
            old = learner.load_head(arm)
            new = heads.load_head(learner.TRAIN / f"{arm}.safetensors")
            torch.testing.assert_close(
                heads.correct(new, self.x), learner.correct(old, self.x), rtol=0, atol=0
            )

    def test_conditioning_gradients_and_roundtrip(self):
        model = heads.VelocityHead("spatial_t")
        x = heads.features(self.x)
        with self.assertRaises(ValueError):
            model(x)
        sigma = torch.tensor([0.8, 0.6], requires_grad=True)
        h = torch.tensor([0.3, 0.4], requires_grad=True)
        y = model(x, sigma, h)
        self.assertEqual(y.shape, self.x["v"].shape)
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        (y - self.x["v"]).square().mean().backward()
        opt.step()
        opt.zero_grad()
        y = model(x, sigma, h)
        y.square().mean().backward()
        for value in (sigma, h, *model.parameters()):
            self.assertTrue(torch.isfinite(value.grad).all() and value.grad.abs().sum() > 0)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "conditioned.safetensors"
            heads.save_head(model, path)
            torch.testing.assert_close(heads.load_head(path)(x, sigma, h), y)
            path.write_bytes(path.read_bytes() + b"x")
            with self.assertRaises(ValueError):
                heads.load_head(path)


class Statistics(unittest.TestCase):
    def check_tree(self, actual, expected):
        if isinstance(expected, dict):
            self.assertEqual(actual.keys(), expected.keys())
            for key in expected:
                self.check_tree(actual[key], expected[key])
        elif isinstance(expected, float):
            self.assertAlmostEqual(actual, expected, delta=1e-12)
        else:
            self.assertEqual(actual, expected)

    def test_complete_historical_report_even_if_rows_reversed(self):
        folder = ROOT / "results/phase4"
        with (folder / "rows.csv").open() as file:
            rows = list(csv.DictReader(file))
        main, ref, decision = stats.analyze(reversed(rows), design.jobs())
        self.check_tree(decision, json.loads((folder / "decision.json").read_text()))
        for prefix, panel in (("", main), ("ref_", ref)):
            with (folder / f"{prefix}means.csv").open() as file:
                for actual, expected in zip(panel.means, csv.DictReader(file), strict=True):
                    self.check_tree(
                        actual,
                        {k: v if k in ("split", "arm") else float(v) for k, v in expected.items()},
                    )

    def test_arbitrary_metrics_pairing_and_directions(self):
        rows = [
            dict(id=name, seed=s, arm=a, error=v if a == "A" else 0)
            for name, values in [("x", [-4, 2]), ("y", [1, -1])]
            for s, v in enumerate(values)
            for a in "AB"
        ]
        panel = stats.bootstrap(rows, ["error"], lower_is_better=["error"], reps=500)
        p = panel.paired[0]
        self.assertEqual(
            [p[k] for k in ("delta", "low", "high", "wins", "ties", "losses")], [-0.5, -1, 0, 1, 1, 0]
        )
        self.assertEqual(panel.consistency("A", "B")["sign_reversals"], {"error": 2})
        for bad in (rows[:-1], rows + rows[:1], [dict(rows[0], error=np.inf), *rows[1:]]):
            with self.assertRaises(ValueError):
                stats.bootstrap(bad, ["error"])


class Metrics(unittest.TestCase):
    def test_structural_matches_legacy(self):
        rgb = np.zeros((1024, 1024, 3), np.uint8)
        rgb[134:512, 60:632] = 255
        pred = np.roll(rgb, 2, axis=0)
        scores = metrics.structural(rgb, pred)
        old = compare(edges(rgb), edges(pred))
        self.assertEqual(scores["net_1024"], old["excess_f1"])
        self.assertEqual(
            scores["net_512"], compare(edges(rgb[::2, ::2]), edges(pred[::2, ::2]), 1)["excess_f1"]
        )
        self.assertEqual(scores["hf_share"], measure(pred)["hf_share"])

    def test_distribution_unbiased_kernel_and_singular_covariance(self):
        x = torch.tensor([[0.0], [2.0]])
        y = torch.tensor([[1.0], [3.0]])
        result = metrics.distribution(x, y)
        self.assertAlmostEqual(result["fid"], 1.0)
        self.assertAlmostEqual(result["kid"], 1 + 64 - (1 + 1 + 27 + 343) / 2)
        repeated = torch.cat([x, x], dim=1)
        self.assertAlmostEqual(metrics.distribution(repeated, repeated)["fid"], 0.0)
        with self.assertRaises(ValueError):
            metrics.distribution(x[:1], y)


class Evaluation(unittest.TestCase):
    def test_manifest_and_historical_crosscheck(self):
        from scripts.eval_phase4_standard import crosscheck, plan

        jobs = list(plan(design.cases()))
        self.assertEqual([(c["id"], s) for c, s, _ in jobs], [(c["id"], s) for c, s in design.jobs()])
        self.assertEqual(sum(len(arms) for _, _, arms in jobs), 1700)
        path = ROOT / "results/phase4/rows.csv"
        with path.open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(crosscheck(rows[::-1], path)["max_abs"]["siglip"], 0.0)
        rows[0]["net_512"] = 1.0
        with self.assertRaises(ValueError):
            crosscheck(rows, path)
        with self.assertRaises(ValueError):
            crosscheck(rows[1:], path)

    def test_distribution_panels_do_not_duplicate_source_or_mix_seed1_into_seed0(self):
        from scripts.eval_phase4_standard import ARMS, distributions

        src = torch.tensor([[0.25], [1.25], [2.25]])
        seeds = torch.stack((src, src + 10), dim=1).flatten(0, 1)
        features = dict(source=src, full30=seeds[:2])
        for arm in ARMS:
            features[arm] = seeds
            features["ref_" + arm] = seeds[:2]
        tables = distributions(features)
        for arm in ARMS:
            self.assertAlmostEqual(tables["seed0_vs_source"][arm]["fid"], 0.0)
            self.assertAlmostEqual(tables["ref_vs_full30"][arm]["fid"], 0.0)
            self.assertGreater(tables["all_vs_source"][arm]["fid"], 25.0)
            self.assertEqual(tables["all_vs_source"][arm]["n_reference"], 3)
            self.assertEqual(tables["all_vs_source"][arm]["n_generated"], 6)

    def test_crosscheck_rejects_wrong_rgb_and_gpu_precision_drift(self):
        from scripts.eval_phase4_standard import crosscheck

        path = ROOT / "results/phase4/rows.csv"
        with path.open() as file:
            rows = list(csv.DictReader(file))
        for bad in (
            dict(rows[0], siglip=float(rows[0]["siglip"]) + 0.00013),
            dict(rows[0], image_hash="mismatch"),
        ):
            with self.assertRaises(ValueError):
                crosscheck([bad, *rows[1:]], path)
