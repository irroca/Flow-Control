"""Core unit tests for schedules, velocity heads, bootstrap statistics, and metrics."""

import csv
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flow_control import heads, metrics, schedules, stats  # noqa: E402


class Schedules(unittest.TestCase):
    def test_grids_and_refresh_indices(self):
        for name, index in (("default", 3), ("split", 3), ("move", 4)):
            sigmas = schedules.sigma_grid(6, name)
            self.assertEqual(len(sigmas), 7)
            self.assertEqual(sigmas[0], 1.0)
            self.assertEqual(sigmas[-1], 0.0)
            self.assertTrue(all(a > b for a, b in zip(sigmas, sigmas[1:])))
            self.assertEqual(schedules.refresh_indices(sigmas), (0, index))
            self.assertAlmostEqual(sigmas[index], 0.6683266932270915)
        move = schedules.sigma_grid(6, "move")
        default = schedules.sigma_grid(6, "default")
        self.assertAlmostEqual(move[1], (1.0 + default[1]) / 2.0)
        self.assertAlmostEqual(move[-2], default[-3])
        np.testing.assert_allclose(schedules.sigma_grid(6, "uniform"), np.linspace(1, 0, 7))
        for policy, expected in dict(front=(0, 1), spread=(0, 3), off=(), full=tuple(range(6))).items():
            self.assertEqual(schedules.refresh_indices(move, policy), expected)
        self.assertEqual(schedules.control_sources(move, "hold"), (0, 0, 0, 0, 4, 4))
        self.assertEqual(schedules.control_sources(move, "spread"), (0, None, None, 3, None, None))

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
        self.x = {key: torch.randn(2, 16, 7, 9) for key in ("z", "v", "pos", "prev", "control")}

    def test_zero_residual_and_identity(self):
        for kind, count in dict(scalar=5, point=1296, spatial=87808, spatial_t=None).items():
            net = heads.VelocityHead(kind)
            total = sum(p.numel() for p in net.parameters())
            if count:
                self.assertEqual(total, count)
            else:
                self.assertTrue(95000 <= total <= 120000)
            self.assertTrue(torch.equal(heads.correct(net, self.x, 0.5, 0.2), self.x["v"]))

    def test_refined_head_checkpoints_load_and_verify(self):
        folder = ROOT / "results/refined/heads"
        expected = {
            "move_ab2_conv",
            "move_conv_retrain",
            "move_linear_retrain",
            "move_point_retrain",
            "move_spatial_t",
        }
        self.assertEqual({p.stem for p in folder.glob("*.safetensors")}, expected)
        for name in sorted(expected):
            net = heads.load_head(folder / f"{name}.safetensors")
            sigma = 0.43223 if name != "move_spatial_t" else 0.66833
            out = heads.correct(net, self.x, sigma, 0.2361)
            self.assertEqual(out.shape, self.x["v"].shape)
            self.assertTrue(torch.isfinite(out).all())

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

    def test_final_summary_matches_rows(self):
        refined = ROOT / "results/refined"
        with (refined / "final_phase4_rows.csv").open() as file:
            rows = list(csv.DictReader(file))
        main_rows = [r for r in rows if r["arm"] != "full30"]
        with (refined / "final_phase4_summary.csv").open() as file:
            expected = {r["arm"]: r for r in csv.DictReader(file)}
        self.assertEqual(len(rows), 3700)
        self.assertEqual(len(expected), 9)
        for arm, exp in expected.items():
            arm_rows = [r for r in main_rows if r["arm"] == arm]
            self.assertEqual(len(arm_rows), 400)
            self.assertAlmostEqual(
                float(np.mean([float(r["net_512"]) for r in arm_rows])), float(exp["net_512"]), delta=1e-12
            )
            self.assertAlmostEqual(
                float(np.mean([float(r["pick_score"]) for r in arm_rows])), float(exp["pick_score"]), delta=1e-12
            )


class Metrics(unittest.TestCase):
    def test_structural_properties(self):
        rgb = np.zeros((1024, 1024, 3), np.uint8)
        rgb[134:512, 60:632] = 255
        exact = metrics.structural(rgb, rgb)
        shifted = metrics.structural(rgb, np.roll(rgb, 20, axis=0))
        self.assertGreater(exact["net_512"], shifted["net_512"])
        self.assertGreater(exact["f1"], 0.99)
        self.assertTrue(0.0 <= shifted["hf_share"] <= 1.0)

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
    def test_plan_and_distribution_panels(self):
        from scripts.eval_phase4_standard import ARMS, distributions, plan

        cases = json.loads((ROOT / "data/phase4/cases.json").read_bytes())
        jobs = list(plan(cases))
        self.assertEqual(len(jobs), 400)
        self.assertEqual(sum(len(arms) for _, _, arms in jobs), 1700)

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


if __name__ == "__main__":
    unittest.main()
