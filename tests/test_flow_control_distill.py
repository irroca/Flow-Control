"""CPU invariants for the Step 4 teacher cache."""

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flow_control.distill import interpolate, load_disjoint_splits, teacher_jobs


class TeacherTests(unittest.TestCase):
    def test_disjoint_jobs(self):
        train, val = load_disjoint_splits(ROOT)
        self.assertEqual((len(train), len(val)), (352, 24))
        jobs = list(teacher_jobs(ROOT))
        self.assertEqual(len({c["id"] for _, c, _, _ in jobs}), 216)
        self.assertEqual(sum(s == "train" for s, *_ in jobs), 192)
        self.assertEqual(sum(c["split"] == "train" for _, c, _, _ in jobs), 48)
        self.assertEqual(jobs, list(teacher_jobs(ROOT)))

    def test_interpolation_in_sigma(self):
        states = [torch.tensor([v], dtype=torch.float16) for v in (8, 6, 3)]
        nodes = [1., .875, .75, .625, .5, .25, 0.]
        result = interpolate([1., .75, 0.], states, nodes)
        torch.testing.assert_close(result.flatten(), torch.tensor([8., 7., 6., 5.5, 5., 4., 3.]))

    def test_velocity_and_weights(self):
        from flow_control.distill import LOSS_WEIGHTS, velocity_loss

        start = torch.ones(2)
        for h in (.0625, .25):
            pred = (start - h * .5).requires_grad_()
            result = velocity_loss(start, pred, start - h * .25, h)
            self.assertAlmostEqual(result.item(), (.25**2 + 1e-4)**.5)
            result.backward()
            self.assertTrue((pred.grad < 0).all())
        raw = dict(prefix=.32, intermediate=.39, endpoint=.20, gradient=.29,
                   lpips=.46, pixel=.166, sobel=.037)
        weighted = [raw[key]*weight for key, weight in LOSS_WEIGHTS.items()]
        self.assertEqual(LOSS_WEIGHTS.keys(), raw.keys())
        self.assertTrue(all(.03 < v/sum(weighted) < .5 for v in weighted))

    def test_prefix_windows(self):
        import random
        from flow_control.distill import prefix_schedule

        schedule = prefix_schedule(random.Random(6718))
        windows = [tuple(next(schedule) for _ in range(4)) for _ in range(144)]
        self.assertTrue(all(sorted(w) == list(range(4)) for w in windows))
        self.assertGreater(len(set(windows)), 1)

    def test_weighted_trajectory(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from flow_control import distill

        nodes = torch.tensor([1., .95, .85, .70, .5, .25, 0.])
        pipe = SimpleNamespace(pipe=SimpleNamespace(vae=None))
        p = SimpleNamespace(z0=torch.ones(1, 1, 2, 2))
        velocity = torch.tensor(.5, requires_grad=True)
        target = p.z0.expand(7, -1, -1, -1, -1).clone()
        crops = {k: torch.tensor(1.) for k in ("lpips", "pixel", "sobel")}
        with patch.object(distill, "move_nodes", return_value=nodes), \
             patch.object(distill, "control", return_value=None), \
             patch.object(distill, "field", return_value=(velocity, None)), \
             patch.object(distill, "crop_losses", return_value=crops):
            for k in range(4):
                parts = distill.trajectory_loss(pipe, p, target, None, k, (0, 0))
                for name, i in (("prefix", k), ("intermediate", 4)):
                    error = .5 * (1-nodes[i+1]) / (nodes[i]-nodes[i+1])
                    torch.testing.assert_close(parts[name], .35 * (error.square()+1e-4).sqrt())
                self.assertAlmostEqual(parts["endpoint"].item(), .8*(.25+1e-6)**.5)
                self.assertEqual(parts["gradient"].item(), 0.)
                for name in crops:
                    self.assertAlmostEqual(parts[name].item(), distill.LOSS_WEIGHTS[name])
                self.assertGreater(torch.autograd.grad(sum(parts.values()), velocity)[0].item(), 0.)
