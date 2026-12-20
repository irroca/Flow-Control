"""CPU tests with a real scheduler and tiny analytic fields instead of SD weights."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from flow_control.heads import VelocityHead
from flow_control.pipeline import FlowControlPipeline, Prepared, ab2_velocity, text_key


class Control(nn.Module):
    config = SimpleNamespace(force_zeros_for_pooled_projection=False, joint_attention_dim=None)

    def __init__(self):
        super().__init__()
        self.times = []

    def forward(self, timestep, conditioning_scale, **kw):
        self.times.append(float(timestep[0]))
        return ([timestep.view(-1, 1, 1, 1) * conditioning_scale / 1000],)


class Field(nn.Module):
    def forward(self, hidden_states, block_controlnet_hidden_states, **kw):
        r = block_controlnet_hidden_states
        v = torch.ones_like(hidden_states[:1]) * (1 if r is None else r[0][:1])
        return (torch.cat([0 * v, v]),)


def fixture():
    model = SimpleNamespace(
        transformer=Field(), controlnet=Control(),
        scheduler=FlowMatchEulerDiscreteScheduler(shift=3),
        vae=SimpleNamespace(config=SimpleNamespace(scaling_factor=1, shift_factor=0),
                            decode=lambda x, **kw: (x,)),
        image_processor=SimpleNamespace(postprocess=lambda x, **kw: [x]),
    )
    z = torch.zeros(1, 16, 4, 4)
    return FlowControlPipeline(pipe=model, device="cpu"), Prepared(z, z.repeat(2, 1, 1, 1), z, z)


class PipelineTests(unittest.TestCase):
    def test_quadratic_exact_after_exact_start(self):
        # z(s)=s²+3s, v=2s+3. Euler's startup error is tested separately.
        s = [1., .94, .8, .55, .13, 0.]
        z = torch.tensor(.94**2 + 3 * .94)
        for a, b, c in zip(s, s[1:], s[2:]):
            v = ab2_velocity(torch.tensor(2*b+3), torch.tensor(2*a+3), b-c, a-b)
            z -= (b-c) * v
            self.assertLess(abs(z.item() - (c*c+3*c)), 1e-6)

    def test_exact_custom_grid_and_forward_counts(self):
        for solver in ("euler", "ab2", "dpm2m", "heun3"):
            for grid in ("default", "move"):
                pipe, p = fixture()
                z, info = pipe.sample(p, solver=solver, grid=grid, collect_steps=True)
                self.assertTrue(torch.isfinite(z).all())
                self.assertEqual(pipe.last_counts, (6, 2))
                self.assertEqual(len(info["steps"]), 6)
                if solver == "heun3":
                    self.assertAlmostEqual(pipe.pipe.controlnet.times[1], 818.92334, places=3)
                else:
                    self.assertAlmostEqual(info["steps"][1]["sigma"],
                                           .96167126 if grid == "move" else .92334253, places=6)
                self.assertEqual(p.z0.count_nonzero(), 0)
                self.assertFalse(pipe.pipe.controlnet._forward_pre_hooks)

    def test_constant_velocity_dpm_and_cfg(self):
        pipe, p = fixture()
        for grid in ("move", "default"):
            z = pipe.sample(p, policy="off", grid=grid, solver="dpm2m")
            torch.testing.assert_close(z, p.z0 - 4.5, atol=1e-6, rtol=0)
        for schedule, first, last in (("last_low", 4.5, 2.75), ("linear_decay", 4.5, 2.)):
            z, info = pipe.sample(p, policy="off", cfg_schedule=schedule, collect_steps=True)
            self.assertEqual([info["steps"][i]["cfg"] for i in (0, -1)], [first, last])

    def test_ab2_euler_start_and_damping(self):
        pipe, p = fixture()
        opts = dict(grid="uniform", policy="full", cfg_scale=1, control_scale=1)
        euler = pipe.sample(p, **opts)
        for alpha in (0., .5, 1.):
            z = pipe.sample(p, **opts, solver="ab2", ab2_alpha=alpha)
            # Integral of sigma, one Euler error h²/2 for startup, five damped errors.
            self.assertAlmostEqual(float(z.mean()), -.5 - (6-5*alpha)/72, places=6)
            if not alpha:
                torch.testing.assert_close(z, euler)

    def test_ab2_skip_head_keeps_corrected_history(self):
        pipe, p = fixture()
        head = VelocityHead("scalar")
        with torch.no_grad():
            head.coeff[1] = 1.
        _, trace = pipe.sample(p, solver="ab2", head={3: head}, ab2_on_head=False,
                               collect_steps=True)
        a, b, c = trace["steps"][3:]
        torch.testing.assert_close(b["z"], a["z"] - a["h"] * a["v"])
        v = ab2_velocity(b["v"], a["v"], b["h"], a["h"])
        torch.testing.assert_close(c["z"], b["z"] - b["h"] * v)

    def test_diagnostics_and_zero_scale_still_count_calls(self):
        pipe, p = fixture()
        base = pipe.sample(p)
        z, info = pipe.sample(p, return_diagnostics=True)
        torch.testing.assert_close(base, z, atol=0, rtol=0)
        self.assertEqual(pipe.last_counts, (6, 2))
        self.assertEqual(info["probe_counts"], (4, 4))
        self.assertGreater(info["steps"][2]["velocity_delta_l2"], 0)
        self.assertAlmostEqual(info["steps"][2]["cosine"], 1., places=6)
        _, info = pipe.sample(p, policy="full", control_schedule=[.8]*4+[.4, 0],
                              return_diagnostics=True)
        self.assertEqual(pipe.last_counts, (6, 6))
        self.assertEqual(info["steps"][-1]["residual_l2"], 0.)

    def test_heads(self):
        pipe, p = fixture()
        a, b = VelocityHead("scalar"), VelocityHead("spatial_t", 4)
        with torch.no_grad():
            a.coeff[1] = 1
        z = pipe.sample(p, head=[a, b], head_steps=[0, 4])
        torch.testing.assert_close(z, pipe.sample(p, head=a, head_steps=[0]))
        self.assertFalse(torch.equal(z, pipe.sample(p)))
        torch.testing.assert_close(pipe.sample(p, head=b, head_steps=[2, 5]), pipe.sample(p))

    def test_invalid_options_fail_before_sampling(self):
        pipe, p = fixture()
        for kwargs in (dict(grid="bad"), dict(policy="bad"), dict(solver="bad"),
                       dict(cfg_schedule="bad"), dict(control_schedule=[.8]),
                       dict(cfg_scale=float("nan")), dict(ab2_alpha=-1),
                       dict(head_steps=[6]), dict(control_schedule=[.8]*5+[-1])):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                pipe.sample(p, **kwargs)
        self.assertEqual(pipe.pipe.controlnet.times, [])

    def test_legacy_text_key(self):
        self.assertEqual(
            str(text_key("test prompt")),
            "cache/phase2_text/d224bb5b3bb155057e3ac85270ac7eb74f7b4a30e83d972555c8537e21412597.safetensors",
        )




class StudyTests(unittest.TestCase):
    def test_crossed_variation(self):
        from scripts.diag_control_mechanism import variation
        # Mean 10, noise ±3, control ±2, interaction ±1
        parts = variation(torch.tensor([[[16., 10.], [8., 6.]]]).numpy())
        self.assertEqual(parts["noise"], 9)
        self.assertEqual(parts["control"], 4)
        self.assertEqual(parts["interaction"], 1)

    def test_panel(self):
        from scripts.step3_common import ref_jobs, baseline
        from scripts.eval_training_free import ARMS
        jobs = ref_jobs()
        self.assertEqual(len(jobs), 100)
        self.assertEqual([s for _, s in jobs[:4]], [110721, 111721, 110725, 111725])
        self.assertEqual(len(baseline(jobs)), 500)
        self.assertEqual(len(ARMS), 9)


class TeacherTests(unittest.TestCase):
    def test_teacher_then_student(self):
        pipe, p = fixture()
        before = pipe.sample(p)
        self.assertTrue(torch.isfinite(pipe.sample_teacher30(p)).all())
        self.assertEqual(pipe.last_counts, (30, 30))
        self.assertTrue(torch.equal(before, pipe.sample(p)))
        self.assertEqual(pipe.last_counts, (6, 2))


if __name__ == "__main__":
    unittest.main()
