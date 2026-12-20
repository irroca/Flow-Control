import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from flow_control import cli


class CliTests(unittest.TestCase):
    def test_presets(self):
        self.assertEqual(cli.PRESETS["move_lora_ab2"]["ab2_alpha"], .25)
        self.assertEqual(cli.PRESETS["move_ab2_damped"]["ab2_alpha"], .5)
        self.assertFalse(cli.PRESETS["move_ab2_conv"]["ab2_on_head"])
        self.assertEqual(cli.PRESETS["move_conv_retrain"]["head_steps"], (5,))
        self.assertEqual(cli.PRESETS["split"]["grid"], "split")
        self.assertEqual(cli.PRESETS["move_lora"]["solver"], "euler")

    def test_doctor(self):
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(cli.main(["doctor"]), 0)
        self.assertTrue(json.loads(output.getvalue())["ok"])

    def test_corrupt_summary(self):
        with patch.object(cli, "SUMMARY", ""), redirect_stdout(io.StringIO()):
            self.assertEqual(cli.doctor(), 1)

    @patch.object(cli, "FlowControlPipeline")
    def test_sample(self, factory):
        for arm, counts in (("move", (6, 2)), ("full", (6, 6)), ("full30", (30, 30))):
            pipe = factory.return_value
            pipe.last_counts = counts
            with redirect_stdout(io.StringIO()) as output:
                cli.main(["sample", "--image", "in.jpg", "--prompt", "bird", "--out", "out.png",
                          "--preset", arm])
            self.assertEqual(json.loads(output.getvalue())["counts"], list(counts))
            pipe.prepare.assert_called_with(dict(image="in.jpg", prompt="bird"), 110721)
            method = pipe.sample_teacher30 if arm == "full30" else pipe.sample
            method.return_value.save.assert_called_with("out.png")

    @patch.object(cli, "FlowControlPipeline")
    def test_default_and_bad_counts(self, factory):
        pipe = factory.return_value
        args = ["sample", "--image", "in.jpg", "--prompt", "bird", "--out", "out.png"]
        with patch.object(Path, "is_file", return_value=True), redirect_stdout(io.StringIO()):
            pipe.last_counts = (6, 6)
            with self.assertRaises(RuntimeError):
                cli.main(args)
            pipe.sample.return_value.save.assert_not_called()
            pipe.last_counts = (6, 2)
            cli.main(args)
        factory.assert_called_with(device="cuda", adapter_path=cli.ADAPTER)
        pipe.sample.assert_called_with(pipe.prepare.return_value, grid="move", policy="hold",
                                       solver="ab2", ab2_alpha=.25, cfg_scale=4.5, control_scale=.8)

    def test_optional_adapter(self):
        exists = Path.exists
        with patch.object(Path, "exists", lambda p: p.suffix != ".safetensors" and exists(p)):
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(cli.doctor(), 0)
            self.assertEqual(json.loads(output.getvalue())["adapter"], "skipped")
