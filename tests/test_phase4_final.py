import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts import eval_phase4_final as final


class FinalPanelTests(unittest.TestCase):
    def test_panel(self):
        cases = json.loads(Path("data/phase4/cases.json").read_bytes())
        jobs = list(final.plan(cases))
        self.assertEqual(len({(c["id"], s) for c, s, _ in jobs}), 400)
        self.assertEqual(sum("full30" in arms for _, _, arms in jobs), 100)
        self.assertEqual(len(set(final.MAIN)), 9)
        self.assertNotIn("full30", final.MAIN)
        self.assertEqual(final.BASE[final.DAMPED], dict(solver="ab2", ab2_alpha=.5))
        self.assertEqual(final.BASE["move_ab2_conv"],
                         dict(head_steps=[5], solver="ab2", ab2_alpha=.5, ab2_on_head=False))
        self.assertEqual(final.BASE["move_conv_retrain"], dict(head_steps=[5]))
        self.assertEqual(final.LORA["move_lora"]["solver"], "euler")
        self.assertEqual(final.LORA["move_lora_ab2"]["ab2_alpha"], .25)

    def test_reuse_requires_paired_inputs_budget_and_rgb(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            arm = final.DAMPED
            options = final.BASE[arm]
            inputs = {"noise_hash": "abc"}
            args = folder, arm, inputs, options
            self.assertIsNone(final.verified(*args))
            image = Image.new("RGB", (1024, 1024), "green")
            image.save(folder / f"{arm}.png")
            meta = dict(tag=dict(inputs=inputs, options=options, head=None),
                        n_dit=6, n_control=2, image_hash=final.common.digest(image))
            path = folder / f"{arm}.json"
            final.common.write_json(path, meta)
            self.assertEqual(final.verified(*args), meta["image_hash"])
            with self.assertRaises(ValueError):
                final.verified(folder, arm, {}, options)
            for change in (dict(n_control=6), dict(image_hash="wrong")):
                final.common.write_json(path, meta | change)
                with self.assertRaises(ValueError):
                    final.verified(*args)
