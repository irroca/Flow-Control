"""Offline blinding and vote counting. No real responses or generated images needed."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from phase3.blind import ARMS, assign, build, identifier, summarize


class BlindTest(unittest.TestCase):
    def setUp(self):
        items = [dict(id=str(i), left=ARMS[i % 2], right=ARMS[1 - i % 2]) for i in range(32)]
        self.key = dict(study=identifier(items), items=items)
        self.answer = dict(study=self.key["study"], session="a" * 32,
                           votes=[dict(structure="left", text="right", appearance="tie"),
                                  dict(structure="right", text="skip"), *[{} for _ in range(30)]])

    def test_balanced_assignment(self):
        chosen = assign(20261213)
        self.assertEqual(chosen, assign(20261213))
        self.assertNotEqual(chosen, assign(20261214))
        self.assertEqual(len({case["id"] for case, _, _, _ in chosen}), 32)
        self.assertEqual(Counter((rep, arm) for _, _, rep, arm in chosen),
                         {(rep, arm): 8 for rep in (0, 1) for arm in ARMS})

    def test_count_with_missing_and_skip(self):
        counts = summarize(self.key, [self.answer])["counts"]
        self.assertEqual(counts["structure"], dict(conv=2, split=0, tie=0, skip=0, unanswered=30))
        self.assertEqual(counts["text"], dict(conv=0, split=1, tie=0, skip=1, unanswered=30))
        self.assertEqual(counts["appearance"], dict(conv=0, split=0, tie=1, skip=0, unanswered=31))
        second = dict(self.answer, session="b" * 32)
        report = summarize(self.key, [self.answer, second])
        self.assertEqual(report["sessions"], 2)
        self.assertEqual(report["counts"]["structure"]["conv"], 4)

    def test_reject_bad_or_duplicate_exports(self):
        for batch in ([], [self.answer, self.answer], [dict(self.answer, session="bad")],
                      [dict(self.answer, study="other")], [dict(self.answer, votes=[{}] * 31)],
                      [dict(self.answer, votes=[{"typo": "left"}] * 32)],
                      [dict(self.answer, votes=[{"text": "conv"}] * 32)],
                      [dict(self.answer, votes=[{"text": "unanswered"}] * 32)]):
            with self.assertRaises(ValueError):
                summarize(self.key, batch)
        self.key["items"][1]["left"] = "conv"
        with self.assertRaises(ValueError):
            summarize(self.key, [self.answer])

    def test_anonymous_public_files(self):
        case = dict(id="secret_photo", prompt="a tree </script> in a field")
        plan = dict(name="secret_plan", split="test", replicas=2, arms=list(ARMS))
        pair = [Image.new("RGB", (32, 32), color) for color in ("red", "blue")]
        for image in pair:
            image.info["icc_profile"] = b"secret"
        rows = [dict(image_hash=arm) for arm in ARMS[::-1]]
        source = np.zeros((32, 32, 3), np.uint8)
        with TemporaryDirectory() as work, patch("phase3.blind.assign", return_value=[(case, 42, 1, "split")]), \
                patch("phase3.score.inputs", return_value=(rows, pair, source)) as check:
            out = Path(work)
            build(plan, 20261213, out)
            self.assertEqual(check.call_args.args[-1], ("split", "conv"))
            public = out / "public"
            key = json.loads((out / "key.json").read_text())
            self.assertEqual(key["study"], identifier(key["items"]))
            item = key["items"][0]
            self.assertEqual((item["left"], item["right"]), ("split", "conv"))
            html = (public / "index.html").read_text()
            self.assertIn(key["study"], html)
            for name in ("secret", "20261213", "conv", "split", "tree </script>"):
                self.assertNotIn(name, html)
            self.assertEqual({str(p.relative_to(public)) for p in public.rglob("*") if p.is_file()},
                             {"index.html", "images/0_left.png", "images/0_right.png", "images/0_edge.png"})
            for side in ("left", "right", "edge"):
                path = public / "images" / f"0_{side}.png"
                self.assertEqual(sha256(path.read_bytes()).hexdigest(), item["files"][side])
                with Image.open(path) as im:
                    im.load()
                    self.assertEqual(im.size, (512, 512))
                    self.assertFalse(im.info)
                    if side != "edge":
                        self.assertEqual(im.getpixel((0, 0)), pair[side == "right"].getpixel((0, 0)))


if __name__ == "__main__":
    unittest.main()
