"""Check P0 assignment and archive integrity without any ratings or inference."""
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image, PngImagePlugin

from phase3 import blind as prior
from phase4 import audit, blind, design


def fixture(root):
    """Construct a complete scored-image-free panel of synthetic native PNGs and traces."""
    source = root / "photo.png"
    image = Image.new("RGB", (800, 600), "white")
    image.paste("black", (200, 140, 580, 290))
    image.save(source)
    cases = [dict(id=f"private_photo_{i}", prompt=f"Example </script> {i}", image=str(source),
                  sha256=audit.file_hash(source), split="test", ref30=i % 4 == 0) for i in range(200)]
    examples = {}
    for arm, color in zip(blind.ARMS, ("red", "blue")):
        payload = BytesIO()
        im = Image.new("RGB", (1024, 1024), color)
        annotations = PngImagePlugin.PngInfo()
        annotations.add_text("comment", f"private {arm}")
        im.save(payload, format="PNG", pnginfo=annotations)
        examples[arm] = (payload.getvalue(), audit.digest(im.tobytes()))
    traces = design.OUT / "trace"
    traces.mkdir(parents=True)
    with patch.object(design, "cases", return_value=cases):
        for case, seed, _, _ in blind.assign():
            folder = design.RUNS / case["id"] / str(seed)
            folder.mkdir(parents=True)
            calls = dict(split=[6, 2, 0], pair=[6, 2, 1], full=[6, 6, 0])
            if case["ref30"]:
                calls["full30"] = [30, 30, 0]
            trace = dict(id=case["id"], seed=seed, lock=audit.PIN, arms={}, physical_calls=calls,
                         **{h: audit.digest(f"{seed}/{h}".encode()) for h in audit.HASHES})
            for arm in design.arms(case):
                rgb = examples[arm][1] if arm in examples else "e" * 64
                info = dict(rgb=rgb, calls=design.CALLS[arm], sigmas=audit.SIGMAS[arm])
                trace["arms"][arm] = info
                raw = (json.dumps(audit.metadata(trace, arm), indent=1) + "\n").encode()
                info["metadata"] = audit.digest(raw)
                if arm in examples:
                    (folder / f"{arm}.png").write_bytes(examples[arm][0])
                    (folder / f"{arm}.json").write_bytes(raw)
            (traces / f'{case["id"]}_{seed}.json').write_text(json.dumps(trace))
    return cases


class Phase4BlindTest(unittest.TestCase):
    def test_fixed_subset_and_balance(self):
        cases = design.cases()
        expected = [cases[int((j + 0.5) * 200 / 32)]["id"] for j in range(32)]
        chosen = blind.assign()
        self.assertEqual(chosen, blind.assign())
        self.assertCountEqual([case["id"] for case, *_ in chosen], expected)
        self.assertNotEqual([c["id"] for c, *_ in chosen], expected)
        self.assertEqual(Counter((rep, arm) for _, _, rep, arm in chosen),
                         {(rep, arm): 8 for rep in (0, 1) for arm in ("move_conv", "split")})
        self.assertEqual(blind.SEED, 210631)
        for case, seed, replica, _ in chosen:
            self.assertEqual(seed, design.SEED + cases.index(case) + 1000 * replica)
        self.assertEqual(prior.ARMS, ("conv", "split"))

    def test_private_native_images_and_archive_checks(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.multiple(design, OUT=root / "data", RUNS=root / "runs"), patch.object(audit, "verify_lock"):
                cases = fixture(root)
                out = design.OUT / "blind"
                with patch.object(design, "cases", return_value=cases):
                    key = blind.build(out)
                    self.assertEqual(key, blind.verify(out, pixels=True))
                    public = out / "public"
                    self.assertEqual(len(list((public / "images").glob("*.png"))), 96)
                    html = (public / "index.html").read_text()
                    self.assertIn(key["study"], html)
                    for token in ("move_conv", "split", "private_photo", "210631", "Example </script>"):
                        self.assertNotIn(token, html)
                    for i, item in enumerate(key["items"]):
                        for side in ("left", "right"):
                            with Image.open(public / "images" / f"{i}_{side}.png") as im:
                                self.assertEqual(im.size, (512, 512))
                                self.assertFalse(im.info)
                                rgb = (255, 0, 0) if item[side] == "move_conv" else (0, 0, 255)
                                self.assertEqual(im.getpixel((10, 10)), rgb)
                    # Offline verification needs no model, original PNG, rating, sheet or score table.
                    with patch.object(design, "RUNS", root / "absent"):
                        self.assertEqual(blind.verify(out), key)
                    with self.assertRaisesRegex(ValueError, "No responses"):
                        blind.summarize(key, [])
                    self.assertEqual(prior.ARMS, ("conv", "split"))
                    altered = json.loads((out / "key.json").read_bytes())
                    altered["items"][0]["replica"] ^= 1
                    altered["study"] = prior.identifier(altered["items"])
                    with self.assertRaisesRegex(ValueError, "Unexpected pair"):
                        blind.summarize(altered, [])

                    first = key["items"][0]
                    native = design.RUNS / first["id"] / str(first["seed"])
                    trace = design.OUT / "trace" / f'{first["id"]}_{first["seed"]}.json'
                    forged = json.loads(trace.read_bytes())
                    forged["condition_hash"] = "0" * 64
                    for path, replacement, pixels in (
                        (trace, json.dumps(forged).encode(), False),
                        (public / "index.html", b"substitute", False),
                        (public / "images/0_left.png", b"bad", False),
                        (native / "split.json", b"{}", True),
                        (native / "split.png", (native / "move_conv.png").read_bytes(), True),
                        (root / "photo.png", b"altered", True),
                    ):
                        with self.subTest(path=path):
                            original = path.read_bytes()
                            path.write_bytes(replacement)
                            with self.assertRaises(ValueError):
                                blind.verify(out, pixels=pixels)
                            path.write_bytes(original)
                    (public / "leak.json").write_text("{}")
                    with self.assertRaisesRegex(ValueError, "Unexpected or missing files"):
                        blind.verify(out)


if __name__ == "__main__":
    unittest.main()
