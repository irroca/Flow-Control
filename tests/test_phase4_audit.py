"""Offline tests of the read-only phase 4 audit. All generated files are temporary."""
from copy import deepcopy
import csv
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from phase4 import audit as a
from phase4.design import arms, CALLS, jobs


def hash_text(s):
    return sha256(s.encode()).hexdigest()


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = list(jobs())
        cls.key = a.verify_lock()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.out, self.runs = base / "results", base / "raw"
        for folder in ("trace", "sheets", "scores"):
            (self.out / folder).mkdir(parents=True)
        self.case, self.seed = self.plan[0]

    def group(self, case, seed, pixels=False):
        stem = f'{case["id"]}_{seed}'
        methods = arms(case)
        op = {k: CALLS[k] for k in methods if k not in ("move", "move_conv")}
        op["pair"] = [6, 2, 1]
        inputs = {k: hash_text(k + (stem if k in a.HASHES[:2] else case["id"])) for k in a.HASHES}
        trace = dict(id=case["id"], seed=seed, lock=a.PIN, physical_calls=op, arms={}, **inputs)
        png, rows = {}, []
        for arm in methods:
            n, k, h = CALLS[arm]
            if pixels:
                folder = self.runs / case["id"] / str(seed)
                folder.mkdir(exist_ok=True, parents=True)
                im = Image.new("RGB", (1024, 1024), "slategray")
                im.save(folder / (arm + ".png"))
                rgb = a.digest(im.tobytes())
                png[arm] = a.file_hash(folder / (arm + ".png"))
            else:
                rgb = hash_text(stem + arm)
                png[arm] = hash_text(arm + stem)
            row = dict(id=case["id"], seed=seed, arm=arm, image_hash=rgb, n_dit=n, n_control=k, **inputs)
            meta = (json.dumps(dict(row, lock=a.PIN, n_head=h), indent=1) + "\n").encode()
            if pixels:
                (folder / (arm + ".json")).write_bytes(meta)
            trace["arms"][arm] = dict(calls=list(CALLS[arm]), rgb=rgb, metadata=a.digest(meta),
                                      sigmas=list(a.SIGMAS[arm]))
            rows.append(dict(row, split="test", **dict.fromkeys(a.METRICS, .25)))
        raw = json.dumps(trace).encode()
        (self.out / "trace" / (stem + ".json")).write_bytes(raw)
        sheet = self.out / "sheets" / (stem + ".jpg")
        sheet.write_bytes(stem.encode())  # Only the JPEG byte digest is audited.
        cache = dict(source=dict(trace=a.digest(raw), scoring=self.key, case=a.json_hash(case), png=png),
                     rows_sha256=a.json_hash(rows), rows=rows, sheet=a.file_hash(sheet))
        (self.out / "scores" / (stem + ".json")).write_text(json.dumps(cache))
        return trace, cache, sheet

    def run_audit(self, **kw):
        return a.audit(out=self.out, runs=self.runs, **kw)

    def test_complete_and_csv_mismatch(self):
        table = self.out / "rows.csv"
        with table.open("w", newline="") as f:
            writer = csv.DictWriter(f, sorted(a.FIELDS))
            writer.writeheader()
            for case, seed in self.plan:
                writer.writerows(self.group(case, seed)[1]["rows"])
        report = self.run_audit(workers=5)
        self.assertEqual(report["status"], "complete")
        self.assertEqual((report["trace_groups"], report["score_groups"], report["full30_groups"]), (400, 400, 100))
        self.assertEqual((report["generated"], report["score_rows"], report["csv_rows"]), (1700, 1700, 1700))
        self.assertEqual(report["physical_calls"], dict(dit=10200, control=7000, head=400))
        table.write_text(table.read_text().replace("0.25", "0.125", 1))
        with self.assertRaisesRegex(ValueError, "CSV mismatch"):
            self.run_audit()

    def test_partial_and_pending(self):
        self.group(self.case, self.seed)
        self.group(*self.plan[1])
        next((self.out / "scores").glob("*.json")).unlink()
        report = self.run_audit(partial=True)
        self.assertEqual(report["status"], "partial")
        self.assertEqual((report["trace_groups"], report["score_groups"], report["csv_rows"]), (2, 1, 0))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.run_audit()
        (self.out / "trace" / "extra.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "orphaned"):
            self.run_audit(partial=True)

    def test_corrupt_trace(self):
        trace, _, _ = self.group(self.case, self.seed)
        for mutate in (lambda t: t.update(lock="bad"),
                       lambda t: t["physical_calls"].update(pair=[12, 4, 1]),
                       lambda t: t["arms"]["move_conv"].update(calls=[6, 2, 0]),
                       lambda t: t["arms"]["split"].update(sigmas=a.SIGMAS["full"]),
                       lambda t: t["arms"]["full30"].update(metadata="0" * 64),
                       lambda t: t.update(noise_hash="1" * 64)):
            changed = deepcopy(trace)
            mutate(changed)
            with self.assertRaises(ValueError):
                a.check_trace(self.case, self.seed, changed)

    def test_derived_sources_and_metric_corruption(self):
        trace, score, sheet = self.group(self.case, self.seed)
        source = score["source"]["trace"]
        for key in ("trace", "scoring", "case"):
            bad = deepcopy(score)
            bad["source"][key] = "a" * 64
            with self.assertRaisesRegex(ValueError, "source"):
                a.check_scores(self.case, trace, source, bad, self.key, sheet)
        for key, val, rehash in (("net_f1", .125, False), ("arm", "full", True),
                                 ("image_hash", "f" * 64, True), ("text_hash", "a" * 64, True)):
            bad = deepcopy(score)
            bad["rows"][0][key] = val
            if rehash:
                bad["rows_sha256"] = a.json_hash(bad["rows"])
            with self.assertRaises(ValueError):
                a.check_scores(self.case, trace, source, bad, self.key, sheet)
        sheet.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Sheet mismatch"):
            self.run_audit(partial=True)

    def test_pixels_and_raw_sidecars(self):
        trace, score, _ = self.group(self.case, self.seed, pixels=True)
        folder = self.runs / self.case["id"] / str(self.seed)
        result = self.run_audit(pixels=True, partial=True)
        self.assertEqual(result["verified_raw_png"], 5)
        self.assertEqual(result["trace_score_sha256"], self.run_audit(partial=True, workers=1)["trace_score_sha256"])
        Image.new("RGB", (1024, 1024), "navy").save(folder / "split.png")
        with self.assertRaisesRegex(ValueError, "PNG file changed"):
            a.check_pixels(folder, trace, score)
        with self.assertRaisesRegex(ValueError, "Decoded RGB"):
            a.check_pixels(folder, trace, None)
        (folder / "split.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "metadata"):
            a.check_pixels(folder, trace, None)

    def test_lock_and_input_reuse(self):
        with patch.object(a, "PIN", "0" * 64), self.assertRaisesRegex(ValueError, "lock"):
            a.verify_lock()
        traces = [self.group(*job)[0] for job in self.plan[:2]]
        for h in a.HASHES:
            changed = deepcopy(traces)
            changed[1][h] = changed[0][h] if h in a.HASHES[:2] else "f" * 64
            with self.assertRaisesRegex(ValueError, h):
                a.check_inputs(changed)


if __name__ == "__main__":
    unittest.main()
