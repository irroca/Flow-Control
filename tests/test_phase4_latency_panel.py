import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from phase4 import latency as lt
from phase4 import latency_panel as panel


class PanelTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        lock = root/"lock.json"
        lock.write_text("{}")
        (root/"conv.safetensors").write_bytes(b"fixture")
        self.enterContext(patch.multiple(lt, OUT=root, LOCK=lock, TRAIN=root, signature=lambda: {}))
        first = list(lt.jobs())[::2]
        self.paths = []
        for j, index in enumerate((20, 60, 100, 140, 180)):
            case, seed = first[index]
            arms = {a: dict(rgb=f"{4*j+k:064x}", calls=lt.CALLS[a],
                            sigmas=np.linspace(1, 0, lt.CALLS[a][0]+1).tolist())
                    for k, a in enumerate(lt.ARMS)}
            trace = dict(id=case["id"], seed=seed, arms=arms, lock=lt.digest(lock),
                         **{key: f"{j+1:064x}" for key in lt.HASHES})
            path = root/"trace"/f'{case["id"]}_{seed}.json'
            lt.write_json(path, trace)
            self.paths.append(path)
        self.groups, self.source = panel.inputs()
        self.dest = root/"panel"
        self.rows = []
        for j, pos, a in lt.bench.orders(lt.ARMS, 5, lt.SEED):
            trace = self.groups[j-1][2]
            durations = dict(split=j, move_conv=j+0.01*j, full=6-j, full30=j*5.)
            self.rows.append(dict(round=j, order=pos, index=panel.INDICES[j-1], arm=a,
                                  id=trace["id"], seed=trace["seed"], clients_before=1, clients_after=1,
                                  image_hash=trace["arms"][a]["rgb"], **dict(zip(lt.COUNTS, lt.CALLS[a])),
                                  seconds=durations[a], peak_gib=12.))

    def test_selection_and_input_reference_validation(self):
        self.assertEqual([x["index"] for x in self.source["panel"]], [20, 60, 100, 140, 180])
        self.assertEqual([x["seed"] for x in self.source["panel"]], [110741, 110781, 110821, 110861, 110901])
        self.assertEqual(len({x["id"] for x in self.source["panel"]}), 5)
        self.assertTrue(all(case["ref30"] for case, _, _ in self.groups))
        for key, value in (("calls", [6,2,1]), ("rgb", "broken"), ("sigmas", [1.]*30+[0.])):
            trace = json.loads(self.paths[-1].read_bytes())
            original = trace["arms"]["full30"][key]
            trace["arms"]["full30"][key] = value
            lt.write_json(self.paths[-1], trace)
            with self.subTest(key=key), self.assertRaises(ValueError):
                panel.inputs()
            trace["arms"]["full30"][key] = original
            lt.write_json(self.paths[-1], trace)

    def test_paired_summary_and_reject_invalid_records(self):
        result = {r["arm"]: r for r in panel.stats(self.rows, self.groups)}
        self.assertEqual(result["move_conv"]["n"], 5)
        self.assertAlmostEqual(result["move_conv"]["paired_delta_vs_split_ms"], 30.)
        self.assertAlmostEqual(result["split"]["paired_saving_vs_full30"], .8)
        self.assertAlmostEqual(result["split"]["speedup_vs_full30"], 5.)
        for rows in (self.rows[:-1], self.rows[::-1], self.rows+[self.rows[0]]):
            with self.assertRaises(ValueError):
                panel.stats(rows, self.groups)
        for key, bad in dict(index=60, id=self.rows[4]["id"], seed=110781, clients_after=2, image_hash="bad",
                             n_dit=0, n_control=-1, n_head=-1, seconds=-1).items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                panel.stats([dict(self.rows[0], **{key:bad}), *self.rows[1:]], self.groups)

    def mock_run(self):
        pipe = SimpleNamespace(transformer=torch.nn.Identity(), controlnet=torch.nn.Identity())
        head = torch.nn.Identity()
        measured = []

        def block(pipe, cfg, case, seed):
            return SimpleNamespace(case=case, seed=seed, z=torch.ones(1), size=1024)

        def measure(b, arm, head, trace, counters):
            self.assertEqual((b.case["id"], b.seed), (trace["id"], trace["seed"]))
            measured.append((b.seed, arm))
            row = next(r for r in self.rows if r["arm"] == arm and r["seed"] == b.seed)
            return {k: v for k, v in row.items() if k not in ("round", "order", "index")}

        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0"), patch("builtins.print"), \
                patch.object(panel.subprocess, "check_output", return_value="driver"), \
                patch.object(torch.cuda, "get_device_name", return_value="cpu fixture"), \
                patch.object(torch, "set_num_threads"), patch.object(panel.cv2, "setNumThreads"), \
                patch.multiple(lt, gpu_clients=lambda: 0, model=lambda: pipe, load_head=lambda *_: head,
                               load=lambda: ({"cfg": 4.5, "control": 0.8}, None), Block=block,
                               check_input_tensors=lambda *_: None, measure=measure):
            panel.benchmark(self.dest)
            with self.assertRaises(FileExistsError):
                panel.benchmark(self.dest)
        self.assertEqual(measured, [(110741, a) for a in lt.ARMS]+[(r["seed"], r["arm"]) for r in self.rows])
        for module in (pipe.transformer, pipe.controlnet, head):
            self.assertFalse(module._forward_pre_hooks)

    def test_only_first_photo_warmup_and_offline_provenance_check(self):
        self.mock_run()
        with (self.dest/"raw.csv").open(newline="") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 20)
        with patch("builtins.print"):
            panel.check(self.dest)
        env_path = self.dest/"environment.json"
        env = json.loads(env_path.read_bytes())
        self.assertEqual(len(env["warmup"]), 4)
        lt.write_json(env_path, dict(env, warmup=env["warmup"]*2))
        with self.assertRaisesRegex(ValueError, "warmup"):
            panel.check(self.dest)
        env["warmup"][0]["id"] = self.rows[-1]["id"]
        lt.write_json(env_path, env)
        with self.assertRaisesRegex(ValueError, "wrong group"):
            panel.check(self.dest)
        self.paths[-1].write_bytes(self.paths[-1].read_bytes()+b" ")
        with self.assertRaisesRegex(ValueError, "provenance"):
            panel.check(self.dest)

    def test_reject_corrupted_timing_and_recompute_summary(self):
        self.mock_run()
        path = self.dest/"summary.csv"
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        rows[0]["median_s"] = "9999"
        with path.open("w", newline="") as stream:
            for r in rows:
                lt.bench.append(stream, r)
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            panel.check(self.dest)
        env_path = self.dest/"environment.json"
        env = json.loads(env_path.read_bytes())
        env["files"]["summary.csv"] = lt.digest(path)
        lt.write_json(env_path, env)
        with self.assertRaises(AssertionError):
            panel.check(self.dest)


if __name__ == "__main__":
    unittest.main()
