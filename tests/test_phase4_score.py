import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from phase4 import score
from phase4.design import arms, CALLS


def plan():
    cases = [dict(id=f"case{i}", split="test", ref30=i%4==0, prompt="A striped box")
             for i in range(200)]
    return [(c, i+1000*r, arms(c)) for i,c in enumerate(cases) for r in (0,1)]


class ScoreTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.out, self.run = root/"results", root/"outputs"
        env = patch.multiple(score, OUT=self.out, RUN=self.run)
        env.start()
        self.addCleanup(env.stop)
        for name in ("trace","scores","sheets"):
            (self.out/name).mkdir(parents=True)

    def make_group(self, job):
        c,seed,methods = job
        folder = self.run/c["id"]/str(seed)
        folder.mkdir(parents=True)
        rgb = np.zeros((1024,1024,3),dtype=np.uint8)
        rgb[80:610,110:600,:] = 255
        image = Image.fromarray(rgb)
        ref = folder/"input.png"
        image.save(ref)
        c.update(image=str(ref), sha256=score.digest(ref))
        trace = dict(id=c["id"],seed=seed,arms={},lock="fixed",**{k:k for k in score.HASHES})
        for a in methods:
            image.save(folder/(a+".png"))
            record = {k:trace[k] for k in ("id","seed",*score.HASHES)}
            record.update(arm=a,image_hash=sha256(image.tobytes()).hexdigest(),
                          n_dit=CALLS[a][0],n_control=CALLS[a][1])
            path = folder/(a+".json")
            path.write_text(json.dumps(record))
            trace["arms"][a] = dict(rgb=record["image_hash"],calls=CALLS[a],metadata=score.digest(path))
        marker = self.out/"trace"/f"{c['id']}_{seed}.json"
        marker.write_text(json.dumps(trace))
        return marker,trace

    @staticmethod
    def processor(**kwargs):
        return {"count":len(kwargs["images"])}

    @staticmethod
    def model(count):
        return SimpleNamespace(image_embeds=torch.tensor([[1.,0.]]*count),text_embeds=torch.tensor([[1.,0.]]))

    def test_uncommitted_and_incomplete_do_not_publish(self):
        with patch.object(score,"model_cpu",side_effect=AssertionError("unneeded model")):
            self.assertIsNone(score.process(plan()[0],"key",[]))
            self.assertFalse(score.run(plan()))
        self.assertFalse((self.out/"rows.csv").exists())
        with self.assertRaises(ValueError):
            score.validate_plan(plan()[:-1])
        p = plan()
        p[1] = p[0]
        with self.assertRaises(ValueError):
            score.validate_plan(p)

    def test_metrics_layout_and_cache_identity(self):
        for job in (plan()[0],plan()[2]):
            c,seed,methods = job
            marker,trace = self.make_group(job)
            models = [self.processor,self.model]
            rows,_,_ = score.process(job,"v1",models)
            self.assertEqual([r["arm"] for r in rows], methods)
            self.assertTrue(all(r["siglip"]==r["f1"]==1 and r["net_512"]>0 for r in rows))
            path = self.out/"sheets"/f"{c['id']}_{seed}.jpg"
            with Image.open(path) as im:
                self.assertEqual(im.size,(310*(1+len(methods))+14,400))
                for j in range(1,len(methods)+1):
                    self.assertGreater(im.getpixel((12+310*j+80,im.height-336+80))[0],240)
            with patch.object(score,"model_cpu",side_effect=AssertionError("cache miss")):
                self.assertEqual(score.process(job,"v1",[])[0],rows)
            with patch.object(score,"model_cpu",return_value=models) as model:
                score.process(job,"v2",[])
                self.assertEqual(model.call_count,1)
                marker.write_text(json.dumps(trace,indent=2))
                score.process(job,"v2",[])
                self.assertEqual(model.call_count,2)
            trace["arms"]["move"]["rgb"]="bad"
            marker.write_text(json.dumps(trace))
            with self.assertRaisesRegex(ValueError,"Inconsistent trace"):
                score.process(job,"v2",models)
            trace["arms"]["split"]["metadata"]="bad"
            marker.write_text(json.dumps(trace))
            with self.assertRaisesRegex(ValueError,"Changed metadata"):
                score.process(job,"v2",models)

    def test_watch_and_full_order(self):
        p = plan()
        waiting = [True]
        def complete(job,key,models):
            case,seed,methods = job
            if seed==0 and waiting:
                return None
            return ([dict(id=case["id"],seed=seed,arm=a) for a in methods],"trace","lock")
        with patch.object(score,"process",side_effect=complete), patch.object(score,"digest",return_value="trace"), \
                patch.object(score.time,"sleep",side_effect=lambda _:waiting.clear()) as pause, patch("builtins.print"):
            self.assertTrue(score.run(p,watch=True))
            self.assertEqual(pause.call_count,1)
        with (self.out/"rows.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows),1700)
        self.assertEqual([(r["id"],int(r["seed"]),r["arm"]) for r in rows],
                         [(c["id"],seed,a) for c,seed,methods in p for a in methods])
        self.assertFalse((self.out/"rows.csv.tmp").exists())


if __name__=="__main__":
    unittest.main()
