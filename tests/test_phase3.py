import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from safetensors.torch import save_file
from phase3.data import jobs
from phase3.core import average,digest
from phase3.learner import Head, KEYS, features, correct, load_head, residual
from phase3.train import least_squares
from phase3.references import identity,LOCK


class StudentTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(971)
        self.x={k:torch.randn(3,16,7,8) for k in KEYS}
        self.f=features(self.x)

    def test_trajectory_sign_and_average(self):
        z=self.x["z"]
        b=SimpleNamespace(ss=[.5,.1])
        with patch("phase3.core.field",side_effect=lambda b,z,t,r:(z,None)):
            v=average(b,z,0,z,parts=4)
        # dz/dsigma = z, decreasing sigma. Four Euler steps multiply by 0.9^4.
        torch.testing.assert_close(z-.4*v,z*.9**4)
        x=dict(self.x,held4=v)
        torch.testing.assert_close(x["v"]+residual(x,"held4"),v)

    def test_identity_and_no_targets(self):
        extra=dict(self.x,held4=torch.full_like(self.x["v"],float("nan")),fresh1=None)
        self.assertTrue(torch.equal(features(extra),self.f))
        for kind in ("scalar","point","spatial"):
            self.assertTrue(torch.equal(correct(Head(kind,8),extra),self.x["v"]))
        self.assertEqual(sum(p.numel() for p in Head("spatial").parameters()),87808)

    def test_linear_solvers(self):
        reference=Head("scalar")
        reference.coeff.data.copy_(torch.tensor([.25,-.1,.07,.3,-.2]))
        y=reference(self.f).detach()
        for kind in ("scalar","point"):
            net=Head(kind)
            least_squares(net,self.f,y)
            torch.testing.assert_close(net(self.f),y,atol=2e-6,rtol=1e-5)

    def test_reload_and_refuse_bad_digest(self):
        with tempfile.TemporaryDirectory() as d,patch("phase3.learner.TRAIN",Path(d)):
            path=Path(d)/"test.safetensors"
            net=Head("spatial",8)
            torch.nn.init.normal_(net.net[-1].weight)
            save_file(net.state_dict(),str(path))
            path.with_suffix(".json").write_text(json.dumps(dict(arm="test",kind="spatial",
                width=8,weights_sha256=digest(path))))
            torch.testing.assert_close(load_head("test")(self.f),net(self.f))
            path.write_bytes(b"broken")
            with self.assertRaises(ValueError): load_head("test")

    def test_no_photo_overlap(self):
        ids=[{c["id"] for c,_ in jobs(s)} for s in ("train","val","test")]
        self.assertEqual([len(s) for s in ids],[48,8,32])
        self.assertEqual(len(set.union(*ids)),88)
        self.assertEqual(len(set(seed for _,seed in jobs("test",2))),64)

    @unittest.skipUnless(LOCK.exists() and Path("results/phase3/train/conv.json").is_file(),"requires sealed study")
    def test_frozen_study(self):
        self.assertEqual(identity(),json.loads(LOCK.read_bytes()))


if __name__=="__main__": unittest.main()

