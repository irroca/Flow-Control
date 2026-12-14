import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from diffusers import FlowMatchEulerDiscreteScheduler

from phase4 import latency as lt


class CPUGrid(FlowMatchEulerDiscreteScheduler):
    def set_timesteps(self, n, device=None):
        super().set_timesteps(n, device="cpu")


class TimingTests(unittest.TestCase):
    @staticmethod
    def fixture():
        trace = dict(id="sample",seed=110721,arms={a:dict(rgb=str(j)*64,calls=lt.CALLS[a])
                                                  for j,a in enumerate(lt.ARMS)})
        rows = []
        durations = dict(split=3.,move_conv=3.01,full=4.,full30=20.)
        for j,pos,a in lt.bench.orders(lt.ARMS,lt.ROUNDS,lt.SEED):
            rows.append(dict(round=j,order=pos,arm=a,id="sample",seed=110721,
                             clients_before=1,clients_after=1,image_hash=trace["arms"][a]["rgb"],
                             **dict(zip(lt.COUNTS,lt.CALLS[a])),seconds=durations[a],peak_gib=12.))
        return trace,rows

    def test_five_complete_rounds_and_invalid_records(self):
        trace,rows = self.fixture()
        self.assertEqual(len(rows),20)
        result = {r["arm"]:r for r in lt.stats(rows,trace)}
        self.assertAlmostEqual(result["full"]["speedup_vs_full30"],5.)
        self.assertAlmostEqual(result["move_conv"]["paired_delta_vs_split_ms"],10.)
        self.assertAlmostEqual(result["split"]["paired_saving_vs_full"],.25)
        for invalid in (rows[:-1],rows[::-1],rows+[rows[0]]):
            with self.assertRaises(ValueError):
                lt.stats(invalid,trace)
        for key,bad in dict(n_dit=0,n_control=0,n_head=4,clients_before=0,clients_after=2,
                            peak_gib=float("inf"),seconds=float("nan"),image_hash="bad",seed=-1).items():
            with self.subTest(key=key),self.assertRaises(ValueError):
                lt.stats([dict(rows[0],**{key:bad}),*rows[1:]],trace)

    def test_check_without_cuda_and_reject_modified_report(self):
        trace,rows = self.fixture()
        source = dict(case=trace["id"],seed=trace["seed"],lock="test")
        with TemporaryDirectory() as tmp, patch.object(lt,"inputs",return_value=({},110721,trace,source)):
            dest = Path(tmp)
            for name,data in (("raw.csv",rows),("summary.csv",lt.stats(rows,trace))):
                with (dest/name).open("w",newline="") as f:
                    w = csv.DictWriter(f,fieldnames=list(data[0]))
                    w.writeheader()
                    w.writerows(data)
            env = dict(**source,status="complete",warmup=[next(r for r in rows if r["arm"]==a) for a in lt.ARMS],
                       files={p.name:lt.digest(p) for p in dest.glob("*.csv")})
            (dest/"environment.json").write_text(json.dumps(env))
            with patch("builtins.print"):
                lt.check(dest)
            (dest/"summary.csv").write_text("modified")
            with self.assertRaisesRegex(ValueError,"hash mismatch"):
                lt.check(dest)

    def test_full30_resets_stale_grid_and_uses_native_cfg_order(self):
        # Real FlowMatchEulerDiscreteScheduler on CPU. The nonlinear toy networks
        # distinguish fresh from stale residuals and have different CFG branches.
        seen = []
        def control(**kw):
            seen.append("control")
            z = kw["hidden_states"]
            return (kw["conditioning_scale"]*(z.square()+kw["controlnet_cond"]),)
        def transformer(**kw):
            seen.append("dit")
            z = kw["hidden_states"]
            return (.1*z+.2*kw["block_controlnet_hidden_states"]+kw["encoder_hidden_states"],)
        pipe = SimpleNamespace(controlnet=control,transformer=transformer,scheduler=CPUGrid(shift=3.))
        pipe.scheduler.set_timesteps(6)
        pipe.scheduler.sigmas[-2] = pipe.scheduler.sigmas[-3]/2
        b = SimpleNamespace(pipe=pipe,z=torch.tensor([[.4]]),tokens=torch.tensor([[-.1],[.02]]),
                            c=torch.tensor([[.1],[.2]]),ctext=None,cpool=None,pooled=None,cfg={"control":.8,"cfg":4.5})
        with patch.object(lt,"decode",side_effect=lambda b,z:z):
            ours = lt.run_arm(b,"full30",None)
        self.assertEqual(seen,["control","dit"]*30)
        grid = CPUGrid(shift=3.)
        grid.set_timesteps(30)
        expected = b.z.clone()
        for t in grid.timesteps:
            z = torch.cat([expected]*2)
            residual = control(hidden_states=z,conditioning_scale=.8,controlnet_cond=b.c)[0]
            raw = transformer(hidden_states=z,block_controlnet_hidden_states=residual,encoder_hidden_states=b.tokens)[0]
            neg,pos = raw.chunk(2)
            expected = grid.step(neg+4.5*(pos-neg),t,expected,return_dict=False)[0]
        self.assertTrue(torch.equal(ours,expected))
        self.assertTrue(torch.equal(grid.sigmas,pipe.scheduler.sigmas))

    def test_measure_checks_independent_forwards_and_pixels(self):
        trace,_ = self.fixture()
        image = Image.fromarray(np.arange(48,dtype=np.uint8).reshape(4,4,3))
        grid = torch.tensor([1.,.5,0.])
        b = SimpleNamespace(tensors={"stale":1},pipe=SimpleNamespace(scheduler=SimpleNamespace(sigmas=grid)),
                            case={"id":"sample"},seed=110721,size=4,z=grid,c=grid,tokens=grid,pooled=grid)
        b.hashes = {k:lt.sha(grid) for k in lt.HASHES}
        trace.update(b.hashes)
        trace["arms"]["full30"].update(rgb=lt.rgb_hash(image),sigmas=grid.tolist())
        counters = [0,0,0]
        def generate(*_):
            self.assertFalse(b.tensors)
            self.assertEqual(counters,[0,0,0])
            counters[:] = [30,30,0]
            return image
        with patch.object(lt,"run_arm",side_effect=generate),patch.object(lt,"gpu_clients",return_value=1), \
                patch.multiple(torch.cuda,synchronize=lambda:None,reset_peak_memory_stats=lambda:None,
                               max_memory_allocated=lambda:2**30):
            row = lt.measure(b,"full30",None,trace,counters)
            self.assertEqual(row["peak_gib"],1.)
            trace["arms"]["full30"]["rgb"] = "bad"
            with self.assertRaisesRegex(ValueError,"RGB mismatch"):
                lt.measure(b,"full30",None,trace,counters)


if __name__=="__main__":
    unittest.main()
