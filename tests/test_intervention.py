import unittest
from types import SimpleNamespace
import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from phase2.tail import split_last
from phase2.intervene import edit
from phase2.colors import match_scores

class Interventions(unittest.TestCase):
    def test_edit(self):
        self.assertEqual(edit('Green Train near a River.'),'Yellow Train near a River.')
        self.assertEqual(edit('A man in a blue suit.'),'A man in a red suit.')
        for text in ['An orange fruit','A red and blue tie','A building','Greenhouse']:
            self.assertIsNone(edit(text))
    def test_direction(self):
        x=match_scores(.2,.1,.21,.2)
        self.assertEqual((x['both_hit'],x['delta_positive']),(0,1))
        self.assertAlmostEqual(x['delta'],.09)
        self.assertEqual(match_scores(.3,.1,.1,.2)['both_hit'],1)
    def test_split(self):
        scheduler=FlowMatchEulerDiscreteScheduler(shift=3)
        setup=scheduler.set_timesteps
        scheduler.set_timesteps=lambda n,device=None: setup(n,device='cpu')
        scheduler.set_timesteps(6)
        block=SimpleNamespace(pipe=SimpleNamespace(scheduler=scheduler),ss=scheduler.sigmas.tolist(),tensors={})
        before=scheduler.timesteps.clone()
        with split_last(block):
            self.assertTrue(torch.equal(scheduler.timesteps[:5],before[:5]))
            self.assertAlmostEqual(block.ss[-2]*2,block.ss[-3])
            self.assertAlmostEqual(scheduler.timesteps[-1].item()/1000,block.ss[-2])
        self.assertTrue(torch.equal(before,scheduler.timesteps))
