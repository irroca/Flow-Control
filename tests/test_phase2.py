"""Synthetic records only. Exercise the production guards before using any test outcomes."""
import copy
import unittest
import numpy as np
from phase2.design import load, seed_for, schedule, fingerprint
from phase2.analyze import verify, strata, stats, CORE
from scripts.grids import default_grid

class ScheduleTest(unittest.TestCase):
    def test_weights(self):
        grid=default_grid(6)
        cfg,_=load()
        policies={a:schedule(grid,a) for a in cfg['arms']}
        self.assertAlmostEqual(policies['front']['area'],.14486133768)
        for a in ('front','mid_eq','back_eq'):
            self.assertAlmostEqual(policies[a]['area'],policies['front']['area'],places=12)
        self.assertAlmostEqual(policies['mid_eq']['weights'][2],.3746107784)
        self.assertAlmostEqual(policies['back_eq']['weights'][4],.3351525623)
        self.assertGreater(policies['back']['area'],policies['front']['area'])
        self.assertEqual([p['n_control'] for p in policies.values()],[2,2,2,2,2,0,6,2,2])
        self.assertEqual(policies['hold']['weights'],policies['spread']['weights'])
        self.assertEqual(policies['hold']['applied'],policies['full']['applied'])
        self.assertAlmostEqual(policies['hold']['area'],.8)
        self.assertEqual(sum(policies['off']['applied']),0)

    def test_nondefault_grid_and_invalid(self):
        ss=[1,.95,.9,.8,.6,.1,0.]
        self.assertAlmostEqual(schedule(ss,'mid_eq')['area'],.08)
        with self.assertRaises(ValueError): schedule(ss,'off_eq')
        for x in (ss[:-1],ss[:2]+ss[1:-1],ss[:-1]+[.01]):
            with self.assertRaises(ValueError): schedule(x,'back')
        with self.assertRaises(ValueError): schedule(ss,'front',float('nan'))

class ReviewTest(unittest.TestCase):
    def setUp(self):
        cfg,cases=load()
        self.cfg,self.cases=cfg,cases[:3]
        self.rows=[]
        ss=default_grid(6)
        for i,c in enumerate(self.cases):
            for a in cfg['arms']:
                r=dict.fromkeys(CORE,0.)
                r.update(id=c['id'],arm=a,split=c['split'],seed=seed_for(cfg,i),experiment=fingerprint(cfg),
                         noise_hash='z',condition_hash='c',text_hash='t',pooled_hash='p',density=i/10,
                         target_density=i/10,sigmas=ss,**schedule(ss,a))
                self.rows.append(r)
    def test_complete(self):
        blocks=verify(self.rows,self.cfg,self.cases)
        self.assertEqual(len(blocks),3)
        self.assertEqual(strata(blocks)['low'],[self.cases[0]['id']])
    def test_robust(self):
        for k,v in [('noise_hash','bad'),('density',.3),('pooled_hash','bad'),('experiment','other'),
                    ('siglip',float('nan')),('weights',[0.]*6),('net_f1',.1),('seed',0)]:
            rows=copy.deepcopy(self.rows)
            rows[0][k]=v
            with self.assertRaises(ValueError,msg=k): verify(rows,self.cfg,self.cases)
        for invalid in (self.rows[1:],self.rows[9:],self.rows+self.rows[:1]):
            with self.assertRaises(ValueError): verify(invalid,self.cfg,self.cases)

    def test_constant_difference(self):
        idx=np.random.default_rng(971).integers(3,size=(10000,3))
        lo,hi=stats(np.tile([.5,-.25],(3,1)),idx)
        np.testing.assert_array_equal(lo,[.5,-.25])
        np.testing.assert_array_equal(lo,hi)

if __name__=='__main__':
    unittest.main()
