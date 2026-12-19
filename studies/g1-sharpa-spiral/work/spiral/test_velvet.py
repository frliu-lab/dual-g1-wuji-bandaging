"""Fast tests for the paired third-transfer and placement revisions."""
import unittest
from copy import deepcopy
import numpy as np
from winding_support import TransferSupport
from velvet_place import ease_plan
from velvet_evidence import rms_visible
from velvet_check import improves

class TestReturn(unittest.TestCase):
    def test_take_lead(self):
        old = TransferSupport(dict(align_mm=.6, align_time=.105))
        new = TransferSupport(dict(align_mm=.6, align_time=.105, take_lead=-.026))
        for t in (.5, .86, .93, 1.1, 4.1, 4.85, 4.91, 5.2, 7.):
            for support in old,new:
                support.load(t,.2,np.full(6,3.),[.1,.1])
            if 4.8 < t < 4.92:
                self.assertGreater(old.align,new.align)
            else:
                self.assertEqual(old.align,new.align)

    def test_change_only_third(self):
        op = TransferSupport(dict(pad_return=-.1, trim_return=-.15))
        for t in (1., 3., 4.6, 5., 5.36, 6.2):
            force = np.full(6,3.)
            op.load(t,.15,force,[.10,.12])
            np.testing.assert_allclose(force,[3.,2.75,3.15,3.,3.,3.] if t==5. else [3.]*6)

    def test_placement_keeps_tripod(self):
        dt = .002
        t = np.arange(22.9,24.1,dt)
        x = np.zeros((len(t),58))
        x[t>=23.5, 29:49] = .01
        y = x.copy()
        jac = np.eye(9,20)
        def fk(q, derivative):
            p = q[29:38].reshape(3,3)
            return (p, jac) if derivative else p
        ease_plan(y,t,dt,30.,fk)
        np.testing.assert_allclose(y[:,:38],x[:,:38],atol=1e-10)
        np.testing.assert_array_equal(y[:,49:],x[:,49:])
        np.testing.assert_array_equal(y[abs(t-23.5)>.21],x[abs(t-23.5)>.21])
        self.assertLess(abs(np.diff(y[:,44],3)).max(),1e-4)
        ease_plan(x,t,dt,0,lambda *_: self.fail('unused'))
        self.assertAlmostEqual(x[:,44].max(),.01)
        with self.assertRaises(ValueError):
            ease_plan(x,t,dt,-1.,fk)

    def test_jerk_units(self):
        t = np.arange(801)/25.
        q = np.tile((t**3/6.)[:,None],(1,22))
        self.assertAlmostEqual(rms_visible(q),1.)
        with self.assertRaises(ValueError):
            rms_visible(q[:800])

    def test_any_regression_blocks(self):
        a = dict(left_index_intervals_mm=[.1,.2,.73,.3],path_by_pad_mm=[0,0,0,0,2.1,0],
                 axial_path_mm=8.3,max_drift_mm=3.1,winding_std_N=.13,
                 min_N=.106,p01_N=.13,max_N=.82,
                 motion=dict(left=dict(rms_jerk_rad_s3=39.,raw_500Hz_jerk_rad_s3=118.,
                                       filtered_jerk_rad_s3=43.)))
        b = deepcopy(a)
        b.update(axial_path_mm=7.5,max_drift_mm=3.)
        b['left_index_intervals_mm'][2]=.35
        b['path_by_pad_mm'][4]=1.6
        for k in b['motion']['left']:
            b['motion']['left'][k]*=.95
        self.assertTrue(all(improves(a,a,b).values()))
        for k,v in [('min_N',.098),('p01_N',.11),('max_N',.88),('max_drift_mm',3.1),
                    ('axial_path_mm',8.4),('winding_std_N',.14),('left_index_intervals_mm',[0,0,.61,0])]:
            self.assertFalse(all(improves(a,a,dict(b,**{k:v})).values()),k)
        for metric in b['motion']['left']:
            c = deepcopy(b)
            c['motion']['left'][metric]=a['motion']['left'][metric]
            self.assertFalse(all(improves(a,a,c).values()))

if __name__=='__main__':
    unittest.main()

