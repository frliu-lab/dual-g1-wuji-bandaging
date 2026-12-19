import unittest
import numpy as np
from winding_support import TransferSupport
from axis_check import changed

class TestAxis(unittest.TestCase):
    def test_only_index_along_axis(self):
        loop=TransferSupport(dict(align_mm=.35,align_time=.105))
        loop.load(.99,.2,np.ones(6),[.1,.1])
        shift=np.zeros((6,3))
        loop.guide(shift,np.array([0.,1.,0.]),np.zeros_like(shift))
        want=np.zeros_like(shift)
        want[1,1]=.00035
        np.testing.assert_allclose(shift,want)
        loop.load(3.,.2,np.ones(6),[.1,.1])
        self.assertEqual(loop.align,0.)

    def test_thumb_clearance_waits_for_other_hand(self):
        loop=TransferSupport(dict(thumb_lift_mm=.55))
        for sec in (6.7,6.77,6.85):
            loop.load(sec,.1,np.ones(6),[0.,0.])
            self.assertEqual(loop.opening,0.)
        loop.load(6.79,.1,np.ones(6),[0.,.14])
        self.assertAlmostEqual(loop.opening,.00055)
        loop.load(7.1,.1,np.ones(6),[0.,.14])
        self.assertEqual(loop.opening,0.)

    def test_rejects_hidden_slide(self):
        def make(f):
            return dict(max_drift_mm=4*f,axial_path_mm=10*f,path_by_pad_mm=[0,6*f],
              index_peak_40ms_deg=[8*f,8*f],motion={hand:dict(worst_40ms_deg=7*f) for hand in ('left','right')},
              min_N=.076,p01_N=.108)
        a,b=make(1.),make(.8)
        self.assertTrue(all(changed(a,b).values()))
        b['axial_path_mm']=10.2
        self.assertFalse(changed(a,b)['cumulative'])
        b['min_N']=.04
        self.assertFalse(changed(a,b)['tension_margin'])

if __name__=='__main__':unittest.main()

