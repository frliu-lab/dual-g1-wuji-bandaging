"""Fast regressions for the extra controller and fail-closed comparisons."""
import unittest
from copy import deepcopy
import numpy as np
from winding_support import TransferSupport
from winding_check import gates,grip

class TestTransfer(unittest.TestCase):
    def test_disabled(self):
        s=TransferSupport({})
        for t in np.arange(-1.,9.,.002):
            a=np.arange(1.,7.)
            s.load(t,.02,a,[1.,1.])
            self.assertEqual(s.ramp(t),np.clip((t-6.79)/.20,0.,1.))
            np.testing.assert_array_equal(a,np.arange(1.,7.))
        self.assertTrue((s.export()['receiver_log'][:,2:]==0.).all())

    def test_unloaded_and_high(self):
        for load in (.0,.5):
            s=TransferSupport(dict(preload=.09,donor=.07,redistribute=.42))
            for t in np.arange(6.,6.69,.002):
                a=np.ones(6)*3
                s.load(t,load,a,[.1,.1])
                self.assertLessEqual(s.effort,.09)
                self.assertLessEqual(s.reserve,.07)
                self.assertAlmostEqual(a[4]+a[5],6*(1+s.effort))
            if load==0.:
                self.assertGreater(s.effort,.08)
            else:
                self.assertEqual(s.effort,0)
                self.assertEqual(s.reserve,0)
            self.assertGreater(a[5],a[4])

    def test_events(self):
        z=dict(grip=np.ones((7000,2)),sense=np.full((7000,6),2.),fn=np.full((7000,6),2.))
        for i in range(4):z['grip'][3000+800*i,1-i%2]=.5
        z['sense'][3000+800*3+10,5]=.2
        ev=grip(z)
        self.assertEqual([e['sensed_min_N'] for e in ev],[2.,2.,2.,.2])
        z['grip'][3000]=1.
        with self.assertRaises(ValueError):grip(z)

    def test_fail_closed(self):
        row=dict(worst_40ms_deg=8.,rms_accel_rad_s2=2.,rms_jerk_rad_s3=40.)
        a=dict(min_N=.09,max_N=.83,min_receiver_N=1.4,min_direct_N=1.3,
               min_pinch_N=4.5,max_normal_N=7.5,max_drift_mm=4.,motion={'left':row,'right':row})
        self.assertTrue(all(gates(a,a).values()))
        for key,x in dict(min_N=.049,max_N=.86,min_receiver_N=.95,min_direct_N=.78,
                          min_pinch_N=4.,max_normal_N=8.,max_drift_mm=4.3).items():
            self.assertFalse(all(gates(a,dict(a,**{key:x})).values()))
        b=deepcopy(a)
        b['motion']['right']['worst_40ms_deg']=9.
        self.assertFalse(all(gates(a,b).values()))

if __name__=='__main__':unittest.main()

