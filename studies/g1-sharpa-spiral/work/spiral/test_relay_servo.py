"""No robot assets needed to test bounds, timestamp handling or rejection."""
from types import SimpleNamespace
import unittest
import numpy as np
import relay_servo as srv
from relay_quality import onset,judge


def command(t,gap,config,donor):
    ctrl=SimpleNamespace(index_open=0.,mid_touch=0.,soft_touch=0.,left_axis=0.)
    srv.receive(ctrl,config,6.284,gap,donor,0.)
    srv.receive(ctrl,config,t,100.,donor,.09)
    return np.array([ctrl.index_open,ctrl.mid_touch,ctrl.soft_touch,ctrl.left_axis])


class ReceiverTests(unittest.TestCase):
    def test_independent_of_integration_rate(self):
        # Both integration rates use identical 500 Hz tactile ticks.
        cfg=srv.parse('.72,.75,-.1,.11,.02,0,.09,-.05,.09,.08,0,.23')
        for g in np.linspace(.6,.85,20):
            a,b=[np.array([command(j/hz,g,cfg,.09)
                           for j in range(round(6.284*hz),round(6.458*hz),hz//500)])
                 for hz in (2000,4000)]
            np.testing.assert_array_equal(a,b)

    def test_bounds_and_donor(self):
        cfg=srv.parse('.72,.75,-.1,.11,.02,0,.09,.15,-.03,-.05,.09,.08,0,.23,.1,.07')
        for g in [.7,.74,.78]:
            for t in np.arange(6.284,6.458,.002):
                self.assertLess(np.max(abs(command(t,g,cfg,.12))),.0003)
                self.assertFalse(np.any(command(t,g,cfg,0.)))
        with self.assertRaises(ValueError):srv.parse('.72,.722,-.1,.11,.02,0,.09,-.05,.09,.08,0,.23')
        with self.assertRaises(ValueError):srv.parse('.72,.75,nan,.11,.02,0,.09,-.05,.09,.08,0,.23')

    def test_table_approach(self):
        s = np.array([srv.level_fraction(x) for x in np.linspace(.52,.54,201)])
        self.assertEqual(s[0],0.)
        self.assertEqual(s[-1],1.)
        self.assertTrue((np.diff(s)>=0.).all())
        self.assertLess(np.max(np.diff(s)),.05)
        self.assertTrue(((s>0)&(s<1)).any())
        for x in [-1.1,1.2,float('nan')]:
            with self.assertRaises(ValueError):srv.level_fraction(x)

    def test_integrals(self):
        for hz in (2000,4000):
            a=np.zeros((round(7.96*hz),6))
            start=round(6.30*hz)
            a[start:,1]=.1
            a[start+hz//100:,1]=.23
            np.testing.assert_allclose(onset(a,hz)['index_impulse_10_20_mNs'],[1.,3.3])
            a[start+5,1]=0.
            with self.assertRaises(ValueError):onset(a,hz)

    def test_simultaneous_conditions(self):
        def result(v,w,z):
            return dict(jerk_rms_rad_s3_RL=[110.,80.],fourth_left_jerk=dict(peak=12000.),
                tension_min_max_N=[.10,.82],uncut_min_N=z,slip_mm_RL_tripods=[2.]*6,
                fourth_left_contact=dict(index_first_N=.08,index_impulse_10_20_mNs=[v,w]))
        def good(v,w,z):
            return judge([dict(hz=4000,measured=dict(baseline=result(.89,3.2,.0362),
                              retarget=result(v,w,z)))])[0]['passed']
        self.assertTrue(good(.60,2.65,.04))
        self.assertFalse(good(.90,2.65,.04))
        self.assertFalse(good(.60,3.20,.04))
        self.assertFalse(good(.60,2.65,.036))


if __name__=='__main__':unittest.main()
