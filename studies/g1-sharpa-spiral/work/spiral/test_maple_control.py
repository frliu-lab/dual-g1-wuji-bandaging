"""Closed-loop reference checks independent of the integration rate."""
import unittest
import numpy as np
from winding_support import TransferSupport
from maple_posture import posture


def request(hz=4000, gap=.716, ease=.15, follow=.14, ready=.120):
    policy=TransferSupport(dict(arrival_gate=.752,arrival_trim=.83,close_gain=22.9154,
        close_limit=.04,rise_lag_ms=3.,close_middle=.68,seat_follow=2.1,
        seat_recovery_ms=58.,seat_rise_ms=22.,seat_opposition=.11,
        pad_ease=ease,donor_follow=follow))
    axis=np.array([0.,0.,1.])
    normals=np.tile([1.,0.,0.],(6,1))
    trace=[]
    for j in range(round(6.28*hz),round(6.84*hz),hz//500):
        t=j/hz
        policy.load(t,.33,np.zeros(6),np.array([.1,ready]))
        if 6.283<t<6.458:
            policy.approach_clearance(t,gap)
        delta=np.zeros((6,3))
        policy.guide(delta,axis,normals)
        trace.append(delta)
    return np.asarray(trace)


class CoordinationTest(unittest.TestCase):
    def test_integrator_invariance(self):
        np.testing.assert_array_equal(request(2000),request(4000))

    def test_relief_only_changes_incoming_pad(self):
        delta=request()-request(ease=0.)
        np.testing.assert_array_equal(delta[:,[0,1,2,3,5]],0.)
        np.testing.assert_array_equal(delta[:,4,1:],0.)
        np.testing.assert_allclose(delta[:10],0.,atol=1e-16)
        np.testing.assert_allclose(delta[29:],0.,atol=1e-16)
        self.assertGreater(delta[:,4,0].max(),0.)
        self.assertLessEqual(delta[:,4,0].max(),.04*.15*.001)

    def test_donor_waits_for_receiver(self):
        np.testing.assert_array_equal(request(ready=0.),request(ready=0.,follow=0.))
        delta=request()-request(follow=0.)
        np.testing.assert_array_equal(delta[:,[0,2,3,4,5]],0.)
        np.testing.assert_array_equal(delta[:,1,:2],0.)
        np.testing.assert_allclose(delta[:171],0.,atol=1.e-16)
        np.testing.assert_allclose(delta[270:],0.,atol=1.e-16)
        self.assertAlmostEqual(delta[:,1,2].min(),-.00014)
        np.testing.assert_array_equal(request(gap=.73),request(gap=.73,ease=0.,follow=0.))

    def test_bounds(self):
        with self.assertRaises(ValueError):
            TransferSupport(dict(body_wrap=.45,body_finish=.5))
        with self.assertRaises(ValueError):
            TransferSupport(dict(pad_ease=1.001))
        self.assertLessEqual(abs(request(ease=1.)-request(ease=0.)).max(),.00004)

        for k in ('body_reach','body_sway','body_wrap','body_finish','pad_ease','donor_follow'):
            for x in (float('nan'),float('inf'),-1.,2.):
                with self.assertRaises(ValueError):
                    TransferSupport({k:x})

    def test_lead_in(self):
        for v in (-.061,.061,np.nan):
            with self.assertRaises(ValueError):
                TransferSupport(dict(web_lead=v))
        with self.assertRaises(ValueError):
            TransferSupport(dict(web_lead=.01,web_onset=6.08))
        controller=TransferSupport(dict(web_lead=.018,web_onset=6.14))
        self.assertEqual(controller.lead_fraction,0.)
        for gap,weight in [(16.51,1.),(16.535,.5),(16.57,0.)]:
            controller.lead_in(gap)
            self.assertAlmostEqual(controller.lead_fraction,weight)

    def test_fixed_feet_plan(self):
        t=np.arange(16001)/500
        ref=posture(t,1.,1.,1.)
        np.testing.assert_array_equal(ref[t<5.75],0.)
        np.testing.assert_array_equal(ref[t>=30.78],0.)
        np.testing.assert_array_equal(ref[:,3],-ref[:,5])
        np.testing.assert_array_equal(posture(t,0.,0.,0.),0.)
        self.assertAlmostEqual(np.rad2deg(ref[:,6].max()),5.2)
        self.assertAlmostEqual(ref[:,2].min(),-.012)


if __name__=='__main__':
    unittest.main()
