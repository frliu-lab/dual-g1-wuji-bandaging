"""Feedback, continuity and timing checks without any saved case files."""
import unittest
import numpy as np
from willow_posture import posture
from winding_support import TransferSupport


def approach(gap,hz,enabled):
    cfg = dict(late_arrival=4.,arrival_gate=.75445,late_onset=.75460,
               late_middle=-.236 if enabled else 0.,late_return_ms=2.754 if enabled else 0.)
    controller = TransferSupport(cfg)
    track = []
    for j in range(round(6.28*hz),round(6.46*hz),hz//500):
        t = j/hz
        controller.load(t,.35,np.zeros(6),np.ones(2))
        controller.approach_clearance(t,gap)
        track.append((controller.index_open,controller.mid_touch))
    return np.array(track)


class Timing(unittest.TestCase):
    def test_trigger_measured_distance(self):
        for gap in (.718,.74,.7545):
            np.testing.assert_array_equal(approach(gap,2000,False),approach(gap,2000,True))
        for hz in (2000,4000):
            delta = approach(.774,hz,True)-approach(.774,hz,False)
            self.assertGreater(delta[:,0].max(),1.e-6)
            self.assertLess(delta[:,1].min(),-1.e-6)
            self.assertLess(abs(delta).max(),.00008)
            np.testing.assert_array_equal(delta[:3],0.)
            np.testing.assert_array_equal(delta[45:],0.)
        np.testing.assert_array_equal(approach(.774,4000,True),approach(.774,2000,True))

    def test_gain_bounds(self):
        for gain in ('body_bridge','body_dip','late_middle','late_return_ms'):
            with self.assertRaises(ValueError):
                TransferSupport({gain:.1})
            for val in (-8.,9.,np.nan):
                with self.assertRaises(ValueError):
                    TransferSupport(dict(body_flow=1.,body_bridge=1.,late_arrival=4.)|{gain:val})

    def test_steady_filter_resets_and_never_delays_large_loads_by_a_count(self):
        policy = TransferSupport(dict(hold_filter_ms=15.))
        for t in (6.30, 8.10, 14.4, 15.):
            raw = np.arange(6,dtype=float)
            policy.steady_error(t,raw,np.ones(2))
            np.testing.assert_array_equal(raw,np.arange(6))
        policy.steady_error(9.,np.zeros(6),np.ones(2))
        raw=np.ones(6)
        policy.steady_error(9.002,raw,np.ones(2))
        np.testing.assert_allclose(raw[:3],1.)
        np.testing.assert_allclose(raw[3:],.9875)
        policy.steady_error(9.004,raw,np.zeros(2))
        self.assertIsNone(policy.held_error)
        for bad in (-1.,25.,np.nan):
            with self.assertRaises(ValueError):
                TransferSupport(dict(hold_filter_ms=bad))

    def test_bridge_preserves_handoffs_and_press(self):
        t=np.arange(16001)/500.
        original=posture(t,1.,1.,flow=.97,balance=1.)
        for dip in (0.,1.):
            x=posture(t,1.,1.,flow=.97,balance=1.,bridge=1.1,dip=dip)
            mask=(t<=13.85)|(t>=21.5)
            np.testing.assert_array_equal(x[mask],original[mask])
            for hz in (2000,4000):
                native=posture(np.arange(32*hz+1)/hz,1.,1.,flow=.97,balance=1.,bridge=1.1,dip=dip)
                np.testing.assert_allclose(native[::hz//500],x,atol=1.e-14)
            self.assertLess(abs(np.diff(x[6900:10751],axis=0,n=2)).max()*500**2,1.8)
            self.assertGreater(np.ptp(x[7900:10250,3]),np.deg2rad(2.))
            self.assertLess(x[8450,3],0.)
            self.assertGreater(x[8450,6]+1.e-10,np.deg2rad(dip*2.4))


if __name__ == '__main__':
    unittest.main()
