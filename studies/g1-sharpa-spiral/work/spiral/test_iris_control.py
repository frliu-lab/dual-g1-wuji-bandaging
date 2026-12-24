"""Check the precontact correction, independently of handoff evidence."""
import unittest

import numpy as np

from winding_support import TransferSupport


class Arrival(unittest.TestCase):
    def ctrl(self, **more):
        opts = dict(arrival_gate=.752,arrival_trim=.94,close_gain=12.,close_limit=.04)
        return TransferSupport(dict(opts, **more))

    @staticmethod
    def move(ctrl, t, gap):
        ctrl.load(t,.32,np.zeros(6),np.array([.2,0.]))
        ctrl.approach_clearance(t,gap)
        correction = np.zeros((6,3))
        ctrl.guide(correction,np.array([0.,1.,0.]),np.tile([1.,0.,0.],(6,1)))
        return correction

    def test_no_change_for_longer_lead_in(self):
        for gap in (.72,.752,.80):
            a,b = self.ctrl(), self.ctrl(close_gain=0.)
            for t in np.arange(6.284,6.336,.002):
                np.testing.assert_array_equal(self.move(a,t,gap),self.move(b,t,gap))

    def test_held_measurement_and_direction(self):
        a,b = self.ctrl(),self.ctrl(close_gain=0.)
        for t,dist in ((6.284,.71),(6.296,.86),(6.326,.40)):
            delta = self.move(a,t,dist)-self.move(b,t,dist)
            expected = np.zeros((6,3))
            if t==6.296:
                expected[4,0]=.00004*np.tanh(12.*.008/.04)
            np.testing.assert_allclose(delta,expected,atol=1.e-15)

    def test_lag_and_return_match_both_grids(self):
        for dt in (.00025,.0005):
            a,b = self.ctrl(rise_lag_ms=2.,return_ms=8.),self.ctrl(close_gain=0.)
            ticks = 6.284+dt*np.arange(0,round(.05/dt),round(.002/dt))
            shift = np.array([(self.move(a,t,0.)-self.move(b,t,0.))[4,0] for t in ticks])
            np.testing.assert_allclose(shift[:2],0.,atol=1.e-15)
            np.testing.assert_allclose(shift[17:],0.,atol=1.e-15)
            self.assertGreater(shift.max(),.000039)
            self.assertLessEqual(shift.max(),.000040)
            self.assertTrue(np.all(shift>=0.))

    def test_middle_shares_standoff_only_during_approach(self):
        for share in (-.3, .5, 1.):
            a,b=self.ctrl(close_middle=share),self.ctrl()
            for t in (6.284,6.294,6.320,6.370):
                diff=self.move(a,t,.714)-self.move(b,t,.714)
                expected=np.zeros((6,3))
                if t==6.320:
                    expected[5,0]=share*.00004*np.tanh(12.*.004/.04)
                np.testing.assert_allclose(diff,expected,atol=1.e-15)
        with self.assertRaises(ValueError):
            self.ctrl(close_gain=0.,close_middle=.1)
        for gain in (-2.01,2.01):
            with self.assertRaises(ValueError):
                self.ctrl(close_middle=gain)

    def test_delayed_middle_reaches_same_position(self):
        early=self.ctrl(close_middle=.6)
        late=self.ctrl(close_middle=.6,middle_lag_ms=12.)
        times=np.arange(6.284,6.38,.002)
        def offsets(ctrl):
            return np.array([self.move(ctrl,t,.714)[5,0] for t in times])
        early,late=offsets(early),offsets(late)
        np.testing.assert_array_equal(late[times>=6.316],early[times>=6.316])
        self.assertLess(late[times<6.306].max(),1.e-15)
        self.assertGreater(early[times<6.306].max(),0.)
        for delay in (-.1,14.01):
            with self.assertRaises(ValueError):
                self.ctrl(close_middle=.6,middle_lag_ms=delay)
        with self.assertRaises(ValueError):
            self.ctrl(middle_lag_ms=1.)

    def test_parameter_limits(self):
        for field,high in [('close_limit',.04),('close_gain',24.),
                           ('return_ms',12.),('rise_lag_ms',5.)]:
            for value in [np.nan,-.01,high+.001]:
                with self.assertRaises(ValueError):
                    self.ctrl(**{field:value})
        with self.assertRaises(ValueError):
            self.ctrl(arrival_trim=0.)
        with self.assertRaises(ValueError):
            self.ctrl(close_limit=0.)


if __name__ == '__main__':
    unittest.main()
