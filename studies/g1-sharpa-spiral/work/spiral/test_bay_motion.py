"""Check the fourth catch at the measured feedback clock and thumb adjustment."""
import unittest
import numpy as np

from reserve_plan import prepare
from winding_support import TransferSupport


class HandoverTests(unittest.TestCase):
    def test_gap_feedback_is_bounded_and_causal(self):
        for dt in (.0005,.00025):
            for mm,expected in ((.92,0.),(.748,0.),(.737,.011),(.66,.080)):
                ctrl=TransferSupport(dict(arrival_gate=.748,arrival_trim=.8))
                for tick in range(round(6.280/dt),round(6.33/dt),round(.002/dt)):
                    t=tick*dt
                    ctrl.index_open=0.
                    ctrl.approach_clearance(t,mm if tick==round(6.284/dt) else .21)
                    pos=1000.*ctrl.index_open
                    self.assertTrue(-1.e-12<=pos<=.8*expected+1.e-12)
                    if t<6.28401 or t>6.325:
                        self.assertAlmostEqual(pos,0.)
                    if 6.293<t<6.298:
                        self.assertAlmostEqual(pos,.8*expected)

    def test_nominal_contacts_preserved_during_return(self):
        rng=np.random.default_rng(41)
        J=rng.normal(size=(9,20))
        def contacts(q,derivative):
            x=(J@q[29:49]).reshape(3,3)
            return (x,J) if derivative else x
        clock=np.arange(0.,14.,.008)
        def reference(room):
            ctrl=TransferSupport(dict(local_thumb=1.,palm_bias=.20,return_room=room))
            q=np.zeros((len(clock),58))
            prepare(q,clock,.008,contacts,ctrl)
            return q
        delta=reference(.002)-reference(0.)
        np.testing.assert_array_equal(delta[:,:29],0.)
        np.testing.assert_array_equal(delta[:,49:],0.)
        np.testing.assert_allclose(delta[:,29:49]@J.T,0.,atol=1.e-12)
        np.testing.assert_allclose(delta[(clock<7.07)|(clock>7.68)],0.,atol=1.e-13)
        self.assertGreater(np.linalg.norm(delta[abs(clock-7.396)<.01]),1.e-6)

    def test_late_approach(self):
        for gap,err in ((.755,0.),(.77,.010),(.90,.025)):
            ctrl=TransferSupport(dict(late_arrival=1.5,late_thumb=-.5,arrival_gate=.75))
            ctrl.approach_clearance(6.284,gap)
            ctrl.approach_clearance(6.292,.78)
            self.assertAlmostEqual(ctrl.index_open,-.0015*err)
            ctrl.index_open=0.
            ctrl.approach_clearance(6.38,.71)
            self.assertAlmostEqual(ctrl.soft_touch,-.0005*err)
            self.assertAlmostEqual(ctrl.index_open,0.)
            ctrl.soft_touch=0.
            ctrl.approach_clearance(6.46,.88)
            self.assertEqual(ctrl.soft_touch,0.)

    def test_invalid_control(self):
        for k,v in [('return_room',-.1),('return_room',.081),('arrival_gate',.63),
                    ('arrival_gate',np.nan),('arrival_gate',.86),('late_arrival',4.01),('late_thumb',-1.1)]:
            with self.assertRaises(ValueError):
                TransferSupport({k:v})


if __name__=='__main__':
    unittest.main()
