"""Exercise causal filters at the integrator rate, before actuator clipping."""
import unittest
from types import SimpleNamespace
import numpy as np
from winding_support import TransferSupport
from wbc_drive import WholeDrive


class PadTests(unittest.TestCase):
    def test_config(self):
        for key in ('seat_tau_ms','seat_blend','carry_blend','body_follow','body_pickup','pad_start'):
            with self.subTest(key=key), self.assertRaises(ValueError):
                TransferSupport({key:.5})
        for key, x in [('seat_tau_ms',6.1),('seat_fade',11.1), ('carry_blend',1.1), ('seat_blend',-.01),
                       ('body_pickup',2.),('body_follow',1.4),('pad_start',6.3),
                       ('pad_lag_ms',4.5),('pad_lag_ms',float('nan'))]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                TransferSupport(dict(touch_ms=1.,body_flow=1.,body_bridge=1.,body_dip=1.,
                                     body_follow=1.,pad_lag_ms=2.)|{key:x})

    def test_first_contact_unchanged(self):
        for dt in [.0005,.00025]:
            ctrl=TransferSupport(dict(pad_start=6.54,pad_lag_ms=2.))
            for t in (6.324,6.44,6.54,6.8,7.32):
                a=np.linspace(-.01,.01,58)
                b=-a
                expected=a+dt/(.0015+dt)*(b-a)
                ctrl.ease_pads(t,a,b,dt)
                if t==6.8:
                    np.testing.assert_allclose(a[:36],expected[:36])
                    self.assertTrue(np.all(abs(a[36:]+b[36:]) < abs(expected[36:]+b[36:])))
                else:
                    np.testing.assert_array_equal(a,expected)

    def test_only_feedback_on_left(self):
        for dt in [.0005,.00025]:
            for t, blend, extra in [(6.6,0.,0.),(11.92,1.,0.),(12.,1.,1.65),(14.,.75,0.),
                                    (20.86,0.,0.),(22.,.8,0.),(25.1,0.,0.)]:
                ctrl=SimpleNamespace(touch_state=np.zeros(22),touch_ms=1.12,
                                     dt=dt,seat_tau_ms=1.65,carry_blend=.75,seat_blend=.8)
                torque=np.ones(44)
                WholeDrive.shape_touch(ctrl,torque,t)
                v=dt/(dt+.001*(1.12+extra))
                np.testing.assert_allclose(ctrl.touch_state,v)
                np.testing.assert_array_equal(torque[:22],1.)
                np.testing.assert_allclose(torque[22:],1+blend*(v-1))

    def test_revert_to_nominal_touch(self):
        for dt in (.0005,.00025):
            d=SimpleNamespace(touch_state=np.zeros(22),touch_ms=1.12,
                              dt=dt,seat_tau_ms=1.65,seat_fade=12.15)
            x=np.ones(44)
            WholeDrive.shape_touch(d,x,12.20)
            np.testing.assert_allclose(x[22:],dt/(.00112+dt))

    def test_no_delay_on_constant_torque(self):
        for dt in [.0005,.00025]:
            ctrl=SimpleNamespace(touch_state=np.ones(22),touch_ms=1.12,
                                 dt=dt,seat_tau_ms=1.65,carry_blend=1.,seat_blend=.8)
            for t in np.arange(11.6,25.1,.01):
                torque=np.ones(44)
                WholeDrive.shape_touch(ctrl,torque,t)
                np.testing.assert_array_equal(torque,np.ones(44))


if __name__ == '__main__':
    unittest.main()
