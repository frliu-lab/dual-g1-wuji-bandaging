"""Controller-only regression tests. No simulation or saved rollout required."""
import unittest

import numpy as np

from reserve_plan import join_free, prepare
from winding_support import TransferSupport


AXIS = np.array([.6, 0., .8])
NORMAL = np.tile([-.8, 0., .6], (6, 1))
NORMAL[4] = [0., 1., 0.]


def command(controller, t, ready=.08):
    loads = np.arange(1., 7.)
    controller.load(t, .37, loads, [ready, 0.])
    correction = np.zeros((6, 3))
    controller.guide(correction, AXIS, NORMAL)
    return correction, loads


class TestPoise(unittest.TestCase):
    def test_follow_rim_after_receiver_ready(self):
        for t in (0.,.92,4.67,5.,5.11,5.45,6.2):
            for ready in (0.,.08):
                a,x=command(TransferSupport({}),t,ready)
                b,y=command(TransferSupport(dict(follow_rim=.17)),t,ready)
                if ready and 5.<=t<=5.11:
                    a[1]+=.00017*AXIS
                np.testing.assert_allclose(b,a,atol=1.e-15)
                np.testing.assert_array_equal(x,y)

    def test_preserve_pinch(self):
        for t in (.8,.92,1.09,4.92,6.34):
            for ready in (0.,.08):
                _,old = command(TransferSupport({}),t,ready)
                _,new = command(TransferSupport(dict(share_first=.25)),t,ready)
                expected = .25 if ready and t==.92 else 0.
                np.testing.assert_allclose(new-old,[0.,expected,-expected,0.,0.,0.],atol=1.e-14)
        with self.assertRaises(ValueError):
            TransferSupport(dict(catch_fade=-.01))

    def test_validate_slip_and_high_frequency(self):
        from poise_evidence import segments, high_rms
        from reserve_evidence import metrics
        for dt in (.0005,.00025):
            a=np.zeros((round(7.96/dt),6))
            for i,t in enumerate((5.6,7.,9.,11.)):
                a[round((t-5.6)/dt),1]=i+1
            self.assertEqual(segments(a,dt),[1.,2.,3.,4.])
            with self.assertRaises(ValueError):segments(a[1:],dt)
            a[1,2]=-1.
            with self.assertRaises(ValueError):segments(a,dt)
        q=np.random.default_rng(89).normal(0,1.e-6,(16001,22))
        self.assertAlmostEqual(high_rms(q),metrics(q)['high'],places=9)

    def test_omitted_and_explicit_zero_are_identical(self):
        old = dict(first_axis=.15, float_far=.17, regrip=.09, preload=.04)
        plain = TransferSupport(old.copy())
        zero = TransferSupport(dict(old, first_track=0., catch_lead=0.,
                                    catch_time=0., catch_fade=0., quiet_ms=0.,
                                    spare_first=0., spare_free=0., spare_last=0.))
        for t in (.95, 1.4, 2.25, 4.99, 6.21, 6.33, 6.44, 7.1):
            a, b = command(plain, t), command(zero, t)
            for x, y in zip(a, b):
                np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(plain.log, zero.log)
        t = np.arange(0., 26., .008)
        q = np.random.default_rng(31).normal(size=(len(t), 58))
        original = q.copy()
        prepare(q, t, .008, None, zero)
        np.testing.assert_array_equal(q, original)

    def test_first_track_only_right_index_along_axis_after_receiver_load(self):
        for ready, factor in ((0., 0.), (.04, .5), (.08, 1.), (.16, 1.)):
            base = TransferSupport(dict(first_axis=.16))
            active = TransferSupport(dict(first_axis=.16, first_track=-.23))
            for t, weight in ((.835, 0.), (.888, .5), (.95, 1.), (1.039, .5),
                              (1.116, 0.), (1.4, 0.), (4.95, 0.)):
                ref, loads = command(base, t, ready)
                actual, new_loads = command(active, t, ready)
                ref[1] -= .00023 * factor * weight * AXIS
                np.testing.assert_allclose(actual, ref, atol=1.e-15, rtol=0.)
                np.testing.assert_array_equal(new_loads, loads)

    def test_catch_lead_moves_only_left_index_outward_during_last_catch(self):
        for settings, end, fade in (({}, 6.41, .12),
                                    (dict(catch_time=6.48, catch_fade=.10), 6.48, .10)):
            base = TransferSupport(dict(float_far=.17))
            active = TransferSupport(dict(settings, float_far=.17, catch_lead=.44))
            for t, weight in ((2.26, 0.), (6.11, 0.), (6.18, .5), (6.26, 1.),
                              (end - fade / 2., .5), (end, 0.), (6.7, 0.)):
                ref, loads = command(base, t, 0.)
                actual, new_loads = command(active, t, 0.)
                ref[4] += .00044 * weight * NORMAL[4]
                np.testing.assert_allclose(actual, ref, atol=1.e-15, rtol=0.)
                np.testing.assert_array_equal(new_loads, loads)

    def test_splices_preserve_tripods_and_limit_smoothing_to_free_digits(self):
        for dt in (.0005, .00025):
            offset = np.arange(-round(.3/dt), round(.3/dt)+1) * dt
            t = np.r_[13.6 + offset, 25.4 + offset]
            q = np.zeros((len(t), 58))
            q[::2] = 1.
            ref = q.copy()
            prepare(q, t, dt, None, TransferSupport(dict(quiet_ms=20.)))
            np.testing.assert_array_equal(q[:, :49], ref[:, :49])
            outside = np.tile(abs(offset) >= .16, 2)
            np.testing.assert_allclose(q[outside], ref[outside], atol=1.e-14)
            inside = np.tile(abs(offset) <= .07, 2)
            np.testing.assert_allclose(q[inside, 49:], .5, atol=1.e-4)
        for width in (-1., 35.01, np.nan):
            with self.assertRaises(ValueError):
                join_free(q, t, dt, width)

    def test_thumb_windows_preserve_all_three_pad_targets(self):
        jac = np.random.default_rng(77).normal(size=(9, 20))

        def tripod(q, with_jacobian):
            pads = (jac @ q[29:49]).reshape(3, 3)
            return (pads, jac) if with_jacobian else pads

        for name, start, peak, stop in (('spare_first', 5.97, 6.8, 7.70),
                                        ('spare_free', 10.67, 11., 11.64),
                                        ('spare_last', 11.43, 12., 12.63)):
            with self.subTest(window=name):
                # Check the projection knots. The full-rate command is a spline.
                t = np.arange(720, 1610) * .008
                old = dict(local_thumb=1., palm_bias=.194, third_open=.1)
                ref = np.zeros((len(t), 58))
                q = ref.copy()
                prepare(ref, t, .008, tripod, TransferSupport(old.copy()))
                prepare(q, t, .008, tripod, TransferSupport(dict(old, **{name: .12})))
                delta = q - ref
                np.testing.assert_allclose(delta[(t <= start) | (t >= stop)], 0., atol=1.e-14)
                np.testing.assert_array_equal(delta[:, :29], 0.)
                np.testing.assert_array_equal(delta[:, 49:], 0.)
                np.testing.assert_allclose(delta[:, 29:49] @ jac.T, 0., atol=1.e-10)
                self.assertAlmostEqual(np.rad2deg(delta[np.argmin(abs(t-peak)), 37]), -.12)


if __name__ == '__main__':
    unittest.main()
