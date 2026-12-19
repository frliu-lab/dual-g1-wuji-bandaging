"""Fast controller and acceptance regressions without running a rollout."""
import unittest

import numpy as np

from feather_check import improves
from feather_drag import drag
from winding_support import TransferSupport


class TestFeatherSupport(unittest.TestCase):
    @staticmethod
    def step(loop, t, stable=.1):
        goal = np.full(6, 3.)
        shift = np.zeros((6, 3))
        angles = np.zeros(64)
        loop.load(t, .2, goal, [stable, .1])
        loop.guide(shift, np.array([0., 0., 1.]), np.tile([1., 0., 0.], (6, 1)))
        loop.finger_target(angles)
        return goal, shift, angles

    def test_lift_left_requires_receiver_and_resets_each_pass(self):
        loop = TransferSupport(dict(lift_left=.6))
        for start in (0., 4.):
            for t, stable, mm in ((.75, .1, 0.), (.79, 0., 0.), (.798, .1, .3),
                                  (.90, .1, .6), (1.07, .1, 0.)):
                _, shift, _ = self.step(loop, start+t, stable)
                expected = np.zeros_like(shift)
                expected[4, 0] = mm / 1000
                np.testing.assert_allclose(shift, expected)

    def test_tip_extend_only_distal_index(self):
        loop = TransferSupport(dict(tip_extend=3.))
        for start in (0., 4.):
            for t, stable, deg in ((.78, .1, 0.), (.83, 0., 0.), (.8395, .1, 1.5),
                                   (.92, .1, 3.), (1.16, .1, 0.)):
                _, _, angles = self.step(loop, start+t, stable)
                expected = np.zeros_like(angles)
                expected[44] = -np.deg2rad(deg)
                np.testing.assert_allclose(angles, expected)

    def test_first_tail_redistributes_only_first_handback(self):
        loop = TransferSupport(dict(first_tail=.4))
        for t, share in ((1.9, 0.), (2.03, .2), (2.3, .4), (2.7, 0.), (6.3, 0.)):
            goal, _, _ = self.step(loop, t)
            np.testing.assert_allclose(goal, [3., 3.-share, 3.+share, 3., 3., 3.])

    def test_middle_clearance_after_release(self):
        loop=TransferSupport(dict(middle_extend=.6))
        for t,stable,angle in ((.88,.1,0.),(.99,0.,0.),(1.,.1,.6),(1.18,.1,0.),(5.,.1,0.)):
            _,_,q=self.step(loop,t,stable)
            expect=np.zeros_like(q)
            expect[45]=-np.deg2rad(angle)
            np.testing.assert_allclose(q,expect)

    def test_thumb_projection(self):
        from feather_thumb import PadRotation,turn
        from bare import m, qidx, padids, mj
        r=PadRotation(m,qidx,padids[1,0])
        q=m.qpos0[qidx].copy()
        q[36:41]=[.74,.53,.5,.2,.3]
        def position(q):
            d=mj.MjData(m)
            d.qpos[qidx]=q
            mj.mj_fwdPosition(m,d)
            return d.geom_xpos[padids[1,0]].copy()
        delta=np.zeros_like(q)
        r.project(q,delta,turn(6.55,4.))
        np.testing.assert_array_equal(delta,0.)
        r.project(q,delta,turn(7.02,4.))
        self.assertGreater(np.linalg.norm(delta[36:41]),.01)
        np.testing.assert_array_equal(np.delete(delta,np.s_[36:41]),0.)
        np.testing.assert_allclose(position(q+delta),position(q),rtol=0.,atol=1.e-7)

    def test_set_down_is_local_and_load_conserving(self):
        loop=TransferSupport(dict(set_down=.55,set_clear=.22))
        for t in (6.,8.,15.,18.37,18.48,18.59,18.65,18.90):
            goal,delta,_=self.step(loop,t)
            self.assertAlmostEqual(goal.sum(),18.)
            if t<18.38 or t>18.64:np.testing.assert_allclose(goal,3.)
            if t==18.59:self.assertGreater(goal[5],goal[4])
            if t==18.65:self.assertAlmostEqual(delta[3,0],.00022)
            if t<18.555 or t>18.89:np.testing.assert_allclose(delta,0.)

    def test_level_at_table_only(self):
        loop=TransferSupport(dict(level_deg=1.))
        for t in (6.2,15.,17.5,18.42,19.):
            _,shift,_=self.step(loop,t)
            want=np.zeros_like(shift)
            if t==18.42:
                want[3:,1]=-np.deg2rad(1.)*np.array([.038,.047,.029])
            np.testing.assert_allclose(shift,want)

    def test_slow_extension(self):
        loop=TransferSupport(dict(tip_extend=4.,tip_rise=.17,tip_fall=.31,tip_lag=-.058))
        for start in (0.,4.):
            for t,angle in ((.72,0.),(.81,2.),(.9,4.),(1.113,2.),(1.27,0.)):
                _,_,delta=self.step(loop,start+t)
                self.assertAlmostEqual(np.rad2deg(delta[44]),-angle)

    def test_arc_right_is_tangential_and_transient(self):
        loop = TransferSupport(dict(arc_right=.8))
        for t, mm in ((.82, 0.), (.93, .4), (1.05, .8), (1.63, 0.), (5.05, 0.)):
            _, shift, _ = self.step(loop, t)
            expected = np.zeros_like(shift)
            expected[:3, 1] = -mm / 1000
            np.testing.assert_allclose(shift, expected)


class TestFeatherMetrics(unittest.TestCase):
    def test_weak_contact_without_bridging_airborne_motion(self):
        n = 6780
        z = dict(t=(np.arange(n)-2800)/500, h=np.zeros((n, 6)), fn=np.zeros((n, 6)),
                 factor=np.ones((n, 6, 1)), grip=np.ones((n, 2)))
        z['grip'][2900:2905, 1] = z['grip'][4900:4905, 1] = 0.
        # Two contact runs straddle the first opening and closing command.
        z['h'][2899:2907, 4] = np.array([0, 1, 11, 12, 32, 34, 37, 38]) / 1000
        z['h'][2907:, 4] = .038
        z['fn'][2899:2907, 4] = [1., .5, 0., 0., .25, .8, 1., 1.]
        z['factor'][2904, 4, 0] = .8
        result = drag(z)
        for key, mm in dict(contact_path_mm=7, weak_path_mm=3, boundary_path_mm=30,
                            open_path_mm=6, saturated_path_mm=2, release_mm=1, approach_mm=5).items():
            self.assertAlmostEqual(result[key], mm, msg=key)
        self.assertEqual([e['contact_ms'] for e in result['events']], [2, 4, 0, 0])

    def test_reject_slip_or_tension_regression(self):
        motion = dict(worst_40ms_deg=8., rms_accel_rad_s2=2., rms_jerk_rad_s3=40.)
        recent = dict(path_by_pad_mm=[0.]*4+[10., 0.], axial_path_mm=25., min_N=.08,
                      p01_N=.12, drag=dict(weak_path_mm=2., open_path_mm=1.),
                      motion=dict(left=motion, right=motion))
        old = dict(recent, path_by_pad_mm=[0.]*4+[8., 0.], min_N=.09)
        current = dict(recent, path_by_pad_mm=[0.]*4+[7., 0.], axial_path_mm=22.,
                       min_N=.095, p01_N=.13, min_high_load_ms=190, min_receiver_N=2.1,
                       min_direct_N=2.1, drag=dict(weak_path_mm=1., open_path_mm=.5))
        self.assertTrue(all(improves(old, recent, current).values()))
        for gate, change in (
                ('left_index', dict(path_by_pad_mm=old['path_by_pad_mm'])),
                ('sum_path', dict(axial_path_mm=26.)),
                ('minimum', dict(min_N=.0949)),
                ('lower_tail', dict(p01_N=.11))):
            self.assertFalse(improves(old, recent, dict(current, **change))[gate], gate)
        self.assertFalse(improves(dict(old, min_N=.10), recent, current)['minimum'])
        self.assertFalse(improves(recent, recent, dict(current, path_by_pad_mm=[0.]*4+[9., 0.]))['left_index'])


if __name__ == '__main__':
    unittest.main()

