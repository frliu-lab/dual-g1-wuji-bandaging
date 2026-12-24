"""New motor targets only. No changes to contact laws or observed states."""
import unittest

import numpy as np

from reserve_plan import prepare, relax_free
from winding_support import TransferSupport


class ReferenceTests(unittest.TestCase):
    def test_free_blend_limits_and_locality(self):
        for dt in (.00025, .0005):
            t = 25.4 + dt*np.arange(-round(1/dt), round(1/dt)+1)
            x = np.broadcast_to(np.abs(t-25.4)[:, None], (len(t), 58)).copy()
            old = x.copy()
            relax_free(x, t, dt, 0.)
            np.testing.assert_array_equal(x, old)
            relax_free(x, t, dt, 25.)
            np.testing.assert_array_equal(x[np.abs(t-25.4)>.26], old[np.abs(t-25.4)>.26])
            np.testing.assert_array_equal(x[:,:36], old[:,:36])
            np.testing.assert_array_equal(x[:,49:], old[:,49:])
            self.assertLess(np.max(np.abs(np.diff(x[:,36:49], n=3, axis=0))),
                            .01*np.max(np.abs(np.diff(old[:,36:49], n=3, axis=0))))

    def test_pass_room_keeps_three_pad_goals(self):
        J = np.random.default_rng(28).normal(size=(9,20))
        def centers(q, jacobian):
            x = (J@q[29:49]).reshape(3,3)
            return (x,J) if jacobian else x
        t = np.arange(11.,12.22,.008)
        def plan(room):
            q = np.zeros((len(t),58))
            prepare(q, t, .008, centers, TransferSupport(dict(
                local_thumb=1., palm_bias=.20, pass_room=room)))
            return q
        change = plan(.004)-plan(0.)
        np.testing.assert_array_equal(change[:,:29], 0.)
        np.testing.assert_array_equal(change[:,49:], 0.)
        np.testing.assert_allclose(change[:,29:49]@J.T, 0., atol=1.e-12)
        np.testing.assert_allclose(change[(t<11.50)|(t>11.86)], 0., atol=1.e-13)
        self.assertAlmostEqual(change[np.argmin(abs(t-11.71)),37], -np.deg2rad(.004))

    def test_cut_targets_have_no_normal_or_right_hand_shift(self):
        ctrl = TransferSupport(dict(finish_draw=.105))
        for t, expected in ((14.95,0.),(14.99,.0525),(15.02,.105),(15.20,0.)):
            ctrl.load(t,.5,np.ones(6),np.zeros(2))
            shift = np.zeros((6,3))
            ctrl.guide_cut(shift,np.array([0.,1.,0.]),np.array([1.,0.,0.]),np.zeros((3,3)))
            np.testing.assert_array_equal(shift[:3],0.)
            np.testing.assert_array_equal(shift[:,1:],0.)
            np.testing.assert_allclose(shift[3:,0],.001*expected, atol=1.e-15)

    def test_arrival_deadband_and_saturation(self):
        for distance, error in ((.749,0.), (.753,0.), (.759,.005), (.820,.025)):
            ctrl=TransferSupport(dict(arrival_gate=.752, late_onset=.754, late_arrival=1.))
            ctrl.approach_clearance(6.284,distance)
            ctrl.approach_clearance(6.292,.800)
            self.assertAlmostEqual(ctrl.late_error,error)
            self.assertAlmostEqual(ctrl.index_open,-.001*error)
        with self.assertRaises(ValueError):
            TransferSupport(dict(arrival_gate=.752,late_onset=.750))

    def test_shear_posture_keeps_the_triple_grasp(self):
        from reed_clearance import prepare as wrist_plan
        rng = np.random.default_rng(7)
        J = rng.normal(size=(9,20))
        grad = rng.normal(size=20)
        def triplet(q, derivative):
            x = (J@q[29:49]).reshape(3,3)
            return (x,J) if derivative else x
        shift = []
        for dt in (.0005,.00025):
            t = 19.84 + np.arange(round(1.68/dt))*dt
            x = np.zeros((len(t),58))
            wrist_plan(x,t,dt,TransferSupport(dict(wrist_space=.32)),triplet,lambda:grad)
            np.testing.assert_array_equal(x[:,:29],0.)
            np.testing.assert_array_equal(x[:,49:],0.)
            np.testing.assert_array_equal(x[:,36:38],0.)
            np.testing.assert_allclose(x[:,29:49]@J.T,0.,atol=1.e-12)
            y=x[:,29:49]@grad
            np.testing.assert_allclose(y[(t<20.05)|(t>21.36)],0.,atol=1.e-11)
            np.testing.assert_allclose(y[(t>20.55)&(t<20.80)],.00032,atol=1.e-11)
            shift.append(y)
        np.testing.assert_allclose(shift[0],shift[1][::2],atol=1.e-12)

    def test_unloaded_means_no_pad_force(self):
        from reed_wrist import free_stats
        q = np.zeros((16001,22))
        force = np.zeros((261,3))
        self.assertEqual(free_stats(q,force)['free_peak_rad_s3'],0.)
        force[142,2]=.0001
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            free_stats(q,force)

    def test_blade_frame_alignment(self):
        ctrl=TransferSupport(dict(edge_follow=1.))
        patch=np.zeros((2,11,3))
        patch[:,:,0]=.0048
        patch[0,:,2]=-.004
        patch[1,:,2]=.006
        ctrl.observe_edge(np.zeros(3),np.eye(3),patch)
        self.assertEqual(ctrl.edge_shift_mm,0.)
        patch[:,:,0]-=.00036
        R=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        C=np.array([.1,.5,.3])
        ctrl.observe_edge(C,R,patch@R.T+C)
        self.assertAlmostEqual(ctrl.edge_shift_mm,.36)
        for t, expected in ((14.70,0.), (14.87,-.00036), (15.04,-.00036), (15.421,0.)):
            ctrl.load(t,.4,np.ones(6),np.zeros(2))
            shift=np.zeros((6,3))
            ctrl.guide_shear(shift,R[:,0])
            np.testing.assert_allclose(shift[:3,1],expected,atol=1.e-15)
            np.testing.assert_array_equal(shift[3:],0.)
            np.testing.assert_array_equal(shift[:3,0],0.)
        patch[:,:,0]-=.002
        ctrl.observe_edge(np.zeros(3),np.eye(3),patch)
        self.assertEqual(ctrl.edge_shift_mm,.52)

    def test_no_observation_outside_strip(self):
        for y in (.002,0.,np.nan):
            patch = np.zeros((2,11,3))
            patch[0,:,2] = .003
            patch[1,:,2] = .003+y
            ctrl=TransferSupport(dict(edge_follow=1.))
            ctrl.observe_edge(np.zeros(3),np.eye(3),patch)
            self.assertEqual(ctrl.edge_shift_mm,0.)

    def test_tilt_only_tracks_observed_error_during_cut(self):
        for invalid in (dict(edge_tilt=.04),dict(edge_follow=.8,edge_tilt=-.05),
                        dict(edge_follow=.8,cut_tilt=.60,edge_tilt=.06)):
            with self.assertRaises(ValueError):
                TransferSupport(invalid)
        ctrl=TransferSupport(dict(cut_tilt=.38,edge_tilt=.06,edge_follow=1.))
        for pos, tilt in ((.0048,.38),(.0044,.44)):
            web=np.zeros((2,11,3))
            web[0,:,2]=-.003
            web[1,:,2]=.004
            web[:,:,0]=pos
            ctrl.observe_edge(np.zeros(3),np.eye(3),web)
            for t, expected in ((14.69,0.),(15.,tilt),(15.385,0.)):
                ctrl.load(t,.4,np.ones(6),np.zeros(2))
                self.assertAlmostEqual(np.rad2deg(ctrl.cut_angle),expected)

    def test_guardrails(self):
        for name, limit in [('pass_room',.05),('wrist_space',.65),('edge_follow',1.5),('free_ms',45.),('finish_draw',.25)]:
            for val in [-.01, limit+.001, np.nan]:
                with self.assertRaises(ValueError):
                    TransferSupport({name:val})
        with self.assertRaises(ValueError):
            TransferSupport(dict(cut_draw=2.45,finish_draw=.12))


if __name__=='__main__':
    unittest.main()
