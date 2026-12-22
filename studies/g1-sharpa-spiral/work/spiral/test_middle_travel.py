"""Reference-space checks for the fourth-transfer and thumb adjustments."""
import unittest
import numpy as np
from reserve_plan import prepare
from test_poise import AXIS, NORMAL, command
from winding_support import TransferSupport


class Travel(unittest.TestCase):
    def test_handle_approach(self):
        for t,lag in ((14.81,0.),(14.95,.6),(14.985,.3),(15.013,0.)):
            ctrl=TransferSupport(dict(shear_seat=.8,shear_lag=.6))
            command(ctrl,t)
            offsets=np.zeros((6,3))
            ctrl.guide_shear(offsets,AXIS)
            expected=np.array([ctrl.seat_m,.001*(.8-lag),.001*(.8-lag),0.,0.,0.])
            if t<14.82:
                expected[:3]=ctrl.seat_m
            np.testing.assert_allclose(offsets,expected[:,None]*AXIS,atol=1.e-15)
        for bad in (-.001,.901,np.nan):
            with self.assertRaises(ValueError):
                TransferSupport(dict(shear_lag=bad))

    def test_draw_redistribution_preserves_endpoint(self):
        ctrl=TransferSupport(dict(cut_draw=.4,cut_finish=.4))
        for t,mm in [(14.955,0.),(14.990,.2),(15.025,.4),(15.10,.4),(15.38,0.)]:
            command(ctrl,t)
            self.assertAlmostEqual(ctrl.draw_m,.001*mm)
        for bad in (-.001,.401,np.nan):
            with self.assertRaises(ValueError):
                TransferSupport(dict(cut_draw=.4,cut_finish=bad))

    def test_right_index_follows_only_when_left_loaded(self):
        def correction(ctrl,t,left):
            loads=np.arange(1.,7.)
            ctrl.load(t,.37,loads,[.08,left])
            offsets=np.zeros((6,3))
            ctrl.guide(offsets,AXIS,NORMAL)
            return offsets,loads

        old=TransferSupport({})
        new=TransferSupport(dict(release_follow=.18))
        for t,mm in [(2.498,0.),(2.5615,-.09),(2.64,-.18),
                     (2.828,-.09),(2.917,0.),(6.60,0.)]:
            for left,scale in [(0.,0.),(.04,.5),(.08,1.)]:
                u,loads=correction(new,t,left)
                v,reference=correction(old,t,left)
                expected=np.zeros_like(u)
                expected[1]=.001*mm*scale*AXIS
                np.testing.assert_allclose(u-v,expected,atol=1.e-15)
                np.testing.assert_array_equal(loads,reference)
        for bad in (-.001,.401,np.nan,np.inf):
            with self.assertRaises(ValueError):
                TransferSupport(dict(release_follow=bad))

    def test_support_between_frames(self):
        from juniper_contact import support
        for hz in (2000,4000):
            x=np.zeros((round(.7*hz),4))
            x[:,0]=23.9+np.arange(len(x))/hz
            x[:hz//4,2]=.8
            x[hz//8:,1]=.18
            self.assertEqual(support(x,hz)['unsupported'],0)
            x[hz//4+1,1]=0.
            self.assertTrue((x[::hz//500,1][x[::hz//500,2]==0.]>.001).all())
            self.assertEqual(support(x,hz)['unsupported'],1)
            with self.assertRaises(ValueError):
                support(x[1:],hz)

    def test_travel_independent_of_saturation(self):
        from juniper_contact import measure
        row = dict(normal_N=[.8]*12, axial_N=[.4]*12, mu=1.25,
                   position_mm=[29.,29.125,29.0625]+[29.]*9)
        m = measure(row)
        self.assertEqual(m['at_limit'],0)
        self.assertEqual(m['axial_range_mm'],.125)
        self.assertEqual(m['axial_travel_mm'],.25)
        row['axial_N'][4] = -1.
        self.assertEqual(measure(row)['at_limit'],1)
        row['normal_N'][3] = 0.
        with self.assertRaises(ValueError):
            measure(row)

    def test_one_pad_along_axis_only(self):
        ctrl = TransferSupport(dict(middle_travel=.24))
        legacy = TransferSupport({})
        for t in (0., 5., 6.295, 6.3475, 6.402, 6.535, 6.64, 7.):
            u, loads = command(ctrl, t)
            v, reference = command(legacy, t)
            np.testing.assert_array_equal(loads, reference)
            np.testing.assert_array_equal(u[:5], v[:5])
            mm = .24 if t == 6.402 else .12 if t in (6.3475, 6.535) else 0.
            np.testing.assert_allclose(u[5]-v[5], .001*mm*AXIS, atol=1.e-15)

    def test_lead_is_in_physical_time(self):
        for hz in (500, 2000, 4000):
            t = round(6.324*hz)/hz
            a = TransferSupport(dict(middle_travel=.19, middle_lead_ms=10.))
            b = TransferSupport(dict(middle_travel=.19))
            command(a,t)
            command(b,t+.01)
            self.assertAlmostEqual(a.middle_axial,b.middle_axial,places=15)

    def test_thumb_correction_respects_tripod(self):
        jac = np.random.default_rng(34).normal(size=(9,20))
        def contacts(q, derivative):
            pos = (jac@q[29:49]).reshape(3,3)
            return (pos,jac) if derivative else pos
        clock = np.arange(0.,32.,.008)
        def path(**opts):
            q = np.zeros((len(clock),58))
            ctrl = TransferSupport(dict(local_thumb=1, palm_bias=.20, **opts))
            prepare(q,clock,.008,contacts,ctrl)
            return q
        prior = path()
        for opts in (dict(lift_room=.005), dict(cradle_room=.008)):
            delta = path(**opts)-prior
            np.testing.assert_allclose(delta[:,29:49]@jac.T,0.,atol=1.e-12)
            np.testing.assert_array_equal(delta[:,:29],0.)
            np.testing.assert_array_equal(delta[:,49:],0.)
            np.testing.assert_array_equal(delta[(clock>=5.6)&(clock<=13.56)],0.)
            np.testing.assert_allclose(np.degrees(delta[(clock>4.65)&(clock<4.85),37]),
                                       -sum(opts.values()), atol=1.e-10)
            late = (clock>=28.20)&(clock<28.40)
            np.testing.assert_allclose(np.degrees(delta[late,37]),
                                       -opts.get('cradle_room',0.),atol=1.e-10)

    def test_limits(self):
        for field, bad in (('middle_travel',.501),('middle_lead_ms',40.1),
                           ('lift_room',.081), ('cradle_room',.081)):
            for value in (bad, -bad, np.inf, np.nan):
                with self.assertRaises(ValueError):
                    TransferSupport({field:value})
