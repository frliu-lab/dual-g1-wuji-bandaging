"""Kinematic request checks for the axial follow-through on the left index."""
import unittest

import numpy as np

from winding_support import TransferSupport


def request(gain, gap, hz, earlier=0., rise=0., thumb=0., lead=0.):
    options = dict(arrival_gate=.752, arrival_trim=.83, close_gain=22.9154,
                   close_limit=.040, rise_lag_ms=3., close_middle=.68,
                   seat_follow=gain, seat_recovery_ms=earlier, seat_rise_ms=rise,
                   seat_opposition=thumb, seat_lead=lead)
    controller = TransferSupport(options)
    axis = np.array([0., .6, .8])
    normal = np.tile([1., 0., 0.], (6, 1))
    changes = []
    for tick in range(round(6.284*hz), round(6.464*hz), hz//500):
        t = tick/hz
        controller.load(t, .33, np.zeros(6), np.array([.2, 0.]))
        if 6.283 < t < 6.458:
            controller.approach_clearance(t, gap if abs(t-6.284) < .0001 else .711)
        correction = np.zeros((6, 3))
        controller.guide(correction, axis, normal)
        changes.append(correction)
    return np.asarray(changes)


class FollowTest(unittest.TestCase):
    def test_seam_observation_and_return(self):
        # The weighted seam intersection is sampled in the blade frame.
        # A centred web receives no extra tilt. Right shear trim remains
        # zero for small offsets inside the prior dead band.
        for x,weight in [(4.85,0.),(4.77,.5),(4.73,1.)]:
            opts=dict(edge_follow=1.,cut_tilt=.38)
            ref=TransferSupport(opts.copy())
            ctrl=TransferSupport(dict(opts,seam_pitch=.1))
            patch=np.zeros((2,11,3))
            patch[:, :, 0]=x/1000.
            patch[:,:,2]=np.array([[-.001],[.001]])
            for driver in (ref,ctrl):
                driver.observe_edge(np.zeros(3),np.eye(3),patch)
                self.assertEqual(driver.edge_shift_mm,0.)
            for time,amount in [(14.70,0.),(14.90,weight),(15.40,0.)]:
                for driver in (ref,ctrl):
                    driver.load(time,.32,np.zeros(6),np.array([.2,.2]))
                self.assertAlmostEqual(np.rad2deg(ctrl.cut_angle-ref.cut_angle),.1*amount)
        for opts in (dict(seam_pitch=.1),dict(seam_pitch=.19,edge_follow=1.),
                     dict(edge_tilt=.1,seam_pitch=.05,edge_follow=1.),
                     dict(cut_tilt=.63,seam_pitch=.05,edge_follow=1.)):
            with self.assertRaises(ValueError):
                TransferSupport(opts)

    def test_donor_and_approach_unchanged(self):
        relief = request(2., .716, 4000) - request(0., .716, 4000)
        np.testing.assert_array_equal(relief[:, [0,1,2,3,5]], 0.)
        np.testing.assert_array_equal(relief[:, 4, 0], 0.)
        np.testing.assert_allclose(relief[:18], 0., atol=1.e-16)
        np.testing.assert_allclose(relief[86:], 0., atol=1.e-16)
        peak = .000080*np.tanh(22.9154*.002/.040)
        np.testing.assert_allclose(relief[40, 4], peak*np.array([0., .6, .8]))
        lengths = np.linalg.norm(relief[:,4], axis=1)
        self.assertTrue(np.all(np.diff(lengths[:41]) >= -1.e-16))
        self.assertTrue(np.all(np.diff(lengths[40:]) <= 1.e-16))

    def test_identical_sensing_identical_request(self):
        for gap in (.714, .716, .718, .719):
            np.testing.assert_array_equal(request(1., gap, 2000), request(1., gap, 4000))

    def test_recovery_after_seating(self):
        original = request(4., .715, 2000)
        fast = request(4., .715, 4000, 52.)
        np.testing.assert_allclose(fast[:43], original[:43], atol=1.e-16)
        self.assertGreater(original[60,4,2], 0.)
        np.testing.assert_allclose(fast[60:,4,2], 0., atol=1.e-16)
        for gain, earlier in [(0., 4.), (1., -.01), (1., 58.01)]:
            with self.assertRaises(ValueError):
                request(gain, .715, 2000, earlier)

    def test_shorter_rise_moves_return_forward(self):
        short = request(2., .716, 4000, 52., 24.)
        regular = request(2., .716, 4000, 52., 44.)
        np.testing.assert_array_equal(regular, request(2., .716, 2000, 52.))
        # Compare only the axial components. Radial targets for the
        # middle and index fingers still use their own approach times.
        np.testing.assert_allclose(short[29:51,4,1:], regular[39:61,4,1:], atol=1.e-16)
        for gain, rise in [(0., 24.), (2., 19.99), (1., 44.01)]:
            with self.assertRaises(ValueError):
                request(gain, .715, 4000, rise=rise)

    def test_opposing_pad_does_not_alter_initial_approach(self):
        neutral=request(2., .716, 4000)
        for thumb in (-.15, .20):
            offset=request(2., .716, 4000, thumb=thumb)-neutral
            np.testing.assert_array_equal(offset[:,[0,1,2,4,5]],0.)
            np.testing.assert_allclose(offset[:29],0.,atol=1.e-16)
            np.testing.assert_allclose(offset[85:],0.,atol=1.e-16)
            expected=.00004*np.tanh(22.9154*.002/.040)*thumb
            np.testing.assert_allclose(offset[48,3],[expected,0.,0.],atol=1.e-16)
        with self.assertRaises(ValueError):
            request(0., .716, 4000, thumb=.1)
        for thumb in (-.31,.31):
            with self.assertRaises(ValueError):
                request(2., .716, 4000, thumb=thumb)

    def test_dead_zone_and_bounds(self):
        for gap in (.719, .72, .765):
            np.testing.assert_array_equal(request(8., gap, 2000), request(0., gap, 2000))
        for gain in (-.001, 8.001, np.nan, np.inf):
            with self.assertRaises(ValueError):
                request(gain, .716, 2000)
        with self.assertRaises(ValueError):
            TransferSupport(dict(seat_follow=1.))
        delta = request(8., .1, 2000) - request(0., .1, 2000)
        self.assertLessEqual(np.linalg.norm(delta[:,4], axis=1).max(), .0003200001)

    def test_centred_stroke(self):
        nominal = request(2., .716, 4000, rise=24.)
        centred = request(2., .716, 4000, rise=24., lead=.5)
        np.testing.assert_array_equal(centred[:8], nominal[:8])
        np.testing.assert_allclose(centred[17,4,1:], -.5*nominal[29,4,1:])
        np.testing.assert_allclose(centred[29,4,1:], .5*nominal[29,4,1:])
        for lead in (-.1,1.01):
            with self.assertRaises(ValueError):
                request(2., .716, 4000, lead=lead)


if __name__ == '__main__':
    unittest.main()
