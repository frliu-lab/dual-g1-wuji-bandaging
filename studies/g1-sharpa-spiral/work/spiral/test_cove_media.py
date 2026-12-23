"""Coarse handoff replay should be tied to actual solver samples and the rendered hand."""
import unittest

import numpy as np

import cove_focus as focus
from cove_movie import deltas


def fixture():
    q = np.zeros((2080,22))
    # This impulse is between 500 Hz samples. A decimated replay loses it.
    q[599,11] = 5.e-7
    return dict(dt=.0005, fourth_left=q, q=np.zeros((16001,58)), body_q=np.zeros((16001,80)))


def pair(step, before, after):
    return dict(dt_ms=step, before_native=dict(peak=before), after_native=dict(peak=after),
                before=dict(left_stats=dict(full=83.)), after=dict(left_stats=dict(full=82.)),
                before_precut=dict(min_N=.046), after_precut=dict(min_N=.048),
                before_solver_gap_mm=.0651, after_solver_gap_mm=.0652)


class CoveMediaTests(unittest.TestCase):
    def test_native_impulse_invisible_at_common_rate(self):
        z = fixture()
        row = focus.fourth(z['fourth_left'], 2000)
        times, curve = focus.envelope(z, row)
        self.assertEqual(curve.size, 2000)
        self.assertAlmostEqual(curve.max(), 12000.)
        self.assertEqual(times[curve.argmax()], row['time_s'])
        self.assertEqual(focus.anatomy(row['joint']), ('left_middle_PIP', 'middle'))
        self.assertEqual(focus.fourth(z['q'][5840:6360,36:58],500)['peak'], 0.)

    def test_bad_rate_or_body_pose(self):
        z = fixture()
        row = focus.fourth(z['fourth_left'], 2000)
        with self.assertRaises(ValueError):
            focus.envelope(dict(z, dt=.00025), row)
        z['body_q'][6000,40] = .01
        with self.assertRaises(AssertionError):
            focus.envelope(z, row)

    def test_different_signs_for_two_grids(self):
        report = dict(pairs=[pair(.5,16000.,14000.), pair(.25,24000.,25500.)],
                      coarse_peak_change_pct=-12.5, fine_peak_change_pct=6.25)
        self.assertEqual(deltas(report)['badge_dt_ms'], .5)
        self.assertEqual(deltas(report)['coarse_peak_change_pct'], -12.5)
        self.assertEqual(deltas(report)['fine_peak_change_pct'], 6.25)
        with self.assertRaises(ValueError):
            deltas(dict(report, coarse_peak_change_pct=6.25))

    def test_video_clock(self):
        self.assertEqual(len(focus.TICKS),160)
        self.assertEqual((focus.START-560)//4,146)
        self.assertEqual((focus.END-560)//4,186)
        self.assertAlmostEqual(focus.xp(focus.START/100),625.)
        self.assertAlmostEqual(focus.xp(focus.END/100),1850.)


if __name__ == '__main__':
    unittest.main()
