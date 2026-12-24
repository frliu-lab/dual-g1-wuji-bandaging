"""Keep the force onset, fourth-handoff jerk and full-motion thumb gap distinct."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import iris_focus as focus
from hemlock_evidence import contact_events
from iris_movie import BASE, RATES, comparison, deltas, verify_badges
from test_fern_media import report as earlier_report


def sample(hz, first, shift=1):
    trace = np.zeros((round(7.96*hz), 6))
    i = round((11.90-5.6)*hz)+shift
    trace[i:, 1] = .24
    trace[i, 1] = first
    trace[i-1, 3] = .002
    return trace, i


def report():
    data = dict(earlier_report(), baseline=BASE)
    for p, hz in zip(data['pairs'], RATES, strict=True):
        for role, val in [('before', .15), ('after', .11 if hz == 2000 else .16)]:
            p[role+'_touchdown'] = contact_events(sample(hz, val)[0], hz)
    return data


class IrisMediaTests(unittest.TestCase):
    def test_first_force_invisible_on_500_hz_grid(self):
        for hz, n in zip(RATES, (49,97), strict=True):
            trace, i = sample(hz, .103)
            t, wave = focus.waveform(trace, hz, contact_events(trace, hz))
            self.assertEqual(len(t), n)
            self.assertEqual((t[0], t[-1]), focus.WINDOW_MS)
            self.assertEqual(wave[t == 0.].item(), .103)
            self.assertTrue((wave[t < 0.] == 0.).all())
            self.assertEqual(wave.max(), .24)
            self.assertFalse((trace[::hz//500,1] == trace[i,1]).any())
            np.testing.assert_array_equal(np.diff(t), 1000./hz)

    def test_contact_alignment_and_nonrounded_zero(self):
        for x in focus.COLS:
            self.assertEqual(focus.xp(x,-4), x+245)
            self.assertEqual(focus.xp(x,20), x+878)
        trace, _ = sample(4000, .1249, 3)
        ref, _ = sample(4000, .1249, 1)
        touch = contact_events(trace, 4000)
        with self.assertRaises(ValueError):
            focus.waveform(ref, 4000, touch)
        with self.assertRaises(ValueError):
            focus.waveform(trace, 2000, touch)
        touch['events'][0]['first_N'] = .125
        with self.assertRaises(ValueError):
            focus.waveform(trace, 4000, touch)

    def test_recontacts_invalid_even_after_20_ms(self):
        trace, i = sample(2000, .119)
        trace[i+80,1] = 0.
        with self.assertRaises(ValueError):
            focus.waveform(trace, 2000, contact_events(trace, 2000))

    def test_native_jerk_and_fine_load_can_rise(self):
        data = report()
        for clock, p in zip(('coarse','fine'), data['pairs'], strict=True):
            p['after_native']['peak'] = p['before_native']['peak']*1.03125
            data[clock+'_peak_change_pct'] = 3.125
        out = deltas(data)
        a, b = out['index_touchdown']
        self.assertLess(a['change_pct'], 0.)
        self.assertGreater(b['change_pct'], 0.)
        self.assertEqual(out['native_handoff'][0]['after']['peak'], 16500.)
        self.assertAlmostEqual(out['displayed_measures'][1]['after']['gap_um'], 65.32)

    def test_wrong_clock_zero_force_and_false_improvements(self):
        data = report()
        data['pairs'].reverse()
        with self.assertRaises(ValueError):
            deltas(data)
        for first in (0., .15, .18, float('nan')):
            data = report()
            data['pairs'][0]['after_touchdown']['events'][0]['first_N'] = first
            with self.assertRaises(ValueError):
                deltas(data)
        for i in range(2):
            data = report()
            p = data['pairs'][i]
            p['after_solver_gap_mm'] = p['before_solver_gap_mm']
            with self.assertRaises(ValueError):
                deltas(data)

    def test_local_and_public_badges_must_match(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root/'trial_iris.json'
            data = report()
            source.write_text(json.dumps(data))
            dest = root/'trial_verified'
            dest.mkdir()
            item = dict(trial='trial', baseline=BASE, displayed_dt_ms=.5, **deltas(data))
            (dest/'grip_checks.json').write_text(json.dumps(item))
            local = dest/'transfer_checks.json'
            local.write_text(json.dumps([item]))
            verify_badges(root, 'trial', True)
            item['index_touchdown'][1]['after']['first_N'] += .00001
            local.write_text(json.dumps([item]))
            with self.assertRaises(ValueError):
                verify_badges(root, 'trial', True)
            source.write_text(json.dumps(dict(data, baseline='rdfl4')))
            with self.assertRaises(ValueError):
                comparison(root, 'trial')


if __name__ == '__main__':
    unittest.main()
