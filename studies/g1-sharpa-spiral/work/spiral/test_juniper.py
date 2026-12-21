"""Regression tests for native left middle pad slip and public comparisons."""
import copy
import unittest
from unittest.mock import patch

import numpy as np

from juniper_archive import middle_chart, transfer
from juniper_evidence import BASE, HZ, archived_middle, compare, goals, middle, verify


def sample():
    return dict(before_middle=dict(path_mm=.1, whole_mm=.22),
                after_middle=dict(path_mm=.06, whole_mm=.20),
                before=dict(gap_mm=.063), after=dict(gap_mm=.065),
                before_solver_gap_mm=.06299, after_solver_gap_mm=.06499,
                before_native=dict(peak=20000., rms=700.),
                after_native=dict(peak=19800., rms=720.),
                after_touchdown=dict(recontacts=0, free_after_onset_ms=0.))


class Juniper(unittest.TestCase):
    def test_native_increments_before_millisecond_resampling(self):
        for hz in HZ:
            a = np.zeros((round(7.96 * hz), 6))
            first, stop = round(6.10 * hz), round(7.10 * hz)
            a[:, 4] = .001
            a[first - 1, 5] = .02
            a[first, 5] = .01
            a[first + 1, 5] = .03
            a[stop - 1, 5] = .05
            a[stop, 5] = .06
            stats = middle(a, hz)
            self.assertAlmostEqual(stats['whole_mm'], .17)
            self.assertAlmostEqual(stats['path_mm'], .09)
            self.assertEqual(len(stats['profile_mm']), 1001)
            self.assertEqual(stats['profile_mm'][0], 0.)
            np.testing.assert_allclose(stats['profile_mm'][1:-1], .04)
            self.assertEqual(stats['path_mm'], stats['profile_mm'][-1])

    def test_invalid_increments_and_clocks(self):
        for hz in HZ:
            a = np.zeros((round(7.96 * hz), 6))
            for bad in (a[:-1], a[:, :-1], a[::2]):
                with self.assertRaisesRegex(ValueError, 'increments'):
                    middle(bad, hz)
            for value in (-1.e-12, np.nan, np.inf):
                a[10, 5] = value
                with self.assertRaisesRegex(ValueError, 'increments'):
                    middle(a, hz)
            with self.assertRaisesRegex(ValueError, 'grid'):
                archived_middle(BASE, 'Half' if hz == 2000 else '', hz, {})

    def test_timing_tamper_even_when_whole_distance_matches(self):
        a = np.zeros((15920, 6))
        a[12201, 5] = .07
        with patch('juniper_evidence.np.load') as load:
            load.return_value.__enter__.side_effect = [
                {'x_slip': a}, {'x_path': np.roll(a, -100, axis=0)}]
            with self.assertRaises(AssertionError):
                archived_middle('x', '', 2000, dict(path_mm=a.sum(0)))

    def test_all_gates_are_independent(self):
        for field, value, gate in (
                ('after_middle.path_mm', .070001, 'fourth_middle'),
                ('after_middle.whole_mm', .22, 'whole_middle'),
                ('after.gap_mm', .063, 'sampled_clearance'),
                ('after_native.peak', 22001., 'native_peak'),
                ('after_native.rms', 771., 'native_rms'),
                ('after_touchdown.recontacts', 1, 'uninterrupted_index'),
                ('after_touchdown.free_after_onset_ms', .25, 'uninterrupted_index')):
            pair = sample()
            self.assertTrue(all(goals(pair).values()))
            group, key = field.split('.')
            pair[group][key] = value
            self.assertFalse(goals(pair)[gate])
        pair = sample()
        pair['after_native'].update(peak=22000., rms=770.)
        pair['after_middle']['path_mm'] = pair['before_middle']['path_mm'] * .70
        self.assertTrue(all(goals(pair).values()))
        pair['after_solver_gap_mm'] = pair['before_solver_gap_mm']
        self.assertFalse(goals(pair)['native_clearance'])

    def test_prior_gates_and_saved_report(self):
        with self.assertRaisesRegex(ValueError, 'new paired trial'):
            compare(BASE)
        with patch('juniper_evidence.prior.verify', side_effect=ValueError('earlier gate')):
            with self.assertRaisesRegex(ValueError, 'earlier gate'):
                compare('x')
        with patch('juniper_evidence.compare', return_value=dict(passed=True, case='x')), \
                patch('juniper_evidence.read', return_value=dict(passed=True, case='y')):
            with self.assertRaisesRegex(ValueError, 'changed middle'):
                verify('x')

    def test_movie_chart_scale_clock_samples_and_transfer_totals(self):
        doc = dict(pairs=[sample(), sample()])
        doc['pairs'][1]['after_middle']['path_mm'] = .04
        qa = dict(middle_window_s=[11.70, 12.70], middle_hz=[2000, 4000],
                  middle_pad='left_middle', middle_display_hz=100, middle_limit_mm=.10)
        for role in ('before', 'after'):
            rows = [p[role + '_middle'] for p in doc['pairs']]
            for row in rows:
                row['profile_mm'] = np.linspace(0., row['path_mm'], 1001).tolist()
            qa[role] = dict(middle=copy.deepcopy(rows))
            qa[role + '_middle_mm'] = [r['path_mm'] for r in rows]
        middle_chart(qa, doc)
        with self.assertRaisesRegex(ValueError, 'scale'):
            middle_chart(dict(qa, middle_limit_mm=.08), doc)
        with self.assertRaisesRegex(ValueError, 'metadata'):
            middle_chart(dict(qa, middle_hz=[4000, 2000]), doc)
        qa['after']['middle'][0]['profile_mm'][462] += .001
        with self.assertRaisesRegex(ValueError, 'samples'):
            middle_chart(qa, doc)
        with patch('juniper_archive.check_transfer') as check:
            transfer(qa, doc, [])
            check.assert_called_once_with(qa, doc, [])
            qa['after_middle_mm'].reverse()
            with self.assertRaisesRegex(ValueError, 'totals'):
                transfer(qa, doc, [])


if __name__ == '__main__':
    unittest.main()
