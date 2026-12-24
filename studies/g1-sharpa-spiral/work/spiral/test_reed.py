import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from unittest.mock import patch

import numpy as np

import cove_evidence as cove
import cove_motion
import reed_evidence as reed
import reed_motion


class ReedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = reed.read(reed.BASE + '_cove')

    def candidate(self):
        # Synthetic comparison rows for testing decision boundaries only.
        data = deepcopy(self.base)
        data['case'] = 'example'
        for row in data['pairs']:
            row['after_solver_gap_mm'] += .0001
            row['after']['gap_mm'] += .0001
            row['after']['left_stats']['full'] -= .1
        coarse, fine = data['pairs']
        coarse['after_precut']['min_N'] += .0001
        coarse['after_precut']['common_min_N'] += .0001
        fine['after_precut']['min_N'] -= .0001
        with redirect_stdout(StringIO()):
            return reed.comparison('example', self.base, data)

    def failures(self, row):
        return {gate for gate, ok in reed.goals(row).items() if not ok}

    def test_previous_release_replays_unchanged(self):
        with redirect_stdout(StringIO()):
            rebuilt = cove.comparison(reed.BASE, reed.read(cove.BASE + '_bay'),
                                      reed.read(reed.BASE + '_bay'))
        self.assertEqual(rebuilt, self.base)
        self.assertEqual(cove_motion.check(reed.BASE), reed.read(reed.BASE + '_impact'))

    def test_rms_and_both_clearance_grids_must_improve(self):
        report = self.candidate()
        self.assertTrue(report['passed'])
        for row in report['pairs']:
            row['after']['left_stats']['full'] = row['before']['left_stats']['full']
            self.assertEqual(self.failures(row), {'full_rms_drop'})
            row['after']['gap_mm'] = row['before']['gap_mm']
            row['after_solver_gap_mm'] = row['before_solver_gap_mm']
            self.assertEqual(self.failures(row), {'full_rms_drop', 'solver_gap', 'common_gap'})

    def test_native_cut_floor_on_each_grid(self):
        coarse, fine = self.candidate()['pairs']
        coarse['after_precut']['min_N'] = coarse['before_precut']['min_N']
        self.assertEqual(self.failures(coarse), {'coarse_cut_gain'})
        fine['after_precut']['min_N'] = fine['hold_limits']['bayf4_cut_N']
        self.assertEqual(self.failures(fine), {'fine_cut_retained'})
        for row in (coarse, fine):
            row['after_precut']['nonpositive_steps'] = 1
            self.assertIn('signed_cut', self.failures(row))

    def test_retention_gates_on_both_rates(self):
        coarse, fine = self.candidate()['pairs']
        coarse['after_native']['peak'] = coarse['hold_limits']['bayf4_peak']
        self.assertEqual(self.failures(coarse), {'coarse_peak_retained'})
        fine['after_native']['peak'] = fine['hold_limits']['native_peak']
        self.assertEqual(self.failures(fine), {'catch4'})
        for row in (coarse, fine):
            row['after']['drift_mm'] = 2.9
            row['after']['path_mm'][1] = 4.10
            row['after_middle']['path_mm'] = .011
            self.assertTrue({'axial', 'index_slip', 'middle4'} <= self.failures(row))

    def test_reference_identity(self):
        with self.assertRaisesRegex(ValueError, 'new paired trial'):
            reed.previous(reed.BASE, certify_raw=True)
        data = deepcopy(self.base)
        data['case'] = 'example'
        data['pairs'][0]['hold_limits']['full_rms'] += 1.
        with self.assertRaisesRegex(ValueError, 'different ashu2'):
            reed.comparison('example', self.base, data)

    def test_historical_raw_verification_is_read_only(self):
        refs = ('ashu2', 'example', 'bayf4', 'covc2')
        calls = []

        def stored(label, result, write):
            calls.append((label, write))
            return result

        with patch.object(cove.prior, 'previous', return_value=refs) as replay, \
                patch.object(cove.prior, 'comparison') as compare, \
                patch.object(cove, 'stored', side_effect=stored):
            cove.previous('example', certify_raw=True, references=(reed.BASE,))
            replay.assert_called_once_with('example', certify_raw=True, references=('bayf4', 'covc2'))
            compare.assert_any_call('covc2', 'ashu2', 'covc2', raw=True)
            self.assertEqual(calls, [('bayf4_bay', False), ('example_bay', True), ('covc2_bay', False)])

    def test_rms_clock_and_joint_coverage(self):
        for shape in ((16000, 22), (16001, 21)):
            with self.assertRaisesRegex(ValueError, 'complete 500 Hz'):
                reed_motion.left_rms(np.ones(shape))
        q = np.zeros((16001, 22))
        q[3205, -1] = 1.e-6
        stats = reed_motion.left_rms(q)
        self.assertEqual(stats['samples'], 15998)
        self.assertEqual([event['samples'] for event in stats['windows']], [100, 100, 500])
        self.assertEqual([event['energy_share'] for event in stats['windows']], [1., 0., 0.])
        expected = 500.**3 * 1.e-6 * np.sqrt(20/(22*15998))
        self.assertAlmostEqual(stats['rms_rad_s3'], expected)

    def test_whole_run_and_per_window_measurements(self):
        audits = cove_motion.validate_pair(reed.BASE, self.base)
        for suffix, hz, audit, pair in zip(('', 'Half'), reed.HZ, audits, self.base['pairs'], strict=True):
            sample = reed_motion.measure_run(reed.BASE, suffix, hz, audit, pair, 'after')
            self.assertAlmostEqual(sample['left_jerk']['rms_rad_s3'], pair['after']['left_stats']['full'])
            altered = deepcopy(pair)
            altered['after_replay']['sha256']['left'] = '0'*64
            with self.assertRaisesRegex(ValueError, 'left joint data'):
                reed_motion.measure_run(reed.BASE, suffix, hz, audit, altered, 'after')


if __name__ == '__main__':
    unittest.main()
