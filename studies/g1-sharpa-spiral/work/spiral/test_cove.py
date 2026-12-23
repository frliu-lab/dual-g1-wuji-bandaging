import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from unittest.mock import patch

import numpy as np

import cove_evidence as cove
import cove_motion as motion


class CoveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.baseline = cove.read(cove.BASE + '_bay')

    def candidate(self):
        # Synthetic comparison rows only. Acceptance of an actual trial additionally
        # requires previous() to replay the archived arrays and raw checks.
        candidate = deepcopy(self.baseline)
        candidate['case'] = 'example'
        for p in candidate['pairs']:
            p['after_solver_gap_mm'] += .0001
            p['after']['gap_mm'] += .0001
        coarse, fine = candidate['pairs']
        coarse['after_native']['peak'] *= .97
        fine['after_precut']['min_N'] += .0001
        with redirect_stdout(StringIO()):
            return cove.comparison(candidate['case'], self.baseline, candidate)

    def failures(self, row):
        return {k for k, v in cove.goals(row).items() if not v}

    def test_no_change_fails_targeted_gates(self):
        with redirect_stdout(StringIO()):
            result = cove.comparison('same', self.baseline, dict(self.baseline, case='same'))
        self.assertFalse(result['passed'])
        coarse, fine = result['pairs']
        self.assertEqual(self.failures(coarse), {'common_gap', 'solver_gap', 'coarse_peak_drop'})
        self.assertEqual(self.failures(fine), {'common_gap', 'solver_gap', 'fine_cut_gain'})

    def test_effects_are_clock_specific(self):
        report = self.candidate()
        self.assertTrue(report['passed'])
        self.assertAlmostEqual(report['coarse_peak_change_pct'], -3.)
        self.assertEqual(report['fine_peak_change_pct'], 0.)
        coarse, fine = report['pairs']
        coarse['after_native']['peak'] = coarse['before_native']['peak']
        self.assertEqual(self.failures(coarse), {'coarse_peak_drop'})
        fine['after_precut']['min_N'] = fine['before_precut']['min_N']
        fine['after_precut']['common_min_N'] += .01
        self.assertEqual(self.failures(fine), {'fine_cut_gain'})
        fine['after_precut']['hz'] = 500
        self.assertIn('signed_cut', self.failures(fine))

    def test_preserve_earlier_limits_without_moving_the_goalposts(self):
        for row in self.candidate()['pairs']:
            row['after']['left_stats']['full'] += .01
            self.assertFalse(self.failures(row))
            row['after']['left_stats']['full'] = row['hold_limits']['full_rms']
            row['after']['drift_mm'] = 2.90
            row['after']['path_mm'][4] = .10
            row['after_touchdown']['recontacts'] = 1
            row['after_release']['native'][1]['peak'] = row['release_limits']['native'][1]['peak']
            self.assertEqual(self.failures(row), {'left_full', 'axial', 'index_slip',
                                                  'uninterrupted_index', 'third_native_peak'})

    def test_guard_published_cases(self):
        with self.assertRaisesRegex(ValueError, 'new paired trial'):
            cove.previous(cove.BASE, certify_raw=True)
        with self.assertRaisesRegex(ValueError, 'new paired trial'):
            cove.prior.previous('reused', certify_raw=True, references=('reused',))

    def test_native_signed_trace_cannot_be_truncated_or_subsampled(self):
        end = 20.6015
        hz = 4000
        data = np.full(round((end-13.56)*hz), .1)
        data[-1] = .04
        summary = dict(samples=len(data), hz=hz, end_exclusive_s=end, min_N=.04,
                       common_min_N=.1, time_s=13.56+(len(data)-1)/hz, nonpositive_steps=0)
        result = motion.cut_timing(data, hz, 20.51, end, summary)
        self.assertEqual(result['lead_ms'], .25)
        self.assertEqual(result['below_50mN_ms'], .25)
        for damaged in (data[:-1], data[::8], -data):
            with self.assertRaisesRegex(ValueError, 'signed native cut interval'):
                motion.cut_timing(damaged, hz, 20.51, end, summary)
        with self.assertRaisesRegex(ValueError, 'changed pre-cut minimum'):
            motion.cut_timing(data, hz, 20.51, end, dict(summary, min_N=.1))
        data[-1] = np.nan
        with self.assertRaisesRegex(ValueError, 'signed native cut interval'):
            motion.cut_timing(data, hz, 20.51, end, summary)

    def test_unchanged_configuration_including_defaults(self):
        def read(label):
            data = cove.read(label)
            if label == cove.BASE + 'Half_audit':
                data['config']['mass'] *= 1.01
            return data
        with patch.object(motion, 'read', side_effect=read):
            with self.assertRaisesRegex(ValueError, 'mismatched control parameters'):
                motion.validate_pair(cove.BASE, self.baseline)

    def test_native_measurements_replay_and_detect_changes(self):
        audits = motion.validate_pair(cove.BASE, self.baseline)
        for audit, suffix, pair, hz in zip(audits, ('', 'Half'), self.baseline['pairs'],
                                           cove.HZ, strict=True):
            case = cove.BASE
            sample = motion.measure_run(case, suffix, hz, audit, pair, 'after')
            self.assertEqual(sample['thumb_palm']['frames'], 32*hz+1)
            self.assertEqual(sample['precut']['min_N'], pair['after_precut']['min_N'])
            altered = deepcopy(pair)
            altered['after_replay']['sha256']['precut'] = '0'*64
            with self.assertRaisesRegex(ValueError, 'signed force or gap data'):
                motion.measure_run(case, suffix, hz, audit, altered, 'after')


if __name__ == '__main__':
    unittest.main()
