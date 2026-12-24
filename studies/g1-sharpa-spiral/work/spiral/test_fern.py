import math
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from unittest.mock import patch

import numpy as np

import cove_motion
import fern_evidence as fern
import fern_motion
import fern_release
import fern_wrist
import reed_motion
import reed_wrist


class FernTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = fern.read(fern.BASE + '_reed')

    def candidate(self, *, unchanged=False):
        # Unit-test boundaries in memory. No trajectory or report is written.
        trial = deepcopy(self.base)
        trial['case'] = 'example'
        if not unchanged:
            for row in trial['pairs']:
                row['after_solver_gap_mm'] += .0001
                row['after']['gap_mm'] += .0001
                row['after_native']['peak'] = .99 * row['before_native']['peak']
        with redirect_stdout(StringIO()):
            return fern.comparison(trial['case'], self.base, trial)

    def failed(self, row):
        return {name for name, ok in fern.goals(row).items() if not ok}

    def test_baseline_preserved(self):
        with redirect_stdout(StringIO()):
            rebuilt = fern.prior.comparison(
                fern.BASE, fern.read('covc2_cove'), fern.read(fern.BASE + '_cove'))
        self.assertEqual(self.base, rebuilt)
        self.assertEqual(reed_motion.check(fern.BASE), fern.read(fern.BASE + '_impact'))
        self.assertEqual(reed_wrist.check(fern.BASE), fern.read(fern.BASE + '_wrist'))

    def test_unchanged_peak_and_gaps_are_insufficient(self):
        report = self.candidate(unchanged=True)
        self.assertFalse(report['passed'])
        for row in report['pairs']:
            self.assertEqual(self.failed(row), {'fourth_peak_drop', 'fourth_below_covc2',
                                                'common_gap', 'solver_gap'})

    def test_recover_prior_peak_independently_on_each_clock(self):
        report = self.candidate()
        self.assertTrue(report['passed'])
        for label in ('coarse', 'fine'):
            self.assertLess(report[label+'_peak_change_pct'], 0.)
        for old, row in zip(self.base['pairs'], report['pairs'], strict=True):
            threshold = old['before_native']['peak']
            self.assertEqual(row['hold_limits']['covc2_peak'], threshold)
            self.assertGreater(row['before_native']['peak'], threshold)
            row['after_native']['peak'] = threshold
            self.assertEqual(self.failed(row), {'fourth_below_covc2'})
            row['after_native']['peak'] = math.nextafter(threshold, 0.)
            self.assertFalse(self.failed(row))
            row['after_solver_gap_mm'] = row['before_solver_gap_mm']
            self.assertEqual(self.failed(row), {'solver_gap'})
            row['after']['gap_mm'] = row['before']['gap_mm']
            self.assertEqual(self.failed(row), {'solver_gap', 'common_gap'})

    def test_native_tension_and_rms_floors(self):
        for old, row in zip(self.base['pairs'], self.candidate()['pairs'], strict=True):
            cut = row['after_precut']
            threshold = old['before_precut']['min_N']
            self.assertEqual(row['hold_limits']['covc2_cut_N'], threshold)
            cut['min_N'] = threshold
            self.assertEqual(self.failed(row), {'cut_floor_covc2'} if row['dt_ms'] == .50 else set())
            cut['min_N'] = math.nextafter(threshold, 0.)
            self.assertEqual(self.failed(row), {'cut_floor_covc2'})
            cut['hz'] = 500
            row['after']['left_stats']['full'] = old['before']['left_stats']['full']
            self.assertTrue({'signed_cut', 'before_cut', 'full_below_covc2'} <= self.failed(row))

    def test_retain_uninterrupted_grasp_and_slip_limits(self):
        for row in self.candidate()['pairs']:
            row['after_touchdown']['recontacts'] = 1
            row['after']['path_mm'][4] = .10
            row['after']['drift_mm'] = 2.90
            row['after_middle']['path_mm'] = .0101
            row['after_release']['native'][1]['peak'] = row['release_limits']['native'][1]['peak']
            self.assertEqual(self.failed(row), {'uninterrupted_index', 'index_slip', 'axial',
                                                'middle4', 'third_native_peak'})

    def test_reject_different_references(self):
        data = deepcopy(self.base)
        data['case'] = 'example'
        data['pairs'][1]['hold_limits']['bayf4_peak'] += 1.
        with self.assertRaisesRegex(ValueError, 'different historical'):
            fern.comparison('example', self.base, data)
        for name in ('rdfl4', 'covc2'):
            with self.assertRaisesRegex(ValueError, 'new paired trial'):
                fern.previous(name, certify_raw=True)
            with self.assertRaisesRegex(ValueError, 'new paired trial'):
                fern_release.release(name)

    def test_only_candidate_writes(self):
        calls = []

        def store(name, report, write):
            calls.append((name, write))
            return report

        with patch.object(fern.cove, 'previous', return_value=('bay', 'candidate', 'cov', 'reed')) as previous, \
                patch.object(fern.cove, 'comparison', side_effect=lambda key, b, s: s), \
                patch.object(fern.prior, 'comparison', side_effect=lambda key, b, s: s), \
                patch.object(fern, 'stored', side_effect=store):
            self.assertEqual(fern.previous('example', certify_raw=True), ('reed', 'candidate'))
            previous.assert_called_once_with('example', certify_raw=True, references=('covc2', 'rdfl4'))
        self.assertEqual(calls, [('covc2_cove', False), ('rdfl4_cove', False), ('rdfl4_reed', False),
                                 ('example_cove', True), ('example_reed', True)])

    def test_fourth_histogram_and_digest(self):
        audits = cove_motion.validate_pair(fern.BASE, self.base)
        for suffix, hz, audit, row in zip(('', 'Half'), fern.HZ, audits, self.base['pairs'], strict=True):
            item = fern_motion.measure_run(fern.BASE, suffix, hz, audit, row, 'after')['fourth_native']
            self.assertEqual(item['whole']['peak'], row['after_native']['peak'])
            self.assertEqual(item['whole']['joint'], 47 if hz == 2000 else 43)
            self.assertEqual([b['samples'] for b in item['bins']],
                             [round(hz*t) for t in (.225, .062, .713)])
            other = deepcopy(row)
            other['after_replay']['sha256']['fourth'] = '0'*64
            with self.assertRaisesRegex(ValueError, 'native fourth trajectory'):
                fern_motion.measure_run(fern.BASE, suffix, hz, audit, other, 'after')

    def test_intersample_spike_outside_middle_probe(self):
        for hz in fern.HZ:
            q = np.zeros((round(1.04*hz), 22))
            q[round(.6*hz)+1, -1] = 1.e-8
            self.assertFalse(q[::hz//500].any())
            profile = fern_motion.fourth_profile(q, hz)
            self.assertEqual(profile['whole']['joint'], 57)
            self.assertEqual(profile['whole']['peak'], profile['bins'][2]['peak'])
            self.assertAlmostEqual(profile['whole']['peak'], 3.e-8 * hz**3)
            for damaged in (q[:-1], q[:,:21], q[::hz//500]):
                with self.assertRaisesRegex(ValueError, 'native fourth handoff'):
                    fern_motion.fourth_profile(damaged, hz)

    def test_wrist_stage_binding(self):
        with patch.object(fern_wrist, 'replay') as replay:
            fern_wrist.check('example')
            replay.assert_called_once_with('example', False, baseline='rdfl4', stage='fern')


if __name__ == '__main__':
    unittest.main()
