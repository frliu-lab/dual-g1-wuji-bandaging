import math
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from unittest.mock import patch

import numpy as np

import hemlock_evidence
import iris_evidence as iris
import iris_motion
import iris_release
import iris_wrist


class IrisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = iris.read(iris.BASE + '_fern')

    def candidate(self):
        # A boundary fixture only. Never write synthetic data to trial files.
        trial = deepcopy(self.base)
        trial['case'] = 'example'
        for row in trial['pairs']:
            row['after_solver_gap_mm'] += .0001
            row['after']['gap_mm'] += .0001
            row['after_native']['peak'] = math.nextafter(row['after_native']['peak'], 0.)
        trial['pairs'][0]['after_touchdown']['events'][0]['first_N'] = .1
        with redirect_stdout(StringIO()):
            return iris.comparison('example', self.base, trial)

    def failed(self, row):
        return {key for key, passed in iris.goals(row).items() if not passed}

    def test_coarse_first_force_must_beat_both(self):
        report = self.candidate()
        self.assertTrue(report['passed'])
        coarse, fine = report['pairs']
        self.assertEqual((len(coarse['gates']), len(fine['gates'])), (27, 25))
        old = self.base['pairs'][0]
        force, = coarse['after_touchdown']['events']
        force['first_N'] = old['before_touchdown']['events'][0]['first_N']
        self.assertEqual(self.failed(coarse), {'coarse_first_below_rdfl4'})
        force['first_N'] = math.nextafter(force['first_N'], 0.)
        self.assertFalse(self.failed(coarse))
        coarse['before_touchdown']['events'][0]['first_N'] = force['first_N']
        self.assertEqual(self.failed(coarse), {'coarse_first_drop'})
        force['first_N'] = 0.
        self.assertEqual(self.failed(coarse), {'coarse_first_drop', 'coarse_first_below_rdfl4'})
        self.assertEqual(fine['after_touchdown'], fine['before_touchdown'])
        self.assertFalse(self.failed(fine))

    def test_whole_run_clearances_and_prior_limits(self):
        for row in self.candidate()['pairs']:
            self.assertFalse(self.failed(row))
            same = deepcopy(row)
            same['after_native']['peak'] = row['before_native']['peak']
            self.assertEqual(self.failed(same), {'fourth_peak_drop'})
            row['after_solver_gap_mm'] = row['before_solver_gap_mm']
            self.assertEqual(self.failed(row), {'solver_gap'})
            row['after']['gap_mm'] = row['before']['gap_mm']
            self.assertEqual(self.failed(row), {'solver_gap', 'common_gap'})
            row['after_native']['peak'] = row['hold_limits']['rdfl4_peak']
            row['after']['left_stats']['full'] = row['hold_limits']['covc2_full_rms']
            row['after_precut']['min_N'] = math.nextafter(row['hold_limits']['covc2_cut_N'], 0.)
            row['after']['path_mm'][1] = 4.10
            row['after_middle']['path_mm'] = .0101
            row['after']['drift_mm'] = 2.90
            row['after_touchdown']['recontacts'] = 1
            self.assertTrue({'fourth_below_rdfl4', 'fourth_below_covc2', 'full_below_covc2',
                             'cut_floor_covc2', 'index_slip', 'middle4', 'axial',
                             'uninterrupted_index'} <= self.failed(row))

    def test_clock_and_reference_mismatch(self):
        for field in ('before_unload_sha256', 'retained_case', 'hold_limit_case'):
            data = dict(self.base, case='example', **{field: 'wrong'})
            with self.assertRaisesRegex(ValueError, 'different historical'):
                iris.comparison('example', self.base, data)
        data = deepcopy(self.base)
        data['case'] = 'example'
        data['pairs'][0]['dt_ms'] = .25
        with self.assertRaisesRegex(ValueError, 'previous gates or clock'):
            iris.comparison('example', self.base, data)
        for name in ('fnqg1', 'rdfl4', 'covc2'):
            with self.assertRaisesRegex(ValueError, 'new paired trial'):
                iris.previous(name, certify_raw=True)
            with self.assertRaisesRegex(ValueError, 'new paired trial'):
                iris_release.release(name)

    def test_only_candidate_writes(self):
        calls = []

        def store(name, report, write):
            calls.append((name, write))
            return report

        with patch.object(iris.prior.cove, 'previous',
                          return_value=('bay', 'candidate', 'cov', 'reed', 'fern')) as previous, \
                patch.object(iris.prior.cove, 'comparison', side_effect=lambda key, b, s: s), \
                patch.object(iris.prior.prior, 'comparison', side_effect=lambda key, b, s: s), \
                patch.object(iris.prior, 'comparison', side_effect=lambda key, b, s: s), \
                patch.object(iris.prior, 'stored', side_effect=store), \
                patch.object(iris, 'stored', side_effect=store):
            self.assertEqual(iris.previous('example', certify_raw=True), ('fern', 'candidate'))
            previous.assert_called_once_with('example', certify_raw=True,
                                             references=('covc2', 'rdfl4', 'fnqg1'))
        self.assertEqual([k for k, write in calls if write],
                         ['example_cove', 'example_reed', 'example_fern'])
        self.assertEqual([k for k, write in calls if not write],
                         ['covc2_cove', 'rdfl4_cove', 'rdfl4_reed',
                          'fnqg1_cove', 'fnqg1_reed', 'fnqg1_fern'])

    def test_baseline_native_onsets(self):
        with np.load(iris.ROOT/(iris.BASE + '_glide.npz'), allow_pickle=False) as src:
            for suffix, hz, row in zip(('', 'Half'), iris.HZ, self.base['pairs'], strict=True):
                trace = src[iris.BASE + suffix + '_release']
                summary = row['after_touchdown']
                i = iris_motion.onset(trace, hz, summary)
                self.assertEqual(i['first_N'], summary['events'][0]['first_N'])
                self.assertLess(i['gap_at_mm'], 0.)
                self.assertGreater(i['gap_before_mm'], 0.)
                self.assertNotEqual(i['first_index'] % (hz//500), 0)
                wrong = deepcopy(summary)
                wrong['events'][0]['first_N'] = trace[::hz//500, 1].max()
                with self.assertRaisesRegex(ValueError, 'native index touchdown mismatch'):
                    iris_motion.onset(trace, hz, wrong)

    def test_native_impulse_half_open_windows(self):
        for hz in iris.HZ:
            trace = np.zeros((round(7.96*hz), 6))
            i = round(6.3*hz) + 1
            n = hz//100
            trace[i:, 3] = -.002
            trace[i:, 1] = 1.
            trace[i+n, 1] = 2.
            trace[i+2*n, 1] = 8.
            summary = hemlock_evidence.contact_events(trace, hz)
            s = iris_motion.onset(trace, hz, summary)
            self.assertEqual(s['first_index'], i)
            self.assertEqual(s['approach_mm_s'], .002*hz)
            self.assertEqual(s['peak_10ms_N'], 1.)
            self.assertEqual(s['peak_20ms_N'], 2.)
            self.assertEqual(s['impulse_10ms_mNs'], 10.)
            self.assertEqual(s['impulse_20ms_mNs'], 20. + 1000./hz)
            for index, column, value in ((i+1, 1, 0.), (i, 1, -1.), (i, 2, -59.),
                                         (i, 3, 0.), (i, 4, np.nan)):
                damaged = trace.copy()
                damaged[index, column] = value
                with self.assertRaises(ValueError):
                    iris_motion.onset(damaged, hz, summary)
            with self.assertRaisesRegex(ValueError, 'native index contact trace'):
                iris_motion.onset(trace[::hz//500], hz, summary)

    def test_onset_reduction_requires_both_impulse_windows(self):
        old = dict(hz=2000, first_N=.15, impulse_10ms_mNs=1., impulse_20ms_mNs=2.)
        new = dict(old, first_N=.1, impulse_10ms_mNs=.7, impulse_20ms_mNs=1.6)
        coarse = dict(dt_ms=.5, before=dict(index_onset=old), after=dict(index_onset=new))
        iris_motion.check_impulse(coarse)
        for field in ('impulse_10ms_mNs', 'impulse_20ms_mNs'):
            with self.assertRaisesRegex(ValueError, 'impulse did not drop'):
                iris_motion.check_impulse(dict(coarse, after=dict(index_onset=dict(new, **{field:old[field]}))))
        with self.assertRaisesRegex(ValueError, 'impulse clock'):
            iris_motion.check_impulse(dict(coarse, dt_ms=.25))

    def test_wrist_stage_binding(self):
        with patch.object(iris_wrist, 'replay') as replay:
            iris_wrist.check('example')
            replay.assert_called_once_with('example', False, baseline='fnqg1', stage='iris')


if __name__ == '__main__':
    unittest.main()
