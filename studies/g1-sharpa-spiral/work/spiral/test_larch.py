"""Read-only reference checks and boundary tests for the larch comparison."""
import math
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from unittest.mock import patch

import numpy as np

import larch_evidence as ev
import larch_motion as motion
import larch_release as release
import larch_wrist as wrist


class Goals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = ev.read(ev.BASE+'_iris')

    def candidate(self):
        # Keep non-target quantities equal in a private in-memory fixture.
        new = deepcopy(self.old)
        new['case'] = 'example'
        for row in new['pairs']:
            row['after_solver_gap_mm'] += .0001
            row['after']['gap_mm'] += .0001
        fine = new['pairs'][1]
        fine['after']['path_mm'][4] -= .001
        fine['after_touchdown']['events'][0]['first_N'] -= .001
        with redirect_stdout(StringIO()):
            out = ev.comparison('example', self.old, new)
        self.assertTrue(out['passed'])
        self.assertEqual([len(p['gates']) for p in out['pairs']], [28, 27])
        return out['pairs']

    def failed(self, row):
        return {field for field, passed in ev.goals(row).items() if not passed}

    def test_fine_force_and_whole_slip_are_independent(self):
        _, row = self.candidate()
        old, = row['before_touchdown']['events']
        new, = row['after_touchdown']['events']
        new['first_N'] = old['first_N']
        self.assertEqual(self.failed(row), {'fine_first_drop'})
        new['first_N'] = math.nextafter(old['first_N'], 0.)
        self.assertFalse(self.failed(row))
        row['after']['path_mm'][4] = row['before']['path_mm'][4]
        self.assertEqual(self.failed(row), {'fine_left_index_drop'})
        new['first_N'] = 0.
        self.assertEqual(self.failed(row), {'fine_left_index_drop', 'fine_first_drop'})

    def test_coarse_force_may_remain_equal(self):
        row, _ = self.candidate()
        old, = row['before_touchdown']['events']
        new, = row['after_touchdown']['events']
        self.assertEqual(new['first_N'], old['first_N'])
        self.assertFalse(self.failed(row))
        new['first_N'] = math.nextafter(old['first_N'], math.inf)
        self.assertEqual(self.failed(row), {'coarse_first_hold'})
        new['first_N'] = row['hold_limits']['fnqg1_first_N']
        self.assertEqual(self.failed(row), {'coarse_first_hold', 'coarse_first_below_rdfl4',
                                            'coarse_first_below_fnqg1'})

    def test_both_clearance_clocks_and_prior_limits(self):
        for row in self.candidate():
            self.assertEqual(row['after_native']['peak'], row['before_native']['peak'])
            row['after_solver_gap_mm'] = row['before_solver_gap_mm']
            self.assertEqual(self.failed(row), {'solver_gap'})
            row['after']['gap_mm'] = row['before']['gap_mm']
            self.assertEqual(self.failed(row), {'solver_gap', 'common_gap'})
            row['after_native']['peak'] = row['hold_limits']['fnqg1_peak']
            self.assertEqual(self.failed(row), {'solver_gap', 'common_gap', 'fourth_below_fnqg1'})
            row['after']['left_stats']['full'] = row['hold_limits']['covc2_full_rms']
            row['after_precut']['min_N'] = math.nextafter(row['hold_limits']['covc2_cut_N'], 0.)
            row['after_middle']['path_mm'] = .011
            row['after']['path_mm'][1] = 4.10
            row['after']['drift_mm'] = 2.90
            row['after_touchdown']['recontacts'] = 1
            self.assertTrue({'full_below_covc2', 'cut_floor_covc2', 'middle4', 'index_slip',
                             'axial', 'uninterrupted_index'} <= self.failed(row))

    def test_mismatched_ancestry_or_clocks(self):
        for field in ('before_unload_sha256', 'retained_case', 'force_limit_case', 'hold_limit_case'):
            new = dict(self.old, case='example', **{field: 'wrong'})
            with self.assertRaisesRegex(ValueError, 'different historical'):
                ev.comparison('example', self.old, new)
        new = deepcopy(self.old)
        new['case'] = 'example'
        new['pairs'][0]['dt_ms'] = .25
        with self.assertRaisesRegex(ValueError, 'previous gates or clock'):
            ev.comparison('example', self.old, new)

    def test_protect_references(self):
        for name in ('irsf7', 'fnqg1', 'rdfl4', 'covc2', 'bayf4', 'ashu2', 'elmd0'):
            with self.assertRaisesRegex(ValueError, 'new paired trial'):
                ev.previous(name, certify_raw=True)
            with self.assertRaisesRegex(ValueError, 'new paired trial'):
                release.release(name)
            with self.assertRaisesRegex(ValueError, 'new paired trial'):
                motion.check(name, write=True)

    def test_only_candidate_writes(self):
        with patch.object(ev.prior, 'previous', return_value=('anc', 'new', 'base')) as previous, \
                patch.object(ev.prior, 'comparison', side_effect=lambda k,a,s: s), \
                patch.object(ev, 'stored', side_effect=lambda k,s,w: s) as stored:
            self.assertEqual(ev.previous('example', certify_raw=True), ('base', 'new'))
            previous.assert_called_once_with('example', certify_raw=True, references=('irsf7',))
            self.assertEqual([c.args for c in stored.call_args_list],
                             [('irsf7_iris', 'base', False), ('example_iris', 'new', True)])

    def test_wrist_stage_binding(self):
        with patch.object(wrist, 'replay') as replay:
            wrist.check('example')
            replay.assert_called_once_with('example', False, baseline='irsf7', stage='larch')


class Slip(unittest.TestCase):
    def test_exclude_boundary_samples_and_keep_ungated_speed(self):
        for hz in ev.HZ:
            trace = np.zeros((round(7.96*hz), 6))
            path = np.zeros_like(trace)
            a, b, c, d, e, f = (round(t*hz) for t in (6.10, 6.32, 6.34, 6.342, 6.37, 7.10))
            # A step before, one inside and one after the fourth transfer.
            for i, speed in ((a-1, 2.), (a, -1.), (f, 3.)):
                trace[i, [1,4,5]] = [1., speed, .998]
                path[i,4] = abs(speed)/hz
            # Exactly 0.5 N and exactly 0.999 are outside the slip gate.
            trace[b:e,1] = .5
            trace[b:e,4] = -2.
            trace[c:d,1] = 1.
            trace[c:d,4] = 5.
            trace[c:d,5] = .999
            trace[b-1,4] = trace[e,4] = 10.
            out = motion.index_slip(trace, path, hz, 6./hz)
            self.assertEqual(out['before_fourth_mm'], 2./hz)
            self.assertEqual(out['fourth_mm'], 1./hz)
            self.assertEqual(out['after_fourth_mm'], 3./hz)
            self.assertEqual(out['saturated_ms'], 3000./hz)
            self.assertEqual(out['fourth_saturated_ms'], 1000./hz)
            self.assertAlmostEqual(out['ungated_path_mm'], .106)
            self.assertEqual(out['mean_normal_N'], 1.)
            self.assertEqual(out['mean_abs_axial_mm_s'], 5.)

    def test_replay_archived_increment_and_detect_shift(self):
        report = ev.read(ev.BASE+'_iris')
        with np.load(ev.ROOT/(ev.BASE+'_glide.npz'), allow_pickle=False) as z:
            for suffix, hz, row in zip(('', 'Half'), ev.HZ, report['pairs'], strict=True):
                name = ev.BASE + suffix
                trace, path = z[name+'_release'], z[name+'_path']
                total = row['after']['path_mm'][4]
                data = motion.index_slip(trace, path, hz, total)
                self.assertAlmostEqual(data['whole_mm'], total)
                self.assertEqual(data['fourth_saturated_ms'], 1.5 if suffix else 0.)
                with self.assertRaisesRegex(ValueError, 'cumulative'):
                    motion.index_slip(trace, path, hz, total + .001)
                with self.assertRaisesRegex(ValueError, 'invalid native'):
                    motion.index_slip(trace[::2], path[::2], hz, total)
                path[:,4] = np.roll(path[:,4], 1)
                with self.assertRaises(AssertionError):
                    motion.index_slip(trace, path, hz, total)

    def test_lightening_contact_does_not_qualify_as_less_motion(self):
        old = dict(hz=4000,fourth_mm=.011,ungated_path_mm=.45,mean_abs_axial_mm_s=7.)
        new = dict(hz=4000,fourth_mm=.005,ungated_path_mm=.39,mean_abs_axial_mm_s=5.)
        row = dict(dt_ms=.25,before=dict(index_slip=old),after=dict(index_slip=new))
        motion.check_travel(row)
        for k in ('fourth_mm','ungated_path_mm','mean_abs_axial_mm_s'):
            bad = deepcopy(row)
            bad['after']['index_slip'][k] = old[k]
            with self.assertRaisesRegex(ValueError, k):
                motion.check_travel(bad)
        with self.assertRaisesRegex(ValueError, 'fine travel clock'):
            motion.check_travel(dict(row, dt_ms=.50))

    def test_historical_coarse_impulse_limit(self):
        old = ev.read('irsf7_impact')
        new = deepcopy(old)
        for before, after in zip(old['pairs'], new['pairs'], strict=True):
            after['before'] = deepcopy(before['after'])
        new['pairs'][1]['before']['index_slip'] = dict(
            hz=4000,fourth_mm=.011,ungated_path_mm=.45,mean_abs_axial_mm_s=7.)
        new['pairs'][1]['after']['index_slip'] = dict(
            hz=4000,fourth_mm=.005,ungated_path_mm=.39,mean_abs_axial_mm_s=5.)
        with patch.object(motion.prior, 'check', return_value=old), \
                patch.object(motion.cove_motion, 'replay', return_value=new):
            self.assertEqual(motion.check('example'), new)
            new['pairs'][0]['after'] = old['pairs'][0]['before']
            with self.assertRaisesRegex(ValueError, 'impulse did not drop'):
                motion.check('example')
            new['pairs'][1]['before']['index_onset']['first_N'] = 1.
            with self.assertRaisesRegex(ValueError, 'different irsf7'):
                motion.check('example')


if __name__ == '__main__':
    unittest.main()
