"""Read-only native replay and acceptance boundary tests for the maple release."""
import math
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from unittest.mock import patch

import numpy as np

import maple_evidence as ev
import maple_motion as motion
import maple_release as release
import maple_wrist as wrist


class Goals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = ev.read(ev.BASE+'_larch')
        cls.contact = ev.read(ev.BASE+'_impact')

    def candidate(self):
        # Private fixture for one-at-a-time boundary tests. Never stored.
        new = deepcopy(self.old)
        new['case'] = 'example'
        for row in new['pairs']:
            row['after_solver_gap_mm'] += .0001
            row['after']['gap_mm'] += .0001
        new['pairs'][1]['after']['path_mm'][1] -= .001

        def onset(case, hz, summary):
            item = self.contact['pairs'][ev.HZ.index(hz)]['after']['index_onset'].copy()
            if case == 'example' and hz == 4000:
                for ms in (10, 20):
                    item[f'impulse_{ms}ms_mNs'] -= .001
            return item

        with patch.object(ev, 'native_onset', side_effect=onset), redirect_stdout(StringIO()):
            out = ev.comparison('example', self.old, new)
        self.assertTrue(out['passed'])
        self.assertEqual([len(p['gates']) for p in out['pairs']], [28, 30])
        return out['pairs']

    @staticmethod
    def failed(row):
        return {k for k, v in ev.goals(row).items() if not v}

    def test_both_fine_impulses_and_right_slip_are_strict(self):
        _, row = self.candidate()
        for ms in (10, 20):
            changed = deepcopy(row)
            field = f'impulse_{ms}ms_mNs'
            changed['after_index_onset'][field] = row['before_index_onset'][field]
            self.assertEqual(self.failed(changed), {f'fine_impulse_{ms}ms_drop'})
        row['after']['path_mm'][1] = row['before']['path_mm'][1]
        self.assertEqual(self.failed(row), {'fine_right_index_drop'})
        row['after']['path_mm'][1] = math.nextafter(row['before']['path_mm'][1], 0.)
        self.assertFalse(self.failed(row))

    def test_native_windows_and_consistency(self):
        for row in self.candidate():
            for field in ('hz', 'first_N', 'start_s', 'samples_10ms', 'samples_20ms'):
                changed = deepcopy(row)
                changed['after_index_onset'][field] += 1
                with self.assertRaisesRegex(ValueError, 'contact or clock|impulse window'):
                    ev.goals(changed)
            for value in (0., float('nan'), math.inf):
                changed = deepcopy(row)
                changed['before_index_onset']['impulse_10ms_mNs'] = value
                with self.assertRaisesRegex(ValueError, 'invalid native impulse'):
                    ev.goals(changed)

    def test_force_and_left_slip_keep_irsf7_limits(self):
        coarse, fine = self.candidate()
        for row in (coarse, fine):
            self.assertEqual(row['before']['path_mm'][4], row['after']['path_mm'][4])
            self.assertFalse(self.failed(row))
        fine['after']['path_mm'][4] = fine['hold_limits']['irsf7_left_mm']
        self.assertEqual(self.failed(fine), {'fine_left_index_drop'})
        for row, bound, reason in ((fine, fine['hold_limits']['irsf7_first_N'], 'fine_first_drop'),
                                   (coarse, coarse['before_index_onset']['first_N']+.001, 'coarse_first_hold')):
            row['after_index_onset']['first_N'] = row['after_touchdown']['events'][0]['first_N'] = bound
            self.assertIn(reason, self.failed(row))

    def test_both_clearance_clocks_and_hand_limits(self):
        for row in self.candidate():
            row['after_solver_gap_mm'] = row['before_solver_gap_mm']
            self.assertEqual(self.failed(row), {'solver_gap'})
            row['after']['gap_mm'] = row['before']['gap_mm']
            self.assertEqual(self.failed(row), {'solver_gap', 'common_gap'})
            row['after_native']['peak'] = row['hold_limits']['fnqg1_peak']
            row['after']['left_stats']['full'] = row['hold_limits']['covc2_full_rms']
            row['after_precut']['min_N'] = math.nextafter(row['hold_limits']['covc2_cut_N'], 0.)
            row['after_middle']['path_mm'] = .011
            row['after']['drift_mm'] = 2.90
            row['after_touchdown']['recontacts'] = 1
            self.assertTrue({'fourth_below_fnqg1', 'full_below_covc2', 'cut_floor_covc2', 'middle4',
                             'axial', 'uninterrupted_index'} <= self.failed(row))

    def test_mismatched_ancestry_or_clocks(self):
        for field in ('before_unload_sha256', 'retained_case', 'force_limit_case',
                      'hold_limit_case', 'impact_limit_case'):
            new = dict(self.old, case='example', **{field: 'wrong'})
            with self.assertRaisesRegex(ValueError, 'different historical'):
                ev.comparison('example', self.old, new)
        new = deepcopy(self.old)
        new['case'] = 'example'
        new['pairs'][0]['dt_ms'] = .25
        with self.assertRaisesRegex(ValueError, 'previous gates or clock'):
            ev.comparison('example', self.old, new)

    def test_protect_references(self):
        for name in ev.REFERENCES:
            for call in (ev.certify, release.release, release.check_archive, motion.check, wrist.check):
                with self.assertRaisesRegex(ValueError, 'new paired trial'):
                    call(name)

    def test_only_candidate_writes(self):
        with patch.object(ev.prior, 'previous', return_value=('anc', 'new', 'base')) as previous, \
                patch.object(ev.prior, 'comparison', side_effect=lambda k,a,s: s), \
                patch.object(ev, 'stored', side_effect=lambda k,s,w: s) as stored:
            self.assertEqual(ev.previous('example', certify_raw=True), ('base', 'new'))
            previous.assert_called_once_with('example', certify_raw=True, references=('lrck2',))
            self.assertEqual([c.args for c in stored.call_args_list],
                             [('lrck2_larch', 'base', False), ('example_larch', 'new', True)])

    def test_wrist_stage_binding(self):
        with patch.object(wrist, 'replay') as replay:
            wrist.check('example')
            replay.assert_called_once_with('example', False, baseline='lrck2', stage='maple')

    def test_body_required_on_release_and_archive(self):
        with patch.multiple(release, **{name:lambda *a, **k: None for name in
                             ('validate','job','contact','run','record','verify_contact','verify_wrist')}), \
                patch.object(release,'verify_body',side_effect=ValueError('body not certified')) as body:
            with self.assertRaisesRegex(ValueError, 'body not certified'):
                release.release('example')
            body.assert_called_once_with('example',write=True)
            with self.assertRaisesRegex(ValueError, 'body not certified'):
                release.check_archive('example')
            body.assert_called_with('example')

    def test_native_onset_matches_history(self):
        for hz, row, stored in zip(ev.HZ, self.old['pairs'], self.contact['pairs'], strict=True):
            raw = ev.native_onset(ev.BASE, hz, row['after_touchdown'])
            self.assertEqual(raw, stored['after']['index_onset'])
            self.assertEqual(raw['samples_10ms'], hz//100)
            self.assertEqual(raw['samples_20ms'], hz//50)


class Slip(unittest.TestCase):
    def test_full_span_and_half_open_fourth(self):
        for hz in ev.HZ:
            path = np.zeros((round(hz*7.96),6))
            i, j = (round((t-5.60)*hz) for t in ev.WINDOW)
            path[:,4] = 1.
            path[[0,i-1,i,j-1,j,-1],1] = [1.,2.,3.,4.,5.,6.]
            out = motion.right_index_slip(path,hz,21.)
            self.assertEqual(out['before_fourth_mm'],3.)
            self.assertEqual(out['fourth_mm'],7.)
            self.assertEqual(out['after_fourth_mm'],11.)
            self.assertEqual(out['whole_mm'],21.)
            self.assertEqual(sum(r['samples'] for r in out['intervals']), len(path))
            with self.assertRaisesRegex(ValueError, 'invalid right index'):
                motion.right_index_slip(path[::2],hz,21.)
            with self.assertRaisesRegex(ValueError, 'cumulative'):
                motion.right_index_slip(path,hz,20.)

    def test_recompute_right_index_from_archive(self):
        archived = ev.read(ev.BASE+'_larch')
        with np.load(ev.ROOT/(ev.BASE+'_glide.npz'),allow_pickle=False) as data:
            for hz, suffix, row in zip(ev.HZ, ('','Half'), archived['pairs'], strict=True):
                path = data[ev.BASE+suffix+'_path']
                total = row['after']['path_mm'][1]
                out = motion.right_index_slip(path,hz,total)
                self.assertAlmostEqual(out['whole_mm'],total)
                self.assertGreater(out['before_fourth_mm'],out['fourth_mm'])
                path[:,1] = np.roll(path[:,1],1)
                self.assertNotEqual(out['trace_sha256'],motion.right_index_slip(path,hz,total)['trace_sha256'])


if __name__ == '__main__':
    unittest.main()
