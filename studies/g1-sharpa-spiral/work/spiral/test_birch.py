"""Boundary checks and independent replay of both wlc3 left-hand records."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import math
import unittest
from unittest.mock import call, patch

import numpy as np

import birch_evidence as ev
import birch_motion as motion
import birch_wrist as wrist
import fern_motion


class BirchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = ev.read(ev.BASE + '_willow')
        cls.impact = ev.read(ev.BASE + '_impact')
        cls.q = []
        for suffix in ('', 'Half'):
            with np.load(ev.ROOT / (ev.BASE + '_left' + suffix + '.npz'), allow_pickle=False) as z:
                cls.q.append(z[ev.BASE + suffix])

    def rows(self):
        # Only the score boundary tests use these edited copies.
        new = deepcopy(self.base)
        new['case'] = 'example'
        coarse = new['pairs'][0]
        coarse['after']['left_stats']['full'] *= .99
        coarse['after_native']['peak'] *= .99
        with redirect_stdout(StringIO()):
            report = ev.comparison('example', self.base, new)
        self.assertTrue(report['passed'])
        self.assertEqual(report['baseline'], 'wlc3')
        self.assertEqual(report['willow_limit_case'], 'cdi0')
        self.assertAlmostEqual(report['coarse_full_rms_change_pct'], -1.)
        self.assertAlmostEqual(report['coarse_peak_change_pct'], -1.)
        self.assertEqual([len(p['gates']) for p in report['pairs']], [34, 31])
        return report['pairs']

    @staticmethod
    def failed(row):
        return {name for name, ok in ev.goals(row).items() if not ok}

    def test_strict_coarse_only(self):
        coarse, fine = self.rows()
        self.assertFalse(self.failed(fine))
        flat = coarse['before']['left_stats']['full']
        coarse['after']['left_stats']['full'] = flat
        self.assertEqual(self.failed(coarse), {'coarse_full_rms_drop'})
        coarse['after']['left_stats']['full'] = math.nextafter(flat, 0.)
        peak = coarse['before_native']['peak']
        coarse['after_native']['peak'] = peak
        self.assertEqual(self.failed(coarse), {'coarse_peak_drop'})
        coarse['after_native']['peak'] = math.nextafter(peak, 0.)
        self.assertFalse(self.failed(coarse))
        for invalid in (0., -1., math.nan, math.inf):
            coarse['after']['left_stats']['full'] = invalid
            coarse['after_native']['peak'] = invalid
            self.assertTrue({'coarse_full_rms_drop', 'coarse_peak_drop'} <= self.failed(coarse))

    def test_historical_touchdown_ceiling(self):
        coarse, fine = self.rows()
        limits = coarse['hold_limits']
        ceiling = limits['cdi0_first_N']
        self.assertEqual(ceiling, self.base['pairs'][0]['before_index_onset']['first_N'])
        self.assertLess(coarse['before_index_onset']['first_N'], ceiling)
        for x in (ceiling, math.nextafter(ceiling, 0.)):
            coarse['after_touchdown']['events'][0]['first_N'] = x
            coarse['after_index_onset']['first_N'] = x
            self.assertEqual(self.failed(coarse), {'coarse_first_drop'} if x == ceiling else set())
        coarse['after_native']['peak'] = limits['cdi0_peak']
        self.assertTrue({'coarse_peak_drop', 'coarse_peak_below_cdi0'} <= self.failed(coarse))
        fine['after']['path_mm'][4] = fine['hold_limits']['mpm2_left_mm']
        self.assertEqual(self.failed(fine), {'fine_left_total_below_mpm2'})

    def test_retained_impulse_slip_and_safety_limits(self):
        for row, label, reference in zip(self.rows(), ('coarse', 'fine'), ('mpm2', 'lrck2'), strict=True):
            limits = row['hold_limits']
            for ms in (10, 20):
                key = f'impulse_{ms}ms_mNs'
                row['after_index_onset'][key] = limits[reference + '_' + key]
                self.assertEqual(self.failed(row), {f'{label}_impulse_{ms}ms_drop'})
                row['after_index_onset'][key] = math.nextafter(limits[reference + '_' + key], 0.)
            row['after_precut']['min_N'] = math.nextafter(limits['covc2_cut_N'], 0.)
            row['after']['min_N'] = .11
            row['after']['gap_mm'] = limits['lrck2_gap_mm']
            row['after_solver_gap_mm'] = limits['lrck2_solver_gap_mm']
            row['after_middle']['path_mm'] = .011
            row['after']['drift_mm'] = 2.90
            row['after']['path_mm'][1] = 4.10
            row['after_touchdown']['recontacts'] = 1
            self.assertTrue({'cut_floor_covc2', 'winding', 'common_gap', 'solver_gap', 'middle4',
                             'axial', 'index_slip', 'uninterrupted_index'} <= self.failed(row))

    def test_only_candidate_can_write(self):
        for key in ev.REFERENCES:
            for check in (ev.certify, motion.check, wrist.check):
                with self.assertRaisesRegex(ValueError, 'new paired trial'):
                    check(key)
        with patch.object(ev.prior, 'previous', return_value=('anc', 'trial', 'base')) as previous, \
                patch.object(ev.prior, 'comparison', side_effect=lambda k, a, b: b), \
                patch.object(ev, 'stored', side_effect=lambda k, row, write: row) as stored:
            self.assertEqual(ev.previous('example', certify_raw=True), ('base', 'trial'))
            previous.assert_called_once_with('example', certify_raw=True, references=('wlc3',))
            self.assertEqual(stored.call_args_list, [call('wlc3_willow', 'base', False),
                                                    call('example_willow', 'trial', True)])
        with patch.object(wrist, 'replay') as replay:
            wrist.check('example')
            replay.assert_called_once_with('example', False, baseline='wlc3', stage='birch')

    def test_same_ancestry_and_clocks(self):
        for field in ('before_unload_sha256', 'hold_limit_case', 'impact_limit_case', 'retained_case',
                      'force_limit_case', 'left_index_limit_case', 'maple_limit_case', 'cedar_limit_case'):
            new = dict(self.base, case='example', **{field: 'wrong'})
            with self.assertRaisesRegex(ValueError, 'different historical'):
                ev.comparison('example', self.base, new)
        new = deepcopy(self.base)
        new['case'] = 'example'
        new['pairs'][0]['hold_limits']['mpm2_left_mm'] += .001
        with self.assertRaisesRegex(ValueError, 'different historical'):
            ev.comparison('example', self.base, new)
        for field in ('full_rms_hz', 'window_s'):
            new = dict(self.base, case='example', **{field: [1, 2]})
            with self.assertRaisesRegex(ValueError, 'clocks'):
                ev.comparison('example', self.base, new)

    def test_recompute_wlc3_full_rate_and_native_windows(self):
        with np.load(ev.ROOT / (ev.BASE + '_catch.npz'), allow_pickle=False) as z:
            for hz, suffix, q, row, hit in zip(ev.HZ, ('', 'Half'), self.q, self.base['pairs'],
                                                self.impact['pairs'], strict=True):
                audit = motion.audit_left(q, row, 'after')
                self.assertEqual((audit['hz'], audit['samples'], audit['joints']), (500, 15998, 22))
                phases = audit['phases']
                self.assertEqual(sum(p['samples'] for p in phases), 15998)
                self.assertAlmostEqual(sum(p['fraction'] for p in phases), 1.)
                expected = sum(p['rms_rad_s3']**2 * p['samples'] for p in phases) / 15998
                self.assertAlmostEqual(math.sqrt(expected), audit['rms_rad_s3'])
                self.assertEqual([phases[i]['samples'] for i in (2, 4, 6)], [100, 100, 500])
                self.assertAlmostEqual(sum(phases[i]['fraction'] for i in (2, 4)),
                                       row['after_profile']['release_energy_share'])
                self.assertEqual(fern_motion.fourth_profile(z[ev.BASE + suffix], hz),
                                 hit['after']['fourth_native'])

    def test_unmodified_samples_required(self):
        q = self.q[0].copy()
        for bad in (q[1:], q[:, :-1], np.zeros_like(q), np.full_like(q, np.nan)):
            with self.assertRaises(ValueError):
                motion.full_left(bad)
        row = self.base['pairs'][0]
        # A one-ULP change far from the handoff must not escape the trace hash.
        q[-1, -1] = math.nextafter(q[-1, -1], math.inf)
        with self.assertRaisesRegex(ValueError, 'RMS or trace'):
            motion.audit_left(q, row, 'after')
        for field, metric in (('after_replay', 'full_rms_rad_s3'), ('after_profile', 'full')):
            changed = deepcopy(row)
            changed[field][metric] += .01
            with self.assertRaisesRegex(ValueError, 'RMS or trace'):
                motion.audit_left(self.q[0], changed, 'after')

    def paired_motion(self):
        replay = deepcopy(self.impact)
        for q, pair in zip(self.q, replay['pairs'], strict=True):
            pair['after']['full_left'] = motion.full_left(q)
            pair['before'] = deepcopy(pair['after'])
        return replay

    @staticmethod
    def reduce_peak(hand):
        hand['fourth_native']['whole']['peak'] *= .99
        for digit in hand['jerk_rad_s3'].values():
            digit['peak'] *= .99

    def test_no_substitution_of_window_or_rate(self):
        coarse = self.paired_motion()['pairs'][0]
        with self.assertRaisesRegex(ValueError, 'full RMS'):
            motion.check_improvements(coarse)
        hand = coarse['after']
        hand['full_left']['rms_rad_s3'] *= .99
        with self.assertRaisesRegex(ValueError, 'fourth peak did not'):
            motion.check_improvements(coarse)
        self.reduce_peak(hand)
        motion.check_improvements(coarse)
        hand['fourth_native']['whole']['samples'] = 500
        with self.assertRaisesRegex(ValueError, 'native fourth'):
            motion.check_improvements(coarse)
        hand['full_left']['samples'] -= 1
        with self.assertRaisesRegex(ValueError, 'full 500'):
            motion.check_improvements(coarse)

    def test_replay_reference_integrity(self):
        replay = self.paired_motion()
        coarse, fine = replay['pairs']
        coarse['after']['full_left']['rms_rad_s3'] *= .99
        self.reduce_peak(coarse['after'])
        with patch.object(motion.prior, 'check', return_value=self.impact), \
                patch.object(motion.cove_motion, 'replay', return_value=replay):
            self.assertEqual(motion.check('example'), replay)
            fine['after']['index_slip']['whole_mm'] = ev.read('cdi0_impact')['pairs'][1]['before']['index_slip']['whole_mm']
            with self.assertRaisesRegex(ValueError, 'reached mpm2'):
                motion.check('example')
            fine['before']['index_slip']['whole_mm'] += .01
            with self.assertRaisesRegex(ValueError, 'different wlc3'):
                motion.check('example')


if __name__ == '__main__':
    unittest.main()
