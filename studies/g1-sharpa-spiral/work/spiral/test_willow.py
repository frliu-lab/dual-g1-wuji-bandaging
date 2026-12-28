"""Acceptance boundaries and read-only replay against the cdi0 archives."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import math
import unittest
from unittest.mock import call, patch

import numpy as np

import fern_motion
import willow_evidence as ev
import willow_motion as motion
import willow_release as release
import willow_wrist as wrist


class WillowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = ev.read(ev.BASE + '_cedar')
        cls.impact = ev.read(ev.BASE + '_impact')

    @staticmethod
    def set_force(row, value):
        row['after_touchdown']['events'][0]['first_N'] = value
        row['after_index_onset']['first_N'] = value

    def rows(self):
        # Exercise only the scoring function on edited copies. No stored
        # trajectory, hash, or report is modified by these boundary tests.
        new = deepcopy(self.base)
        new['case'] = 'example'
        coarse = new['pairs'][0]
        self.set_force(coarse, coarse['after_index_onset']['first_N'] * .99)
        coarse['after_native']['peak'] *= .99
        with redirect_stdout(StringIO()):
            report = ev.comparison('example', self.base, new)
        self.assertTrue(report['passed'])
        self.assertEqual(report['baseline'], 'cdi0')
        self.assertEqual(report['cedar_limit_case'], 'mpm2')
        self.assertEqual([len(p['gates']) for p in report['pairs']], [32, 31])
        return report['pairs']

    @staticmethod
    def failed(row):
        return {name for name, ok in ev.goals(row).items() if not ok}

    def test_strict_first_force_and_peak_only_on_coarse(self):
        coarse, fine = self.rows()
        self.assertFalse(self.failed(fine))
        bound = coarse['before_index_onset']['first_N']
        self.set_force(coarse, bound)
        self.assertEqual(self.failed(coarse), {'coarse_first_drop'})
        self.set_force(coarse, math.nextafter(bound, 0.))
        peak = coarse['before_native']['peak']
        coarse['after_native']['peak'] = peak
        self.assertEqual(self.failed(coarse), {'coarse_peak_drop'})
        coarse['after_native']['peak'] = math.nextafter(peak, 0.)
        self.assertFalse(self.failed(coarse))
        for invalid in (0., -1., math.nan, math.inf):
            coarse['after_native']['peak'] = invalid
            self.assertIn('coarse_peak_drop', self.failed(coarse))

    def test_impulse_and_slip_use_original_reference(self):
        coarse, fine = self.rows()
        for item, case in ((coarse, 'mpm2'), (fine, 'lrck2')):
            for ms in (10, 20):
                row = deepcopy(item)
                field = f'impulse_{ms}ms_mNs'
                ceiling = row['hold_limits'][case + '_' + field]
                row['after_index_onset'][field] = ceiling
                grid = 'coarse' if case == 'mpm2' else 'fine'
                self.assertEqual(self.failed(row), {f'{grid}_impulse_{ms}ms_drop'})
                row['after_index_onset'][field] = math.nextafter(ceiling, 0.)
                self.assertFalse(self.failed(row))
        fine['after']['path_mm'][4] = fine['hold_limits']['mpm2_left_mm']
        self.assertEqual(self.failed(fine), {'fine_left_total_below_mpm2'})

    def test_clearance_tension_and_earlier_limits(self):
        for row in self.rows():
            limits = row['hold_limits']
            row['after_solver_gap_mm'] = limits['lrck2_solver_gap_mm']
            row['after']['gap_mm'] = limits['lrck2_gap_mm']
            row['after_precut']['min_N'] = math.nextafter(limits['covc2_cut_N'], 0.)
            row['after']['left_stats']['full'] = limits['covc2_full_rms']
            row['after_middle']['path_mm'] = .011
            row['after']['drift_mm'] = 2.90
            row['after_touchdown']['recontacts'] = 1
            row['after_native']['peak'] = limits['fnqg1_peak']
            self.assertTrue({'solver_gap', 'common_gap', 'cut_floor_covc2', 'full_below_covc2',
                             'middle4', 'axial', 'uninterrupted_index', 'fourth_below_fnqg1'}
                            <= self.failed(row))

    def test_clock_and_onset_integrity(self):
        for row in self.rows():
            for field in ('hz', 'first_N', 'start_s', 'samples_10ms', 'samples_20ms'):
                changed = deepcopy(row)
                changed['after_index_onset'][field] += .1
                with self.assertRaisesRegex(ValueError, 'contact or clock|impulse window'):
                    ev.goals(changed)

    def test_shared_ancestry(self):
        for field in ('before_unload_sha256', 'hold_limit_case', 'impact_limit_case',
                      'retained_case', 'force_limit_case', 'left_index_limit_case', 'maple_limit_case'):
            new = dict(self.base, case='example', **{field: 'wrong'})
            with self.assertRaisesRegex(ValueError, 'different historical'):
                ev.comparison('example', self.base, new)
        new = deepcopy(self.base)
        new['case'] = 'example'
        new['pairs'][0]['hold_limits']['lrck2_first_N'] += .01
        with self.assertRaisesRegex(ValueError, 'different historical'):
            ev.comparison('example', self.base, new)

    def test_historical_trials_are_read_only(self):
        for name in ev.REFERENCES:
            for fn in (ev.certify, motion.check, wrist.check, release.release, release.check_archive):
                with self.assertRaisesRegex(ValueError, 'new paired trial'):
                    fn(name)
        with patch.object(ev.prior, 'previous', return_value=('anc', 'trial', 'base')) as previous, \
                patch.object(ev.prior, 'comparison', side_effect=lambda key, a, b: b), \
                patch.object(ev, 'stored', side_effect=lambda key, result, write: result) as stored:
            self.assertEqual(ev.previous('example', certify_raw=True), ('base', 'trial'))
            previous.assert_called_once_with('example', certify_raw=True, references=('cdi0',))
            self.assertEqual(stored.call_args_list, [call('cdi0_cedar', 'base', False),
                                                    call('example_cedar', 'trial', True)])

    def test_native_force_and_full_peak_window_replay(self):
        with np.load(ev.ROOT / (ev.BASE + '_catch.npz'), allow_pickle=False) as history:
            for hz, suffix, row, impact in zip(ev.HZ, ('', 'Half'), self.base['pairs'],
                                                self.impact['pairs'], strict=True):
                onset = ev.prior.prior.native_onset(ev.BASE, hz, row['after_touchdown'])
                self.assertEqual(onset, impact['after']['index_onset'])
                profile = fern_motion.fourth_profile(history[ev.BASE + suffix], hz)
                self.assertEqual(profile, impact['after']['fourth_native'])
                self.assertEqual(profile['whole']['peak'], row['after_native']['peak'])

    def test_replay_rejects_ties_mismatched_measurements_or_missing_digit(self):
        coarse = deepcopy(self.impact['pairs'][0])
        coarse['before'] = deepcopy(coarse['after'])
        with self.assertRaisesRegex(ValueError, 'first index load'):
            motion.check_touch_and_peak(coarse)
        hand = coarse['after']
        hand['index_first_N'] *= .9
        with self.assertRaisesRegex(ValueError, 'first loaded'):
            motion.check_touch_and_peak(coarse)
        hand['index_onset']['first_N'] = hand['index_first_N']
        with self.assertRaisesRegex(ValueError, 'hand peak'):
            motion.check_touch_and_peak(coarse)
        hand['fourth_native']['whole']['peak'] *= .99
        with self.assertRaisesRegex(ValueError, 'across digits'):
            motion.check_touch_and_peak(coarse)
        hand['fourth_native']['joints'] -= 1
        with self.assertRaisesRegex(ValueError, 'interval'):
            motion.check_touch_and_peak(coarse)

    def test_replay_path_and_baseline(self):
        replay = deepcopy(self.impact)
        for pair in replay['pairs']:
            pair['before'] = deepcopy(pair['after'])
        coarse, fine = replay['pairs']
        hand = coarse['after']
        hand['index_first_N'] *= .99
        hand['index_onset']['first_N'] = hand['index_first_N']
        hand['fourth_native']['whole']['peak'] *= .99
        for digit in hand['jerk_rad_s3'].values():
            digit['peak'] *= .99
        with patch.object(motion.prior, 'check', return_value=self.impact), \
                patch.object(motion.cove_motion, 'replay', return_value=replay):
            self.assertEqual(motion.check('example'), replay)
            fine['after']['index_slip']['whole_mm'] = self.impact['pairs'][1]['before']['index_slip']['whole_mm']
            with self.assertRaisesRegex(ValueError, 'reached mpm2'):
                motion.check('example')
            fine['before']['index_slip']['whole_mm'] += .01
            with self.assertRaisesRegex(ValueError, 'different cdi0'):
                motion.check('example')

    def test_body_and_wrist_checks_mandatory(self):
        with patch.object(wrist, 'replay') as replay:
            wrist.check('example')
            replay.assert_called_once_with('example', False, baseline='cdi0', stage='willow')
        skip = {name: lambda *a, **k: None for name in
                ('validate', 'job', 'contact', 'run', 'record', 'verify_contact', 'verify_wrist')}
        with patch.multiple(release, **skip), \
                patch.object(release, 'verify_body', side_effect=ValueError('body not certified')) as body:
            with self.assertRaisesRegex(ValueError, 'body not certified'):
                release.release('example')
            body.assert_called_once_with('example', write=True)
            with self.assertRaisesRegex(ValueError, 'body not certified'):
                release.check_archive('example')
            body.assert_called_with('example')

    def test_comparison_clock_and_reference(self):
        import willow_compare as camera
        self.assertEqual((camera.TICKS[0],camera.TICKS[-1]),(6500,10990))
        self.assertTrue(((camera.TICKS[1:] - camera.TICKS[:-1]) == 10).all())
        self.assertEqual(len(camera.TICKS),18*camera.FPS)
        with patch.object(camera, 'read',return_value=dict(passed=True,case='example',baseline='other')):
            with self.assertRaisesRegex(ValueError,'posture pair'):
                camera.records('example')

    def test_render_routes(self):
        skip = {name: lambda *a, **k: None for name in
                ('contact', 'record', 'verify_contact', 'verify_wrist', 'verify_body')}
        with patch.multiple(release, **skip), patch.object(release, 'job') as job, \
                patch.object(release, 'run') as run, patch.object(release, 'check_archive') as review:
            for local in (False, True):
                job.reset_mock()
                release.release('example', render=True, local=local)
                run.assert_called_with('example', True, local, review=ev.certify, movie='willow_movie')
                review.assert_called_with('example', local)
                media = [c for c in job.call_args_list if c.args[0].startswith('willow_')]
                expected = [call('willow_tail', 'example'),call('willow_compare','example')]
                if local:
                    expected += [call('willow_' + name, 'example') for name in ('sync', 'focus', 'rates')]
                else:
                    expected += [call('willow_body_movie', 'example', '--robot-only')]
                self.assertEqual(media, expected)


if __name__ == '__main__':
    unittest.main()
