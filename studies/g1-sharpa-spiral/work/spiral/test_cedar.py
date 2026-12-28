"""Read-only native replay and acceptance boundary tests for the cedar release."""
import math
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from unittest.mock import call, patch

import numpy as np

import cedar_evidence as ev
import cedar_motion as motion
import cedar_release as release
import cedar_wrist as wrist


class Goals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = ev.read(ev.BASE+'_maple')
        cls.contact = ev.read(ev.BASE+'_impact')

    def candidate(self):
        # Private fixture for one-at-a-time boundary tests. Never stored.
        new = deepcopy(self.old)
        new['case'] = 'example'
        # Hold unrequested quantities fixed at mpm2, including both clearances.
        for ms in (10, 20):
            new['pairs'][0]['after_index_onset'][f'impulse_{ms}ms_mNs'] -= .001
        new['pairs'][1]['after']['path_mm'][4] -= .001
        with redirect_stdout(StringIO()):
            out = ev.comparison('example', self.old, new)
        self.assertTrue(out['passed'])
        self.assertEqual([len(p['gates']) for p in out['pairs']], [30, 31])
        self.assertEqual(out['maple_limit_case'], 'lrck2')
        return out['pairs']

    @staticmethod
    def failed(row):
        return {k for k, v in ev.goals(row).items() if not v}

    def test_coarse_impulse_windows_and_fine_full_path_are_strict(self):
        coarse, fine = self.candidate()
        for ms in (10, 20):
            row = deepcopy(coarse)
            field = f'impulse_{ms}ms_mNs'
            bound = row['before_index_onset'][field]
            row['after_index_onset'][field] = bound
            self.assertEqual(self.failed(row), {f'coarse_impulse_{ms}ms_drop'})
            row['after_index_onset'][field] = math.nextafter(bound, 0.)
            self.assertFalse(self.failed(row))
        bound = fine['before']['path_mm'][4]
        fine['after']['path_mm'][4] = bound
        self.assertEqual(self.failed(fine), {'fine_left_total_below_mpm2'})
        fine['after']['path_mm'][4] = math.nextafter(bound, 0.)
        self.assertFalse(self.failed(fine))

    def test_keep_earlier_impulses_and_slip(self):
        coarse, fine = self.candidate()
        for ms in (10, 20):
            row = deepcopy(fine)
            field = f'impulse_{ms}ms_mNs'
            row['after_index_onset'][field] = row['hold_limits']['lrck2_'+field]
            self.assertEqual(self.failed(row), {f'fine_impulse_{ms}ms_drop'})
        fine['after']['path_mm'][1] = fine['hold_limits']['lrck2_right_mm']
        self.assertEqual(self.failed(fine), {'fine_right_index_drop'})
        above = math.nextafter(coarse['hold_limits']['lrck2_first_N'], math.inf)
        for row, bound, reason in ((fine, fine['hold_limits']['irsf7_first_N'], 'fine_first_drop'),
                                   (coarse, above, 'coarse_first_hold')):
            row['after_index_onset']['first_N'] = row['after_touchdown']['events'][0]['first_N'] = bound
            self.assertIn(reason, self.failed(row))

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

    def test_both_clearance_clocks_and_hand_limits(self):
        for row in self.candidate():
            row['after_solver_gap_mm'] = row['hold_limits']['lrck2_solver_gap_mm']
            self.assertEqual(self.failed(row), {'solver_gap'})
            row['after']['gap_mm'] = row['hold_limits']['lrck2_gap_mm']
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
                      'hold_limit_case', 'impact_limit_case', 'left_index_limit_case'):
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
            previous.assert_called_once_with('example', certify_raw=True, references=('mpm2',))
            self.assertEqual([c.args for c in stored.call_args_list],
                             [('mpm2_maple', 'base', False), ('example_maple', 'new', True)])

    def test_wrist_stage_binding(self):
        with patch.object(wrist, 'replay') as replay:
            wrist.check('example')
            replay.assert_called_once_with('example', False, baseline='mpm2', stage='cedar')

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
            raw = ev.prior.native_onset(ev.BASE, hz, row['after_touchdown'])
            self.assertEqual(raw, stored['after']['index_onset'])
            self.assertEqual(raw['samples_10ms'], hz//100)
            self.assertEqual(raw['samples_20ms'], hz//50)


    def test_render_routes(self):
        skip = {name: lambda *a, **k: None for name in
                ('contact', 'record', 'verify_contact', 'verify_wrist', 'verify_body')}
        with patch.multiple(release, **skip), patch.object(release, 'job') as job, \
                patch.object(release, 'run') as run, patch.object(release, 'check_archive') as review:
            for local in (False, True):
                job.reset_mock()
                release.release('example', render=True, local=local)
                run.assert_called_with('example', True, local, review=ev.certify, movie='cedar_movie')
                review.assert_called_with('example', local)
                media = [c for c in job.call_args_list if c.args[0].startswith('cedar_')]
                expected = [call('cedar_tail', 'example')]
                if local:
                    expected += [call('cedar_' + name, 'example') for name in ('sync', 'focus', 'rates')]
                else:
                    expected += [call('cedar_body_movie', 'example', '--robot-only')]
                self.assertEqual(media, expected)

    def test_native_slip_matches_whole_winding_window(self):
        with np.load(ev.ROOT/(ev.BASE+'_glide.npz'),allow_pickle=False) as data:
            for hz, suffix, pair in zip(ev.HZ, ('','Half'), self.contact['pairs'], strict=True):
                name = ev.BASE + suffix
                trace = data[name+'_release']
                path = data[name+'_path']
                row = self.old['pairs'][ev.HZ.index(hz)]
                slip = motion.larch_motion.index_slip(trace, path, hz, row['after']['path_mm'][4])
                self.assertEqual(slip, pair['after']['index_slip'])
                self.assertEqual(slip['samples'], round(7.96*hz))
                self.assertGreater(slip['whole_mm'], slip['fourth_mm'])

    def test_replay_rejects_mismatched_baseline_and_no_gain(self):
        replay = deepcopy(self.contact)
        for p in replay['pairs']:
            p['before'] = deepcopy(p['after'])
        with patch.object(motion.prior, 'check', return_value=self.contact), \
                patch.object(motion.cove_motion, 'replay', return_value=replay):
            coarse, fine = replay['pairs']
            with self.assertRaisesRegex(ValueError, 'impulse did not drop'):
                motion.check('example')
            for ms in (10, 20):
                coarse['after']['index_onset'][f'impulse_{ms}ms_mNs'] -= .001
            with self.assertRaisesRegex(ValueError, 'travel did not decrease'):
                motion.check('example')
            fine['after']['index_slip']['whole_mm'] -= .001
            self.assertEqual(motion.check('example'), replay)
            fine['before']['index_slip']['whole_mm'] += .001
            with self.assertRaisesRegex(ValueError, 'different mpm2'):
                motion.check('example')


if __name__ == '__main__':
    unittest.main()
