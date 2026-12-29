"""Synthetic visibility, data integrity and layout tests, without rendering a video."""
import json
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageColor
import relay_player
import relay_focus as focus
import relay_movie as replay
import test_auto_movie


class CompletionTest(unittest.TestCase):
    def setUp(self):
        # Reuse the original synthetic two-grid experiment and give it a new fit.
        f = self.fixture = test_auto_movie.MovieGateTest()
        self.addCleanup(f.doCleanups)
        f.setUp()
        fit = f.root/'sharpa.npz'
        self.enterContext(patch.multiple(focus, FIT=fit, LM=f.track, SOURCE=f.source, FEED=f.root))
        self.enterContext(patch.object(replay, 'ROOT', f.root))
        self.assertFalse(f.landmarks['observed'][4, 1])
        self.fit = dict(fit_xyz=f.landmarks['xyz'].copy(), fit_weight=f.landmarks['confidence'].copy(),
                        confidence=f.landmarks['confidence'], source_sha256=focus.sha(f.source),
                        landmarks_sha256=focus.sha(f.track), t=f.landmarks['time_s'])
        self.fit['fit_weight'][4, 1] = .02
        self.fit['fit_xyz'][4, 1] += .001
        np.savez(fit, **self.fit)
        ref = f.root/'rly1_ref.npz'
        ref.write_bytes(b'new plan')
        self.auto = dict(f.auto, case='rly1', baseline='ors5', learned_checkpoint=False, ref_sha256=focus.sha(ref),
                         source_sha256=focus.sha(f.source), mapping_sha256=focus.sha(fit),
                         naturalness=[dict(passed=True), dict(passed=True)])
        for i, suffix in enumerate(('', 'Half')):
            name = 'rly1'+suffix
            (f.root/(name+'.npz')).write_bytes((f.root/('trial'+suffix+'.npz')).read_bytes())
            f.record['cases'][i]['name'] = name
            f.audit[i]['config']['fit'] = 'prior+rly1_ref'
            f.write(name+'_audit', f.audit[i])
        f.write('rly1_record', f.record)
        f.write('rly1_auto', self.auto)

    def test_native_impulse_graphs(self):
        from relay_quality import onset
        f = self.fixture
        report = dict(checks=[],baseline_files={})
        for suffix, hz in [('',2000),('Half',4000)]:
            force = np.zeros((round(hz*7.96),6))
            force[round(6.30*hz):,1] = .12
            data = dict(fourth_left_contact=onset(force,hz), uncut_min_N=.06)
            check = dict(hz=hz,measured=dict(retarget=data,baseline=data))
            for key in ['ors5','rly1']:
                name = key+suffix
                src = f.root/(name+'.npz')
                np.savez(src,release_trace=force,uncut_projection=np.full(hz,.06))
                if key=='ors5':
                    report['baseline_files'][name] = focus.sha(src)
                else:
                    check['sha256'] = focus.sha(src)
            report['checks'].append(check)
        import relay_plan
        with patch.object(relay_plan,'FEED',f.root):
            page = relay_player.force_plots('rly1',report)
            self.assertEqual(page.count('<polyline'),8)
            report['checks'][1]['sha256'] = 'invalid'
            with self.assertRaises(ValueError):
                relay_player.force_plots('rly1',report)

    def test_prior_is_not_a_measurement(self):
        track = replay.evidence('rly1')['track']
        self.assertEqual(track['observed_both_frames'], 197)
        self.assertFalse(track['observed']['left'][4])
        self.assertTrue(track['completed']['left'][4])
        self.assertFalse(any(track['completed']['right']))
        self.assertEqual(focus.visibility(False, True)[0], '估计补全')
        self.assertEqual(focus.visibility(False, False)[0], '缺测')
        with self.assertRaises(ValueError):
            focus.visibility(True, True)
        frame = Image.new('RGB', focus.SIZE)
        replay.availability(frame, 140, track)
        for x, y, color in ((244, 616, focus.VIOLET), (238, 646, focus.MUTED),
                            (238, 616, focus.GREEN)):
            self.assertEqual(frame.getpixel((x, y)), ImageColor.getrgb(color))

    def test_reject_changed_measurement_and_stale_fit(self):
        self.fit['fit_xyz'][0, 1] += .01
        np.savez(focus.FIT, **self.fit)
        with self.assertRaises(ValueError):
            focus.source_track(self.auto)
        with self.assertRaises(ValueError):
            focus.source_track(dict(self.auto, mapping_sha256=focus.sha(focus.FIT)))

    def test_no_marks_without_observation(self):
        human = Image.new('RGB', (1280, 720), 'white')
        raw = focus.reference(human, np.full((2, 21, 2), np.nan), np.zeros(2, bool))
        self.assertEqual(raw.getextrema(), ((255, 255),)*3)
        wind = dict(frame_stage=['测试'], tripod_force_N_RL=[[5., 2.]], overlap_s=[], frame_tension_N=[.5])
        with patch.object(focus, 'label') as labels, patch.object(focus, 'sketch',
                return_value=Image.new('RGB', (200, 200))) as sketches:
            focus.layout(0, raw, Image.new('RGB', focus.SIZE), np.zeros((2, 3, 21, 2)),
                         [False, False], [False, True], wind)
        self.assertEqual(sketches.call_count, 5)
        self.assertEqual(sum(c.args[3] == '估计补全' for c in labels.call_args_list), 1)
        self.assertFalse(any(c.args[3] == '视频估计' for c in labels.call_args_list))

    def test_frame_synchronous_forces(self):
        fn = np.zeros((16001, 6))
        fn[2800] = np.arange(1., 7.)
        fn[2801] = 100.
        fn[6780] = 1.
        force = focus.force_trace(fn)
        self.assertEqual((len(force), force[0], force[1], force[-1]), (200, [6., 15.], [0., 0.], [3., 3.]))
        fn[11, 1] = -1.
        with self.assertRaises(ValueError):
            focus.force_trace(fn)

    def test_pre_cut_native_minimum_and_last_video_frame(self):
        raw = np.full(399, .3)
        raw[160] = .17
        raw[398] = .04
        z = dict(uncut_projection=raw, dt=.00025, tension=np.r_[np.zeros(6780), raw[::8]])
        data = replay.precut_trace(z)
        self.assertEqual(data['frame_tension_N'], [.3, .17, .3])
        self.assertEqual(data['start_frame'], 339)
        self.assertAlmostEqual(data['minimum_time_s'], 13.56+.0995)
        self.assertEqual(data['min_N'], .04)
        z['tension'][6800] = .4
        with self.assertRaises(AssertionError):
            replay.precut_trace(z)

    def test_player_time_step_and_impulse_order(self):
        item = dict(fourth_left_contact=dict(index_first_N=.12, index_impulse_10_20_mNs=[.88, 1.15]),
                    fourth_left_jerk=dict(peak=1200), jerk_rms_rad_s3_RL=[60, 80], max_axial_mm=1.2,
                    slip_mm_RL_tripods=[.15, .55], tension_min_max_N=[.2, .8], uncut_min_N=.08)
        rows = [dict(hz=hz, measured=dict(baseline=item, retarget=item)) for hz in (2000, 4000)]
        table = relay_player.comparison_rows(rows)
        self.assertIn('初触后 10 ms', table)
        self.assertIn('0.0800', table)
        with self.assertRaises(ValueError):
            relay_player.comparison_rows(rows[::-1])
        item['fourth_left_contact']['index_impulse_10_20_mNs'].reverse()
        with self.assertRaises(ValueError):
            relay_player.comparison_rows(rows)

    def test_local_player_selection_and_four_jumps(self):
        f = self.fixture
        path = f.root/'rly1_verified'
        path.mkdir()
        prior = f.root/'ors5_verified'
        prior.mkdir()
        (prior/focus.MASTER).write_bytes(b'old')
        (path/focus.FILE).write_bytes(b'private diagnostic')
        master = dict(frames=800, fps=25, size=[1920, 1080], body_frame_indices=list(range(800)),
                      source_output_range=[140, 340], source_sha256='video', sha256='master',
                      winding=dict(overlap_s=[[n, n+.2] for n in (6., 8., 10., 12.)],
                                   tripod_force_N_RL=[[1., 2.]]*200))
        before = dict(master, trial='ors5', sha256=focus.sha(prior/focus.MASTER))
        (prior/'body_checks.json').write_text(json.dumps([before]))
        checks = [dict(measured=dict(retarget=dict(fourth_left_contact=dict(first_time_s=11.9))))]*2
        report = dict(case='rly1', passed=True, baseline='ors5', baseline_files={}, checks=checks)
        f.write('rly1_results', report)
        log = dict(case='rly1', local_only=True, master_sha256='master', sha256=focus.sha(path/focus.FILE),
                   frames=200, fps=25, simulation_ticks=list(range(140, 340)), tripod_force_N_RL=[[1., 2.]]*200)
        (path/focus.LOG).write_text(json.dumps(log))
        modules = dict(relay_plan=SimpleNamespace(FEED=f.root, OUT=f.root, BASE='ors5', sha=focus.sha),
                       relay_accept=SimpleNamespace(read=focus.read, require=focus.require, protection=dict))
        with patch.dict(sys.modules, modules), patch.multiple(relay_player, comparison_rows=lambda _: '', force_plots=lambda *_: 'curves'), \
                patch.object(relay_player, 'provenance', return_value=(path, master, report)):
            relay_player.page('rly1')
            text = (path/'compare.html').read_text(encoding='utf-8')
            self.assertEqual(text.count(' 次交接</button>'), 4)
            self.assertIn('../ors5_verified/'+focus.MASTER, text)
            self.assertIn(focus.FILE, text)
            self.assertNotIn('@ROWS', text)
            self.assertIn('<main>curves</main>', text)
            with self.assertRaises(FileExistsError):
                relay_player.page('rly1')

    def test_baseline_and_failed_trials_are_protected(self):
        for key in ('ors5', 'ors5Half', 'avx41', 'bte1', '../trial', 'rly1Half'):
            with self.assertRaises(ValueError):
                replay.evidence(key)
        self.fixture.write('rly1_auto', dict(self.auto, baseline='bte1'))
        with self.assertRaises(ValueError):
            replay.evidence('rly1')
        self.fixture.write('rly1_auto', dict(self.auto, passed=False))
        with self.assertRaises(ValueError):
            replay.evidence('rly1')


if __name__ == '__main__':
    unittest.main()
