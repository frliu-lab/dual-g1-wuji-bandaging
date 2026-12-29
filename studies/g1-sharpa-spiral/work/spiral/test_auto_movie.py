"""Synthetic-only checks. No video reader, encoder or GL context required."""
from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageColor

import auto_movie as am


class MovieGateTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root/'clip.mp4'
        self.track = self.root/'landmarks.npz'
        self.enterContext(patch.multiple(am, ROOT=self.root, SOURCES=self.source, LANDMARKS=self.track))
        self.source.write_bytes(b'fake source')
        seen = np.ones((200, 2), bool)
        seen[1:3, 0] = False
        seen[4, 1] = False
        self.landmarks = dict(observed=seen, confidence=.5*seen, xyz=np.zeros((200, 2, 21, 3)),
                              chosen=np.where(seen, np.arange(400).reshape(200, 2), -1),
                              video_sha256=am.digest(self.source), fps=25,
                              time_s=np.arange(200)/25., sides=['right', 'left'])
        np.savez(self.track, **self.landmarks)
        self.audit, cases, hashes = [], [], []
        for i, name in enumerate(('trial', 'trialHalf')):
            raw = self.root/(name+'.npz')
            raw.write_bytes(name.encode())
            hashes.append(am.digest(raw))
            dt = .0005/(i+1)
            cases.append(dict(name=name, sha256=hashes[i], dt_ms=dt*1000,
                              passes_numerical_gates=True, clear=True,
                              loaded_axial_both_rates_pass=True, peak_loaded_axial_mm=3.,
                              low_tension=dict(nonpositive_steps=0),
                              roll_surface=dict(samples=796, over_0p01mm=0),
                              reel_mesh=dict(full=dict(samples=3201, over_0p01mm=0))))
            audit = dict(sha256=hashes[i], gates=dict.fromkeys(am.GATES, True), dt=dt,
                         config=dict(fit='prior+trial_ref'), tension_range_N=[.2, .6],
                         whole_body=dict(policy_hz=100, policy_updates=3201, settle_updates=12))
            audit['pass'] = True
            self.audit.append(audit)
            self.write(name+'_audit', audit)
        self.record = dict(dict.fromkeys(am.RECORD, True), cases=cases,
                           max_reel_delta_mm=.1, max_tool_delta_mm=.2)
        self.write('trial_record', self.record)
        self.auto = dict(case='trial', solver='JointWBC QP', passed=True, sha256=hashes,
                         landmarks_sha256=am.digest(self.track))
        self.write('trial_auto', self.auto)

    def write(self, name, data):
        (self.root/(name+'.json')).write_text(json.dumps(data), encoding='utf-8')

    def test_pair_and_observation_timing(self):
        evidence = am.evidence('trial')
        self.assertEqual([r['dt_ms'] for r in evidence['pairs']], [.5, .25])
        track = evidence['track']
        self.assertEqual(track['simulation_frames'], [140, 340])
        self.assertEqual(track['observed_both_frames'], 197)
        self.assertFalse(track['observed']['right'][1])
        self.assertFalse(track['observed']['left'][4])
        self.assertFalse(track['human_full_body'])

    def test_no_stale_or_unapproved_inputs(self):
        for key in ('bte1', 'bte1Half', '../trial'):
            with self.assertRaises(ValueError):
                am.evidence(key)
        for kwargs in (dict(case='old'), dict(passed=1), dict(solver='external'),
                       dict(sha256=self.auto['sha256'][::-1]), dict(landmarks_sha256='old')):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.write('trial_auto', dict(self.auto, **kwargs))
                am.evidence('trial')
        self.write('trial_auto', self.auto)
        self.source.write_bytes(b'new source')
        with self.assertRaises(ValueError):
            am.evidence('trial')

    def test_physical_gates(self):
        for name, audit in zip(('trial', 'trialHalf'), self.audit):
            for kwargs in (dict(gates={}), dict(gates=dict(audit['gates'], policy=False)),
                           dict(config=dict(fit='prior')), dict(dt=.001)):
                with self.subTest(name=name, kwargs=kwargs), self.assertRaises(ValueError):
                    self.write(name+'_audit', dict(audit, **kwargs))
                    am.evidence('trial')
            self.write(name+'_audit', audit)
        self.write('trial_record', dict(self.record, reel_surface_check=False))
        with self.assertRaises(ValueError):
            am.evidence('trial')
        self.write('trial_record', self.record)
        (self.root/'trialHalf.npz').write_bytes(b'new trace')
        with self.assertRaises(ValueError):
            am.evidence('trial')

    def test_filled_track_cannot_count_as_detection(self):
        np.savez(self.track, **dict(self.landmarks, observed=np.ones((200, 2), bool)))
        with self.assertRaises(ValueError):
            am.observation_info(am.digest(self.track))

    def test_overlay_is_outside_panels_and_only_during_source(self):
        track = am.evidence('trial')['track']
        frame = Image.new('RGB', am.movie.FRAME, '#000000')
        for outside in (139, 340):
            am.availability(frame, outside, track)
            self.assertIsNone(frame.getbbox())
        for i in (140, 339):
            am.availability(frame, i, track)
            self.assertEqual(frame.getbbox(), (36, 600, 637, 664))
            white, teal, gold = map(ImageColor.getrgb, (am.movie.white, am.movie.teal, am.movie.gold))
            self.assertEqual(frame.getpixel((236+(i-140)*2, 616)), white)
            self.assertEqual(frame.getpixel((238, 616)), teal)
            self.assertEqual(frame.getpixel((238, 646)), gold)
            self.assertEqual(frame.getpixel((244, 616)), gold)

    def test_render_blocked_before_io(self):
        self.write('trial_auto', dict(self.auto, passed=False))
        with patch.object(am, 'render') as render, self.assertRaises(ValueError):
            am.run('trial')
        render.assert_not_called()
        self.assertFalse((self.root/'trial_verified').exists())

    def test_verify_only_checks_both_products_without_writes(self):
        with patch.object(am, 'prepare', return_value=(None, {'file': am.movie.ROBOT_FILE}, None, None)), \
                patch.object(am.movie, 'SOURCES', self.source), patch.object(am.movie, 'validate') as validate, \
                patch.object(am, 'render') as render:
            am.run('trial', verify_only=True)
        render.assert_not_called()
        self.assertFalse((self.root/'trial_verified').exists())
        self.assertEqual([c.args[1]['file'] for c in validate.call_args_list],
                         [am.movie.ROBOT_FILE, am.movie.FILE])

    def test_public_and_local_targets_share_robot_panels_only(self):
        # No actual images or streams. Distinct tokens stand for individual panels.
        movie = am.movie
        self.enterContext(patch.object(movie.mj, 'Renderer', return_value=nullcontext()))
        self.enterContext(patch.multiple(movie, SOURCES=self.source, STILLS=(),
                          encoder=Mock(return_value=Mock()), samples=lambda p: p,
                          source_frames=lambda: ('human' for _ in range(200))))
        self.enterContext(patch.object(am, 'chart'))
        self.enterContext(patch.object(am, 'availability'))
        self.enterContext(patch.object(am.cedar, 'layout', return_value=Mock()))
        self.enterContext(patch.object(am.cedar, 'panels_for_frame',
                          side_effect=lambda i, *args: ('overhead', i, 'hands')))
        record = self.enterContext(patch.object(movie, 'record'))
        info = dict(file=movie.ROBOT_FILE, hand_track={})
        am.render(self.root, None, info, None, range(movie.COUNT))
        self.assertEqual(len(record.call_args_list), 2)
        robot, local = [c.args[2] for c in record.call_args_list]
        self.assertEqual(len(robot), 800)
        for i in range(800):
            self.assertEqual(robot[i], ('overhead', i, 'hands'))
            self.assertEqual(local[i], ('human' if 140 <= i < 340 else 'overhead', i, 'hands'))


if __name__ == '__main__':
    unittest.main()
