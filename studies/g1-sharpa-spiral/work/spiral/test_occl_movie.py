"""Synthetic visibility, data integrity and layout tests, without rendering a video."""
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageColor
import occl_focus as focus
import occl_movie as replay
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
        ref = f.root/'trial_ref.npz'
        ref.write_bytes(b'new plan')
        self.auto = dict(f.auto, baseline='avx41', learned_checkpoint=False, ref_sha256=focus.sha(ref),
                         source_sha256=focus.sha(f.source), mapping_sha256=focus.sha(fit),
                         naturalness=[dict(passed=True), dict(passed=True)])
        f.write('trial_auto', self.auto)

    def test_prior_is_not_a_measurement(self):
        track = replay.evidence('trial')['track']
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
        wind = dict(frame_stage=['测试'], overlap_s=[], frame_tension_N=[.5])
        with patch.object(focus, 'label') as labels, patch.object(focus, 'sketch',
                return_value=Image.new('RGB', (200, 200))) as sketches:
            focus.layout(0, raw, Image.new('RGB', focus.SIZE), np.zeros((2, 3, 21, 2)),
                         [False, False], [False, True], wind)
        self.assertEqual(sketches.call_count, 5)
        self.assertEqual(sum(c.args[3] == '估计补全' for c in labels.call_args_list), 1)
        self.assertFalse(any(c.args[3] == '视频估计' for c in labels.call_args_list))

    def test_baseline_and_failed_trials_are_protected(self):
        for key in ('avx41', 'avx41Half', 'bte1', '../trial'):
            with self.assertRaises(ValueError):
                replay.evidence(key)
        self.fixture.write('trial_auto', dict(self.auto, baseline='bte1'))
        with self.assertRaises(ValueError):
            replay.evidence('trial')
        self.fixture.write('trial_auto', dict(self.auto, passed=False))
        with self.assertRaises(ValueError):
            replay.evidence('trial')


if __name__ == '__main__':
    unittest.main()
