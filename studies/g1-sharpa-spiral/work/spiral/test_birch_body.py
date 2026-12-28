"""Synthetic command, measurement and public replay checks for Birch."""
import hashlib
import io
import json
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import birch_body as cb
import test_willow_body as prior
import willow_posture


def fixture(hz, weight=1., pickup=0.):
    """Generate native commands before sampling, independently of cb.reference."""
    def command(t, *gains):
        return cb.posture(t, *gains, weight, pickup)

    with patch.object(prior.cb, 'posture', command):
        data, _, gains, body = prior.fixture(hz, bridge=1.08, dip=1.05)
    return data, hz, (*gains, weight, pickup), body


def baseline(hz):
    name = cb.BASE + ('Half' if hz == 4000 else '')
    data, _, gains, _ = prior.fixture(hz, bridge=1.08, dip=1.05)
    pose = willow_posture.posture(cb.TIME, *gains)
    return dict(case=name, sha256='b'*64, setdown=cb.motion(data, pose, cb.SETDOWN),
                **cb.motion(data, pose, cb.FOLLOW))


class BirchBodyTests(unittest.TestCase):
    def test_neutral_and_early_commands(self):
        gains = (1., 1., 0., 0., .97, 1., 1.08, 1.05)
        original = willow_posture.posture(cb.TIME, *gains)
        self.assertTrue(np.array_equal(cb.posture(cb.TIME, *gains), original))
        command = cb.posture(cb.TIME, *gains, 1.)
        retained = (cb.TIME <= 21.) | ((cb.TIME >= 25.42) & (cb.TIME <= 28.82)) | (cb.TIME >= 31.85)
        self.assertTrue(np.array_equal(command[retained], original[retained]))
        self.assertGreater(abs(command[:, 6]-original[:, 6]).max(), .04)

    def test_motion_across_both_clocks(self):
        for hz, gain in ((2000, .55), (4000, 1.1)):
            with self.subTest(hz=hz, gain=gain):
                out = cb.measure(*fixture(hz, gain))
                summary = out['follow']
                self.assertEqual(summary['windows'], 5351)
                self.assertEqual(summary['continuous']['windows'], 12801)
                self.assertEqual(summary['setdown']['samples'], 276)
                self.assertEqual(summary['min_normal_N_LR'], [140., 160.])
                self.assertGreater(summary['min_window_travel_deg'], 0.)
                self.assertGreater(summary['min_window_integrated_speed_deg'], 0.)
                self.assertGreater(min(summary['setdown']['knee_range_deg_LR']), 0.)
                cb.compare(summary, baseline(hz))

    def test_wrong_gains_or_clock(self):
        data, hz, gains, body = fixture(4000)
        for invalid in (0., -1., 1.31, np.nan):
            with self.assertRaisesRegex(ValueError, 'inactive'):
                cb.measure(data, hz, (*gains[:-2], invalid, 0.), body)
        with self.assertRaisesRegex(ValueError, 'WBC posture'):
            cb.measure(data, hz, (*gains[:-1], .3), body)
        with self.assertRaisesRegex(ValueError, 'WBC posture'):
            cb.measure(data, 2000, gains, body)

    def test_pickup_roll_ends_before_winding_yaw(self):
        for hz, gain in ((2000, .55), (4000, 1.)):
            args = fixture(hz, pickup=gain)
            report = cb.measure(*args)['follow']
            self.assertEqual(report['continuous']['windows'], 15601)
            self.assertGreater(report['pickup']['counterroll_range_deg'], 3.5*gain)
            cmd = cb.posture(cb.TIME, *args[2])
            base = cb.posture(cb.TIME, *args[2][:-1])
            self.assertTrue(np.array_equal(cmd[cb.TIME >= 4.55], base[cb.TIME >= 4.55]))
            np.testing.assert_allclose(cmd[cb.TIME < 4.55, 3]+cmd[cb.TIME < 4.55, 5], 0.)
        with self.assertRaisesRegex(ValueError, 'inactive'):
            cb.measure(*fixture(4000, pickup=-.5))

    def test_frozen_pose_and_velocity_at_setdown(self):
        data, hz, gains, _ = fixture(2000)
        plan, speed, _ = cb.reference(hz, gains)
        ix = cb.span(*cb.SETDOWN)
        pose = plan.copy()
        pose[ix] = pose[ix.start]
        with self.assertRaisesRegex(ValueError, 'interrupted'):
            cb.follow(data, pose, plan, speed)
        data['v'][ix] = 0.
        with self.assertRaisesRegex(ValueError, 'interrupted'):
            cb.follow(data, plan, plan, speed)

    def test_frozen_knee_and_incomplete_recovery(self):
        data, hz, gains, _ = fixture(4000)
        plan, speed, _ = cb.reference(hz, gains)
        for ix in (cb.span(*cb.SETDOWN), cb.span(30.78, 31.5)):
            paused = data['q'].copy()
            paused[ix, 10] = paused[ix.start, 10]
            with self.assertRaisesRegex(ValueError, 'missing knee'):
                cb.follow(dict(data, q=paused), plan, plan, speed)
        data['v'][-1, 6] = .1
        with self.assertRaisesRegex(ValueError, 'unfinished'):
            cb.follow(data, plan, plan, speed)

    def test_comparison_rejects_regression(self):
        before = baseline(2000)
        after = cb.measure(*fixture(2000))['follow']
        with self.assertRaisesRegex(ValueError, 'no measurable'):
            cb.compare(before, before)
        for key in ('peak_rad_s2', 'rms_rad_s3'):
            worse = dict(after['roll_waist'], **{key: before['roll_waist'][key]})
            with self.assertRaisesRegex(ValueError, 'did not decrease'):
                cb.compare(dict(after, roll_waist=worse), before)

    def test_round_trip_public_without_private_trials(self):
        key = 'test_birch'
        report = dict(case=key, baseline=cb.BASE, passed=True, pairs=[], config={})
        reports = {key + '_birch': report}
        packet, playback = MagicMock(), io.BytesIO()
        files = {key + '_body.npz': packet}
        for case, hz in zip((key, key + 'Half'), cb.HZ, strict=True):
            data, _, gains, body = fixture(hz)
            report['config'] = dict(zip(cb.PARAMS, gains))
            config = dict(report['config'], dt=1/hz)
            config.pop('body_pickup')
            blob, q = prior.dump(data, hz, config)
            digest = hashlib.sha256(blob).hexdigest()
            report['pairs'].append(dict(dt_ms=1000/hz, after=dict(sha256=digest), before=dict(sha256='b'*64)))
            audit = dict(time_s=32., dt=1/hz, checked_steps=body['servo_steps'], whole_body=body,
                         overlaps_s=prior.OVERLAPS, config=config, sha256=digest,
                         gates=dict(support=True, equilibrium=True, coupled=True, policy=True))
            audit['pass'] = True
            reports[case + '_audit'] = audit
            files[case + '.npz'] = MagicMock()
            files[case + '.npz'].open.return_value = io.BytesIO(blob)
            if case == key:
                np.savez(playback, body_q=q[:-1:20].astype('f'))

        def resolve(name):
            return io.BytesIO(playback.getvalue()) if name.endswith('_playback.npz') else files[name]
        before = [baseline(hz) for hz in cb.HZ]
        with patch.object(cb, 'ROOT') as root, patch.object(cb, 'read', reports.__getitem__), \
                patch.object(cb, 'baseline_motion', return_value=before):
            root.__truediv__.side_effect = resolve
            packet.with_suffix.return_value.write_text.side_effect = lambda text: reports.update(test_birch_body=json.loads(text))
            certified = cb.check(key, write=True)
            packet.read_bytes.return_value = packet.write_bytes.call_args.args[0]
            del files[key + '.npz'], files[key + 'Half.npz']
            self.assertEqual(cb.check(key), certified)
            before[1]['sha256'] = 'c'*64
            with self.assertRaisesRegex(ValueError, 'body comparison source'):
                cb.check(key)
            before[1]['sha256'] = 'b'*64
            reports[case + '_audit']['config']['body_follow'] = .1
            with self.assertRaisesRegex(ValueError, 'body and hand'):
                cb.check(key)


if __name__ == '__main__':
    unittest.main()
