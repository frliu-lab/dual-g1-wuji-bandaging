"""Synthetic body traces test the checker only. No MuJoCo or private runs."""
import io
import json
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import maple_body as mb


def fixture(hz, wrap=0., finish=0.):
    gains = (.8, .75, wrap, finish)
    # Generate feedforward by differencing the entire native clock, the way
    # the controller does it, independently of the verifier's sparse stencil.
    warm = round(.12 * hz)
    pick = slice(warm, None, hz // mb.RATE)
    ref = mb.posture(np.arange(warm + 32 * hz + 1) * (1 / hz) - .12, *gains)
    vel = np.diff(ref, axis=0, prepend=ref[:1]) / (1 / hz)
    acc = np.diff(vel, axis=0, append=vel[-1:]) / (1 / hz)
    pose = ref[pick]
    data = {k: np.zeros(shape) for k, shape in mb.SHAPES.items()}
    q = data['q']
    data['stance'][2:4] = [.79, 1.]
    q[:, :3] = data['stance'][:3] + pose[:, :3]
    q[:, 3], q[:, 4] = np.cos(pose[:, 3] / 2), np.sin(pose[:, 3] / 2)
    q[:, [10, 16]] = pose[:, 6:7]
    q[:, 19:22] = pose[:, 4:]
    q[:, 22:] = .25 * np.sin(mb.TIME[:, None])
    data['arm_ref'] = q[:, 22:] + .0001
    data['wrench'][:, :, 2] = [140., 160.]
    data['v'], data['desired'] = vel[pick], acc[pick]
    feet = [dict(side=side, feasible=True, min_vertical_N=x, max_vertical_N=x,
                 all_steps_min_N=x, all_steps_min_margin_mm=10., all_steps_required_mu=.2,
                 max_sole_drift_mm=.01) for side, x in [('left', 140.), ('right', 160.)]]
    checks = dict(samples=len(q), feet=feet, gates=dict(stance=True))
    checks['pass'] = True
    body = dict(foot_checks=checks, max_arm_tracking_error_rad=abs(q[:, 22:] - data['arm_ref']).max(),
                max_base_translation_mm=12., max_body_torque_fraction=.7, policy_hz=100.,
                servo_steps=len(ref), policy_updates=3201, settle_updates=12, max_applied_policy_error_Nm=0.,
                max_joint_accel_rad_s2=60., max_joint_speed_rad_s=3., max_rne_residual=1.e-9,
                min_body_limit_margin_rad=.1)
    return data, hz, gains, body


class BodyTests(unittest.TestCase):
    def test_last_arc(self):
        stats = mb.measure(*fixture(4000, finish=.84))
        self.assertAlmostEqual(stats['wrapping_roll_range_deg'], 3.8 * .84)

    def test_both_native_stencils_and_optional_wrap(self):
        for hz, wrap in ((2000, 0.), (4000, .6)):
            stats = mb.measure(*fixture(hz, wrap))
            self.assertAlmostEqual(stats['wrapping_roll_range_deg'], 2 * 3.8 * wrap)
            self.assertAlmostEqual(stats['waist_yaw_roll_pitch_range_deg'][2], .8 * 5.2)
            self.assertEqual(stats['feet']['left']['native_min_N'], 140.)

    def test_wrong_command_clock_or_missing_motion(self):
        data, hz, gains, body = fixture(4000, .7)
        with self.assertRaisesRegex(ValueError, 'WBC posture'):
            mb.measure(data, 2000, gains, body)
        data['q'][:, [10, 16]] = 0.
        with self.assertRaisesRegex(ValueError, 'knee'):
            mb.measure(data, hz, gains, body)
        with self.assertRaisesRegex(ValueError, 'inactive'):
            mb.measure(data, hz, (0., .7, .7), body)

    def test_bad_arm_tracking_and_loss_of_support(self):
        args = fixture(2000)
        data = args[0]
        data['arm_ref'][300, 3] += .02
        with self.assertRaisesRegex(ValueError, 'arm tracking'):
            mb.measure(*args)
        data['arm_ref'][300, 3] -= .02
        data['wrench'][359, 1, 2] = 0.
        with self.assertRaisesRegex(ValueError, 'unloading'):
            mb.measure(*args)

    def test_public_replay_without_private_runs(self):
        # Capture the two published files in memory, then remove raw access.
        key = 'test_maple'
        report = dict(case=key, baseline=mb.BASE, passed=True, pairs=[], config={})
        reports = {key + '_maple': report}
        packet, playback = MagicMock(), io.BytesIO()
        samples = {}
        for case, hz in zip((key, key + 'Half'), mb.HZ, strict=True):
            data, _, gains, body = fixture(hz)
            digest = str(hz) * 16
            config = dict(zip(mb.PARAMS, gains))
            report['config'] = config
            report['pairs'].append(dict(dt_ms=1000 / hz, after=dict(sha256=digest)))
            audit = dict(time_s=32., dt=1 / hz, checked_steps=body['servo_steps'], whole_body=body,
                         config=dict(config, dt=1 / hz), sha256=digest,
                         gates=dict(support=True, equilibrium=True, coupled=True, policy=True))
            audit['pass'] = True
            reports[case + '_audit'] = audit
            samples[case] = {case + '_' + k: v for k, v in dict(data, sha256=digest).items()}
            if case == key:
                video = np.zeros((800, 80), dtype='f')
                video[:, mb.Q] = data['q'][:-1:20]
                np.savez(playback, body_q=video)
        with patch.object(mb, 'ROOT') as root, patch.object(mb, 'read', reports.__getitem__), \
                patch.object(mb, 'extract', side_effect=lambda case, *_: samples[case]) as raw:
            root.__truediv__.side_effect = lambda name: packet if name.endswith('_body.npz') else io.BytesIO(playback.getvalue())
            packet.with_suffix.return_value.write_text.side_effect = lambda text: reports.update(test_maple_body=json.loads(text))
            certified = mb.check(key, write=True)
            packet.read_bytes.return_value = packet.write_bytes.call_args.args[0]
            raw.side_effect = AssertionError('raw files unavailable')
            self.assertEqual(mb.check(key), certified)
            reports[key + 'Half_audit']['sha256'] = 'f' * 64
            with self.assertRaisesRegex(ValueError, 'body and hand'):
                mb.check(key)


if __name__ == '__main__':
    unittest.main()
