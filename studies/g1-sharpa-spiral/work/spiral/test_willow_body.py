"""Test winding body replay on synthetic records only, with no simulation or I/O."""
import hashlib
import io
import json
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import willow_body as cb

OVERLAPS = [[6.1, 6.4], [7.9, 8.2], [10., 10.4], [12., 12.2]]


def fixture(hz, flow=.8, bridge=.8, dip=0.):
    gains = (.8, .75, 0., 0., flow, 0., bridge, dip)
    # Use the whole native trajectory and then subsample it. This is
    # independent of the sparse neighbouring samples in the verifier.
    warm = round(.12 * hz)
    t = np.arange(warm + 32*hz + 1) * (1 / hz) - .12
    pick = slice(warm, None, hz // cb.RATE)
    ref = cb.posture(t, *gains)
    vel = np.diff(ref, axis=0, prepend=ref[:1]) * hz
    acc = np.diff(vel, axis=0, append=vel[-1:]) * hz
    pose = ref[pick]
    data = {k: np.zeros(shape) for k, shape in cb.SHAPES.items()}
    q = data['q']
    data['stance'][2:4] = [.79, 1.]
    q[:, :3] = data['stance'][:3] + pose[:, :3]
    q[:, 3], q[:, 4] = np.cos(pose[:, 3]/2), np.sin(pose[:, 3]/2)
    q[:, [10, 16]] = pose[:, 6:7] + pose[:, 3:4] * [1., -1.]
    q[:, 19:22] = pose[:, 4:]
    q[:, 22:] = .25*np.sin(cb.TIME[:, None])
    data['arm_ref'] = q[:, 22:] + .0001
    data['wrench'][:, :, 2] = [140., 160.]
    for start, end in OVERLAPS:
        data['fn'][(cb.TIME >= start) & (cb.TIME <= end)] = 2.
    data['v'], data['desired'] = vel[pick], acc[pick]
    data['extra_v'][:, [5, 11]] = vel[pick, 6:7] + vel[pick, 3:4] * [1., -1.]
    data['extra_v'][:, 14:] = .25*np.cos(cb.TIME[:, None])
    feet = [dict(side=side, feasible=True, min_vertical_N=x, max_vertical_N=x,
                 all_steps_min_N=x, all_steps_min_margin_mm=10., all_steps_required_mu=.2,
                 max_sole_drift_mm=.01) for side, x in [('left', 140.), ('right', 160.)]]
    checks = dict(samples=len(q), feet=feet, gates=dict(stance=True))
    checks['pass'] = True
    body = dict(foot_checks=checks, max_arm_tracking_error_rad=abs(q[:, 22:] - data['arm_ref']).max(),
                max_base_translation_mm=20., max_body_torque_fraction=.7, policy_hz=100.,
                servo_steps=len(ref), policy_updates=3201, settle_updates=12, max_applied_policy_error_Nm=0.,
                max_joint_accel_rad_s2=60., max_joint_speed_rad_s=3., max_rne_residual=1.e-9,
                min_body_limit_margin_rad=.1)
    return data, hz, gains, body


def dump(data, hz, config):
    """Pack the compact fixture back into MuJoCo joint order for certification."""
    n = len(cb.TIME)
    q, v, desired = np.zeros((n, 80)), np.zeros((n, 79)), np.zeros((n, 79))
    q[:, cb.Q], v[:, cb.V] = data['q'], data['v']
    v[:, cb.EXTRA], desired[:, cb.V] = data['extra_v'], data['desired']
    stance = np.zeros(80)
    stance[cb.Q] = data['stance']
    sole = np.zeros((round(32.12*hz)+1, 2, 6))
    sole[:] = data['wrench'][0]
    raw = io.BytesIO()
    np.savez_compressed(raw, **config, t=cb.TIME-5.6, body_steps=len(sole), stance_q=stance,
                        body_q=q, body_v=v, body_desired=desired, arm_ref=data['arm_ref'], fn=data['fn'],
                        body_wrench=data['wrench'], sole_trace=sole)
    return raw.getvalue(), q


class WillowBodyTests(unittest.TestCase):
    def test_continuous_reach_with_and_without_pitch(self):
        for hz in cb.HZ:
            for dip in (0., .6):
                with self.subTest(hz=hz, dip=dip):
                    data, _, gains, body = fixture(hz, dip=dip)
                    reach = cb.measure(data, hz, gains, body)['bridge']
                    self.assertEqual((reach['start_s'], reach['end_s']), (15.8, 20.5))
                    self.assertEqual((reach['samples'], reach['windows']), (2351, 2201))
                    self.assertGreater(reach['min_window_travel_deg'], 0.)
                    self.assertGreater(reach['min_window_integrated_speed_deg'], 0.)
                    self.assertEqual(reach['peak_tracking_error_deg_s'], 0.)
                    self.assertGreater(min(reach['knee_range_deg_LR']), 0.)
                    self.assertEqual(reach['waist_yaw_roll_pitch_range_deg'][2] > 0., bool(dip))

    def test_inactive_or_wrong_reach(self):
        with self.assertRaisesRegex(ValueError, 'inactive'):
            cb.measure(*fixture(4000, bridge=0.))
        data, hz, gains, body = fixture(2000, dip=.35)
        with self.assertRaisesRegex(ValueError, 'WBC posture'):
            cb.measure(data, hz, (*gains[:-1], 0.), body)
        for dip in (-1., 1.31, np.nan):
            with self.assertRaisesRegex(ValueError, 'inactive'):
                cb.measure(data, hz, (*gains[:-1], dip), body)

    def test_paused_motion_near_roll_reversal(self):
        data, hz, gains, _ = fixture(2000)
        plan, speed, _ = cb.reference(hz, gains)
        pause = slice(round(18.9*cb.RATE), round(19.4*cb.RATE))
        pose = plan.copy()
        pose[pause] = pose[pause.start]
        with self.assertRaisesRegex(ValueError, 'interrupted shears reach'):
            cb.bridge(data, pose, plan, speed)
        data['v'][pause] = 0.
        with self.assertRaisesRegex(ValueError, 'interrupted shears reach'):
            cb.bridge(data, plan, plan, speed)
        data['v'] = -speed
        with self.assertRaisesRegex(ValueError, 'velocity tracking'):
            cb.bridge(data, plan, plan, speed)

    def test_knee_frozen_only_during_pickup(self):
        data, hz, gains, _ = fixture(4000)
        plan, speed, _ = cb.reference(hz, gains)
        span = (cb.TIME >= 15.8) & (cb.TIME <= 20.5)
        data['q'][span, 10] = data['q'][span, 10].mean()
        with self.assertRaisesRegex(ValueError, 'frozen knee during shears'):
            cb.bridge(data, plan, plan, speed)

    def test_both_clocks_full_winding(self):
        for hz, flow in ((2000, .45), (4000, 1.25)):
            report = cb.measure(*fixture(hz, flow))
            winding = report['winding']
            self.assertEqual(winding['samples'], 3981)
            self.assertEqual(len(winding['phases']), 4)
            self.assertEqual([x['overlap_s'] for x in winding['handoffs']], OVERLAPS)
            self.assertGreater(winding['min_combined_roll_waist_speed_deg_s'], 0.)
            self.assertAlmostEqual(winding['pelvis_roll_range_deg'], 4.7 * flow, places=4)
            self.assertEqual(report['feet']['right']['native_min_N'], 160.)

    def test_wrong_clock_or_inactive_flow(self):
        data, _, gains, body = fixture(4000)
        with self.assertRaisesRegex(ValueError, 'WBC posture'):
            cb.measure(data, 2000, gains, body)
        with self.assertRaisesRegex(ValueError, 'inactive'):
            cb.measure(*fixture(2000, 0.))

    def test_inconsistent_velocity_and_lost_support(self):
        args = fixture(4000)
        data = args[0]
        data['extra_v'][3200, 14] += .2
        with self.assertRaisesRegex(ValueError, 'simulated velocity'):
            cb.measure(*args)
        data['extra_v'][3200, 14] -= .2
        data['wrench'][3304, 0, 2] = 0.
        with self.assertRaisesRegex(ValueError, 'unloading'):
            cb.measure(*args)

    def test_frozen_shoulder_rejected_even_when_arm_reference_matches(self):
        args = fixture(2000)
        data = args[0]
        data['q'][:, 22:25] = 0.
        data['arm_ref'][:, :3] = .0001
        data['extra_v'][:, 14:17] = 0.
        with self.assertRaisesRegex(ValueError, 'frozen knee or shoulder'):
            cb.measure(*args)

    def test_fourth_grasp_lost(self):
        args = fixture(4000)
        args[0]['fn'][cb.TIME >= 12., 4] = 0.
        with self.assertRaisesRegex(ValueError, 'four measured handoffs'):
            cb.measure(*args)

    def test_round_trip_without_private_files(self):
        key = 'test_willow'
        report = dict(case=key, baseline=cb.BASE, passed=True, pairs=[], config={})
        reports = {key + '_willow': report}
        packet, playback = MagicMock(), io.BytesIO()
        files = {key + '_body.npz': packet}
        for case, hz in zip((key, key + 'Half'), cb.HZ, strict=True):
            data, _, gains, body = fixture(hz)
            report['config'] = dict(zip(cb.PARAMS, gains))
            config = dict(report['config'], dt=1/hz)
            blob, q = dump(data, hz, config)
            digest = hashlib.sha256(blob).hexdigest()
            report['pairs'].append(dict(dt_ms=1000/hz, after=dict(sha256=digest)))
            audit = dict(time_s=32., dt=1/hz, checked_steps=body['servo_steps'], whole_body=body, overlaps_s=OVERLAPS,
                         config=config, sha256=digest,
                         gates=dict(support=True, equilibrium=True, coupled=True, policy=True))
            audit['pass'] = True
            reports[case + '_audit'] = audit
            files[case + '.npz'] = MagicMock()
            files[case + '.npz'].open.return_value = io.BytesIO(blob)
            if case == key:
                np.savez(playback, body_q=q[:-1:20].astype('f'))
        def resolve(name):
            return io.BytesIO(playback.getvalue()) if name.endswith('_playback.npz') else files[name]
        with patch.object(cb, 'ROOT') as root, patch.object(cb, 'read', reports.__getitem__):
            root.__truediv__.side_effect = resolve
            packet.with_suffix.return_value.write_text.side_effect = lambda text: reports.update(test_willow_body=json.loads(text))
            certified = cb.check(key, write=True)
            packet.read_bytes.return_value = packet.write_bytes.call_args.args[0]
            del files[key + '.npz'], files[key + 'Half.npz']
            self.assertEqual(cb.check(key), certified)
            reports[key + 'Half_audit']['sha256'] = 'f' * 64
            with self.assertRaisesRegex(ValueError, 'body and hand'):
                cb.check(key)


if __name__ == '__main__':
    unittest.main()
