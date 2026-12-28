"""Replay trunk and joint motion through winding and scissors pickup at 500 Hz."""
import hashlib
import io
import json
import sys

import numpy as np

import cedar_body as prior
from willow_evidence import BASE, HZ, REFERENCES, ROOT, read, require
from willow_posture import posture
from cedar_body import (EXTRA, Q, RATE, SHAPES, TIME, V, continuity, degrees,
                        smooth, verify_audit, winding)

PARAMS = (*prior.PARAMS, 'body_bridge', 'body_dip')
BRIDGE = (15.8, 20.5)
WINDOW_STEPS = round(.3 * RATE)


def extract(case, hz, config, digest):
    """Keep the full state tied to the same private dump as the contact results."""
    path = ROOT / (case + '.npz')
    with path.open('rb') as stream:
        require(hashlib.file_digest(stream, 'sha256').hexdigest() == digest, 'body source hash')
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as z:
            warm = round(.12 * hz)
            require(float(z['dt']) == 1 / hz and int(z['body_steps']) == warm + 32 * hz + 1
                    and np.allclose(z['t'] + 5.6, TIME, rtol=0., atol=1.e-12)
                    and all(float(z[k]) == config[k] for k in PARAMS), 'body source clock or gains')
            wrench = z['body_wrench']
            require(np.array_equal(wrench, z['sole_trace'][warm::hz // RATE]), 'foot sample clock')
            v = z['body_v']
            data = dict(q=z['body_q'][:, Q], stance=z['stance_q'][Q], arm_ref=z['arm_ref'], fn=z['fn'],
                        wrench=wrench, v=v[:, V], extra_v=v[:, EXTRA], desired=z['body_desired'][:, V])
    return {case + '_' + k: a for k, a in dict(data, sha256=digest).items()}


def reference(hz, gains):
    """Recreate the servo feedforward using native neighbours, not 2 ms differences."""
    j = round(.12 * hz) + np.arange(len(TIME)) * (hz // RATE)
    dt = 1 / hz
    prev, target, after = (posture((j + offset) * dt - .12, *gains) for offset in (-1, 0, 1))
    speed = (target - prev) / dt
    accel = ((after - target) / dt - speed) / dt
    return target, speed, accel + 1.85 * 65 * speed + 65**2 * target


def bridge(data, pose, target, ref_speed):
    """Measure the reach for the shears after the winding motion has ended."""
    start, end = BRIDGE
    span = slice(round(start * RATE), round(end * RATE) + 1)
    actual, plan = pose[span, 3:], target[span, 3:]
    v, expected = data['v'][span, 3:], ref_speed[span, 3:]
    travel, requested = np.ptp(actual, axis=0), np.ptp(plan, axis=0)
    active = requested > 1.e-5
    require(active[0] and np.all(travel[active] > .7 * requested[active]),
            'missing shears posture')
    knees = np.ptp(data['q'][span][:, [10, 16]], axis=0)
    knee_rate = data['extra_v'][span][:, [5, 11]]
    require(knees.min() > .1 * requested[0] and abs(knee_rate).max(axis=0).min() > .1 * requested[0] / (end - start),
            'frozen knee during shears reach')

    # A smooth reversal passes through zero speed. Test travelled angle
    # over every 300 ms window instead of requiring speed at the turning
    # point. Require agreement from both positions and recorded velocities.
    def lengths(increments):
        total = np.r_[0., increments.cumsum()]
        return total[WINDOW_STEPS:] - total[:-WINDOW_STEPS]
    def integrated_speed(velocity):
        speed = np.linalg.norm(velocity, axis=1)
        return lengths(.5 * (speed[1:] + speed[:-1])) / RATE
    position_path = lengths(np.linalg.norm(np.diff(actual, axis=0), axis=1))
    target_path = lengths(np.linalg.norm(np.diff(plan, axis=0), axis=1))
    velocity_path = integrated_speed(v)
    target_velocity_path = integrated_speed(expected)
    require(target_path.min() > 0. and target_velocity_path.min() > 0.
            and np.all(position_path > .70 * target_path) and np.all(velocity_path > .70 * target_velocity_path),
            'interrupted shears reach')
    velocity_error = np.linalg.norm(v - expected, axis=1)
    require(velocity_error.max() < .15 * np.linalg.norm(expected, axis=1).max(),
            'shears velocity tracking')
    normal = data['wrench'][span, :, 2]
    return dict(start_s=start, end_s=end, samples=len(v),
                window_ms=round(WINDOW_STEPS * 1000 / RATE), windows=len(position_path),
                min_window_travel_deg=degrees(position_path.min()),
                min_window_integrated_speed_deg=degrees(velocity_path.min()),
                peak_tracking_error_deg_s=degrees(velocity_error.max()),
                pelvis_roll_range_deg=degrees(travel[0]),
                waist_yaw_roll_pitch_range_deg=degrees(travel[1:]),
                knee_range_deg_LR=degrees(knees),
                min_normal_N_LR=normal.min(axis=0).round(6).tolist(),
                max_normal_N_LR=normal.max(axis=0).round(6).tolist(),
                roll_waist=smooth(v), knees=smooth(knee_rate))


def measure(data, hz, gains, body):
    """Check command timing and actual motion independently on every saved frame."""
    require(hz in HZ and len(gains) == len(PARAMS) and 0. <= gains[5] <= 1. and 0 < gains[6] <= 1.3
            and 0. <= gains[7] <= 1.3 and 0 < gains[0] <= 1.3 and 0 < gains[1] <= 1.3
            and gains[2] == gains[3] == 0. and 0 < gains[4] <= 1.3, 'inactive or invalid body command')
    for k, shape in SHAPES.items():
        a = data[k]
        require(a.shape == shape and a.dtype == np.float64 and np.isfinite(a).all(),
                'invalid body samples ' + k)
    q, stance = data['q'], data['stance']
    require(np.array_equal(stance[3:7], [1., 0., 0., 0.])
            and np.max(abs(np.linalg.norm(q[:, 3:7], axis=1) - 1)) < 1.e-7
            and np.all(q[:, 3] > 0), 'pelvis quaternion')
    # For the neutral initial orientation, the negative rotation vector is
    # exactly the root angular position error used in mj_differentiatePos.
    xyz = q[:, 4:7]
    norm = np.linalg.norm(xyz, axis=1)
    scale = np.divide(2 * np.arctan2(norm, q[:, 3]), norm, out=np.full_like(norm, 2.), where=norm > 0)
    rot = xyz * scale[:, None]
    diff = q - stance
    actual = np.column_stack((diff[:, :3], rot[:, 0], diff[:, 19:22]))
    target, ref_speed, ff = reference(hz, gains)
    residual = data['desired'] + 1.85 * 65 * data['v'] + 65**2 * actual - ff
    require(abs(residual).max() < 1.e-6, 'WBC posture command mismatch')
    err = abs(actual - target)
    require(err[:, :3].max() < .0005 and np.rad2deg(err[:, 3:].max()) < .2
            and np.rad2deg(abs(rot[:, 1:]).max()) < .2, 'body tracking error')
    # A neutral base or frozen knees cannot pass by replaying the reference alone.
    for start, end, col in [(21., 25.4, 3), (25.42, 30.78, 6)]:
        span = (TIME >= start) & (TIME <= end)
        require(err[span, col].max() < .25 * abs(target[span, col]).max(), 'missing posture phase')
    knees = np.ptp(q[:, [10, 16]], axis=0)
    require(knees.min() > .001 * gains[0] and abs(np.diff(q[:, 7:], axis=0)).max() * RATE < 8.01,
            'missing knee motion or discontinuous joints')
    arm = abs(q[:, 22:] - data['arm_ref'])
    require(arm.max() == body['max_arm_tracking_error_rad'] and arm.max() < .01
            and arm.max(axis=0).min() > 0. and np.ptp(q[:, 22:], axis=0).reshape(2, 7).max(1).min() > .1,
            'arm tracking audit')
    require(abs(diff[:, :3]).max() * 1000 <= body['max_base_translation_mm'] + 1.e-8,
            'base excursion exceeds native audit')
    checks = body['foot_checks']
    require(checks['pass'] is True and checks['samples'] == len(q)
            and all(checks['gates'].values()), 'stance audit')
    normal = data['wrench'][:, :, 2]
    require(normal.min() > 0 and (np.linalg.norm(data['wrench'][:, :, :2], axis=2)
                                 <= .8 * normal).all(), 'foot unloading or friction')
    feet = {}
    for i, (side, foot) in enumerate(zip(('left', 'right'), checks['feet'], strict=True)):
        load = normal[:, i]
        require(foot['side'] == side and foot['feasible'] is True
                and load.min() == foot['min_vertical_N'] and load.max() == foot['max_vertical_N']
                and 0 < foot['all_steps_min_N'] <= load.min() and foot['max_sole_drift_mm'] < .5
                and foot['all_steps_min_margin_mm'] >= 1. and 0 <= foot['all_steps_required_mu'] < .8,
                side + ' support audit')
        share = load / normal.sum(axis=1)
        feet[side] = dict(sampled_N=[float(load.min()), float(load.max())],
                          share_pct=[round(100 * float(x), 5) for x in (share.min(), share.max())],
                          native_min_N=foot['all_steps_min_N'], native_margin_mm=foot['all_steps_min_margin_mm'],
                          native_required_mu=foot['all_steps_required_mu'], drift_mm=foot['max_sole_drift_mm'])

    velocity = continuity(data, hz, actual, ref_speed, body)
    wrap = winding(data, actual, target, ref_speed, arm)
    return dict(continuity=velocity, winding=wrap, bridge=bridge(data, actual, target, ref_speed),
                pelvis_xyz_range_mm=(1000 * np.ptp(q[:, :3], axis=0)).round(7).tolist(),
                pelvis_roll_range_deg=degrees(np.ptp(rot[:, 0])),
                wrapping_roll_range_deg=degrees(np.ptp(rot[(TIME >= 5.75) & (TIME <= 13.67), 0])),
                waist_yaw_roll_pitch_range_deg=degrees(np.ptp(q[:, 19:22], axis=0)),
                knee_range_deg_LR=degrees(knees), arm_range_deg_RL=degrees(np.ptp(q[:, 22:], axis=0).reshape(2, 7)),
                max_xyz_error_mm=round(1000 * float(err[:, :3].max()), 8),
                max_angle_error_deg=degrees(err[:, 3:].max()),
                max_arm_error_rad_RL=arm.reshape(len(q), 2, 7).max(axis=(0, 2)).tolist(),
                feet=feet, torque_fraction=body['max_body_torque_fraction'], policy_hz=body['policy_hz'],
                servo_steps=body['servo_steps'])


def check(key, write=False):
    report = read(key + '_willow')
    require(key not in REFERENCES and report['case'] == key and report['baseline'] == BASE
            and report['passed'] is True, 'paired hand trial')
    config = report['config']
    gains = tuple(config.get(k, 0.) for k in PARAMS)
    path = ROOT / (key + '_body.npz')
    raw = {}
    cases = []
    for case, hz, pair in zip((key, key + 'Half'), HZ, report['pairs'], strict=True):
        audit = read(case + '_audit')
        verify_audit(audit, hz)
        digest = audit['sha256']
        require(pair['dt_ms'] == 1000 / hz and pair['after']['sha256'] == digest
                and audit['config']['dt'] == 1 / hz
                and tuple(audit['config'].get(k,0.) for k in PARAMS) == gains, 'body and hand run mismatch')
        cases.append((case, hz, digest, audit))
        if write:
            raw.update(extract(case, hz, audit['config'], digest))
    if write:
        buf = io.BytesIO()
        np.savez_compressed(buf, **raw)
        packet = buf.getvalue()
    else:
        packet = path.read_bytes()
    require(len(packet) < 30_000_000, 'oversized body archive')
    result = dict(case=key, sample_hz=RATE, samples=len(TIME), duration_s=32,
                  gains=dict(zip(PARAMS, gains)), sha256=hashlib.sha256(packet).hexdigest(), pairs=[])
    with np.load(io.BytesIO(packet), allow_pickle=False) as z:
        for case, hz, digest, audit in cases:
            require(z[case + '_sha256'].item() == digest, 'body trace hash')
            data = {k: z[case + '_' + k] for k in SHAPES}
            stats = measure(data, hz, gains, audit['whole_body'])
            require([x['overlap_s'] for x in stats['winding']['handoffs']] == audit['overlaps_s'],
                    'hand and body time alignment')
            if case == key:
                with np.load(ROOT / (key + '_playback.npz'), allow_pickle=False) as video:
                    require(np.array_equal(video['body_q'][:, Q], data['q'][:-1:20].astype('f')),
                            'playback body pose mismatch')
            result['pairs'].append(dict(case=case, dt_ms=1000 / hz, sha256=digest, **stats))
    result['passed'] = True
    if write:
        text = json.dumps(result, indent=2, allow_nan=False) + '\n'
        path.write_bytes(packet)
        path.with_suffix('.json').write_text(text)
    require(read(key + '_body') == result, 'body archive mismatch')
    return result


if __name__ == '__main__':
    check(sys.argv[1])
