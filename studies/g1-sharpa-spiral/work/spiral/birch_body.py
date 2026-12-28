"""Check double support and continuous motion through set-down and recovery."""
import hashlib
import io
import json
import sys

import numpy as np

import willow_body as prior
from birch_evidence import BASE, HZ, REFERENCES, ROOT, read, require
from birch_posture import posture
from cedar_body import (EXTRA, Q, RATE, SHAPES, TIME, V, continuity, degrees,
                        smooth, verify_audit, winding)

PARAMS = (*prior.PARAMS, 'body_follow', 'body_pickup')
FOLLOW = (20.5, 31.5)
SETDOWN = (22.9, 23.45)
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
                    and all(float(z[k]) == config[k] for k in PARAMS[:-1])
                    and float(z.get('body_pickup', 0.)) == config.get('body_pickup', 0.),
                    'body source clock or gains')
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


def rotation(data):
    """Pelvis rotation vector from the integrated unit quaternion."""
    q = data['q']
    xyz = q[:, 4:7]
    norm = np.linalg.norm(xyz, axis=1)
    scale = np.divide(2 * np.arctan2(norm, q[:, 3]), norm, out=np.full_like(norm, 2.), where=norm > 0)
    return xyz * scale[:, None]


def span(start, end):
    return slice(round(start*RATE), round(end*RATE)+1)


def paths(angles, velocity):
    """Position arc length and trapezoidal speed integral per 300 ms window."""
    def window(values):
        total = np.r_[0., np.cumsum(values)]
        return total[WINDOW_STEPS:]-total[:-WINDOW_STEPS]
    speed = np.linalg.norm(velocity, axis=1)
    arc = window(np.linalg.norm(np.diff(angles, axis=0), axis=1))
    return arc, window(.5*(speed[:-1]+speed[1:])/RATE)


def motion(data, actual, interval):
    """Summarize the same measured interval for the candidate and wlc3."""
    ix = span(*interval)
    trunk = actual[ix, 3:]
    v = data['v'][ix, 3:]
    knees = data['q'][ix][:, [10, 16]]
    knee_rate = data['extra_v'][ix][:, [5, 11]]
    pos, vel = paths(trunk, v)
    return dict(start_s=interval[0], end_s=interval[1], samples=len(v),
                windows=len(pos), window_ms=round(1000*WINDOW_STEPS/RATE),
                min_window_travel_deg=degrees(pos.min()),
                min_window_integrated_speed_deg=degrees(vel.min()),
                pelvis_roll_range_deg=degrees(np.ptp(trunk[:, 0])),
                waist_yaw_roll_pitch_range_deg=degrees(np.ptp(trunk[:, 1:], axis=0)),
                knee_range_deg_LR=degrees(np.ptp(knees, axis=0)),
                min_normal_N_LR=data['wrench'][ix, :, 2].min(axis=0).round(6).tolist(),
                roll_waist=smooth(v), knees=smooth(knee_rate))


def follow(data, actual, target, ref_speed, pickup=0.):
    """Reject a frozen trunk, a missing knee response or a delayed return."""
    result = motion(data, actual, FOLLOW)
    result['setdown'] = motion(data, actual, SETDOWN)
    # Recheck the complete segment as one trace, including transitions
    # between the independent winding, shears and recovery checks.
    start = 0. if pickup else 5.6
    if pickup:
        lead = result['pickup'] = motion(data, actual, (0., 5.6))
        # Require actual body movement while the left hand takes the load.
        reach = span(0., 4.55)
        roll = actual[reach, 3]
        knees = np.ptp(data['q'][reach][:, [10, 16]], axis=0)
        require(roll.max() > .8*target[reach, 3].max() and roll.min() < .8*target[reach, 3].min()
                and knees.min() > .12*np.ptp(roll), 'missing first pickup')
        lead['counterroll_range_deg'] = degrees(np.ptp(roll))
    ix = span(start, FOLLOW[1])
    pos, vel = paths(actual[ix, 3:], data['v'][ix, 3:])
    plan, commanded = paths(target[ix, 3:], ref_speed[ix, 3:])
    require(min(plan.min(), commanded.min()) > 0.
            and np.all(pos > .7*plan) and np.all(vel > .7*commanded),
            'interrupted winding-to-recovery motion')
    result['continuous'] = dict(start_s=start, end_s=FOLLOW[1], windows=len(pos),
                                min_window_travel_deg=degrees(pos.min()),
                                min_window_integrated_speed_deg=degrees(vel.min()))
    # A single frame near the top of a weight shift can have zero
    # velocity. Require real excursions around each reversal instead.
    for interval, col in [(SETDOWN, 6), ((30.78, 31.5), 3)]:
        phase = span(*interval)
        travel = np.ptp(actual[phase, col])
        expected = np.ptp(target[phase, col])
        knee = np.ptp(data['q'][phase][:, [10, 16]], axis=0)
        require(expected > 0. and travel > .7*expected
                and min(knee) > .025*expected, 'missing knee or torso follow-through')
    finish = span(31.90, 32.)
    require(np.max(abs(actual[finish])) < 1.e-4 and np.max(abs(data['v'][finish])) < 1.e-3,
            'unfinished posture recovery')
    return result


def baseline_motion():
    """Verify the archive and use the same joint order and sampling for both runs."""
    report = prior.check(BASE)
    packet = (ROOT / (BASE + '_body.npz')).read_bytes()
    require(hashlib.sha256(packet).hexdigest() == report['sha256'], 'baseline body archive hash')
    result = []
    with np.load(io.BytesIO(packet), allow_pickle=False) as z:
        for name in (BASE, BASE+'Half'):
            data = {k: z[name+'_'+k] for k in SHAPES}
            diff = data['q']-data['stance']
            actual = np.column_stack((diff[:, :3], rotation(data)[:, 0], diff[:, 19:22]))
            result.append(dict(case=name, sha256=z[name+'_sha256'].item(),
                               setdown=motion(data, actual, SETDOWN), **motion(data, actual, FOLLOW)))
    return result


def compare(after, before):
    require(after['windows'] == before['windows'] and
            after['min_window_travel_deg'] > before['min_window_travel_deg'] and
            after['min_window_integrated_speed_deg'] > before['min_window_integrated_speed_deg'],
            'no measurable progress through set-down pause')
    for field in ('peak_rad_s2', 'rms_rad_s3'):
        require(0. < after['roll_waist'][field] < before['roll_waist'][field],
                'post-cut trunk acceleration or jerk did not decrease')


def measure(data, hz, gains, body):
    """Check command timing and actual motion independently on every saved frame."""
    require(hz in HZ and len(gains) == len(PARAMS) and 0. <= gains[5] <= 1. and 0 < gains[6] <= 1.3
            and 0 < gains[7] <= 1.3 and 0 < gains[8] <= 1.3 and 0. <= gains[9] <= 1.3
            and 0 < gains[0] <= 1.3 and 0 < gains[1] <= 1.3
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
    rot = rotation(data)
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
    return dict(continuity=velocity, winding=wrap, bridge=prior.bridge(data, actual, target, ref_speed),
                follow=follow(data, actual, target, ref_speed, gains[-1]),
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
    report = read(key + '_birch')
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
        for (case, hz, digest, audit), before, pair in zip(cases, baseline_motion(), report['pairs'], strict=True):
            require(before['sha256'] == pair['before']['sha256'], 'different body comparison source')
            require(z[case + '_sha256'].item() == digest, 'body trace hash')
            data = {k: z[case + '_' + k] for k in SHAPES}
            stats = measure(data, hz, gains, audit['whole_body'])
            compare(stats['follow'], before)
            stats['before_follow'] = before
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
