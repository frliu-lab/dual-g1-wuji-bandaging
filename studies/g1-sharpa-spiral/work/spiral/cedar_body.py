"""Replay winding posture, velocity and double support at 500 Hz for both servo rates."""
import hashlib
import io
import json
import sys

import numpy as np

import maple_body as prior
from cedar_evidence import BASE, HZ, REFERENCES, ROOT, read, require
from cedar_posture import posture
from maple_body import Q, RATE, TIME, V, verify_audit

PARAMS = (*prior.PARAMS, 'body_flow', 'body_balance')
# Preserve Maple's q and v layout. Together v and extra_v cover all 35
# non-finger velocities: floating base, both legs, waist, right and left arms.
EXTRA = np.r_[4:18, 50:57, 21:28]
SHAPES = dict(prior.SHAPES, extra_v=(len(TIME), len(EXTRA)), fn=(len(TIME), 6))
WINDING = slice(round(5.6 * RATE), round(13.56 * RATE) + 1)
PHASES = (5.6, 7.6, 9.6, 11.6, 13.56)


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


def degrees(a):
    return np.rad2deg(a).round(7).tolist()


def smooth(v):
    """Angular rates from sampled velocities, with no resampling or filtering."""
    a = np.diff(v, axis=0) * RATE
    jerk = np.diff(a, axis=0) * RATE
    return dict(peak_rad_s=round(float(abs(v).max()), 7),
                peak_rad_s2=round(float(abs(a).max()), 6),
                rms_rad_s2=round(float(np.mean(a*a)**.5), 6),
                rms_rad_s3=round(float(np.mean(jerk*jerk)**.5), 5))


def continuity(data, hz, pose, ref_speed, body):
    """Check measured velocity against both the servo target and actual motion."""
    v, extra = data['v'], data['extra_v']
    joints = np.column_stack((extra[:, 2:14], v[:, 4:], extra[:, 14:]))
    # Semi-implicit Euler uses the *updated* velocity on every native step.
    # For constant acceleration the integral over a 2 ms interval has the
    # weights below. Bound the defect when the native acceleration varies.
    alpha = .5 + .5 * RATE / hz
    def defect(q, speed):
        return abs(np.diff(q, axis=0) * RATE - (1-alpha)*speed[:-1] - alpha*speed[1:]).max(axis=0)
    motion = defect(pose, v)
    joint = defect(data['q'][:, 7:], joints)
    require(motion[:3].max() < .001 and motion[3:].max() < .005 and joint.max() < .035,
            'pose and simulated velocity disagree')
    require(abs(joints).max() <= body['max_joint_speed_rad_s'] + 1.e-7
            and abs(np.diff(joints, axis=0)).max()*RATE <= body['max_joint_accel_rad_s2'] + 1.e-5,
            'joint velocity discontinuity')
    require(abs(extra[:, :2]).max() < .015 and abs(np.diff(v, axis=0)).max()*RATE < 8.,
            'uncommanded base tilt or posture velocity discontinuity')
    speed_err = abs(v - ref_speed).max(axis=0)
    require(speed_err[:3].max() < .0015 and speed_err[3:].max() < .015, 'posture speed tracking')
    return dict(max_translation_defect_mm_s=round(float(motion[:3].max())*1000, 7),
                max_posture_defect_rad_s=round(float(motion[3:].max()), 9),
                max_joint_defect_rad_s=round(float(joint.max()), 8),
                max_translation_speed_error_mm_s=round(float(speed_err[:3].max())*1000, 7),
                max_angular_speed_error_deg_s=degrees(speed_err[3:].max()))


def handoffs(data):
    """Locate actual six-pad overlap with the same thresholds as wbc_check.metrics."""
    force = data['fn']
    require(force.min() >= 0., 'negative contact force')
    active = force.min(axis=1) > .8
    edges = np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2)
    transfers = []
    for i, j in edges:
        if j-i <= 4:
            continue
        start, end = float(TIME[i]), float(TIME[j-1])
        duration = round(1000*(end-start))
        require(PHASES[0] <= start < end <= PHASES[-1] and duration > 80, 'short or mistimed handoff')
        shoulders = data['extra_v'][i:j, 14:].reshape(-1, 2, 7)[:, :, :3]
        transfers.append(dict(overlap_s=[start, end], duration_ms=duration,
                              min_pad_N=float(force[i:j].min()),
                              min_foot_N_LR=data['wrench'][i:j, :, 2].min(axis=0).round(6).tolist(),
                              min_combined_roll_waist_speed_deg_s=degrees(np.linalg.norm(data['v'][i:j, 3:], axis=1).min()),
                              shoulder_peak_deg_s_RL=degrees(abs(shoulders).max(axis=(0, 2)))))
    require(len(transfers) == 4, 'need four measured handoffs')
    return transfers


def winding(data, pose, target, ref_speed, arm):
    """All contact windows must include real motion, including velocity reversals."""
    q = data['q'][WINDING]
    p, reference_pose = pose[WINDING], target[WINDING]
    vel = data['v'][WINDING, 3:]
    speed = np.linalg.norm(vel, axis=1)
    commanded = np.linalg.norm(ref_speed[WINDING, 3:], axis=1)
    require(np.all(speed > .60 * commanded) and commanded.min() > 0.,
            'interrupted torso movement during winding')
    require(np.all(abs(p - reference_pose).max(axis=0) < .20 * np.ptp(reference_pose, axis=0)),
            'incomplete winding posture')
    shoulder = np.r_[22:25, 29:32]
    shoulder_v = data['extra_v'][WINDING][:, np.r_[14:17, 21:24]]
    knees = np.ptp(q[:, [10, 16]], axis=0)
    shoulders = np.ptp(q[:, shoulder], axis=0).reshape(2, 3)
    require(knees.min() > .002 and shoulders.max(axis=1).min() > .1,
            'frozen knee or shoulder during winding')
    normal = data['wrench'][WINDING, :, 2]
    phases = []
    for start, end in zip(PHASES[:-1], PHASES[1:], strict=True):
        span = slice(round(start*RATE), round(end*RATE)+1)
        actual = pose[span, 3:]
        expected = target[span, 3:]
        travel = np.ptp(actual, axis=0)
        require(np.all(travel > .70 * np.ptp(expected, axis=0)), 'missing winding phase')
        phases.append(dict(start_s=start, end_s=end, roll_range_deg=degrees(travel[0]),
                           waist_range_deg=degrees(travel[1:]),
                           min_normal_N_LR=data['wrench'][span, :, 2].min(axis=0).round(6).tolist()))
    return dict(start_s=PHASES[0], end_s=PHASES[-1], samples=len(q), phases=phases,
                handoffs=handoffs(data),
                min_combined_roll_waist_speed_deg_s=degrees(speed.min()),
                pelvis_xyz_range_mm=(1000*np.ptp(p[:, :3], axis=0)).round(6).tolist(),
                pelvis_roll_range_deg=degrees(np.ptp(p[:, 3])),
                waist_yaw_roll_pitch_range_deg=degrees(np.ptp(p[:, 4:], axis=0)),
                knee_range_deg_LR=degrees(knees), shoulder_range_deg_RL=degrees(shoulders),
                max_arm_error_rad_RL=arm[WINDING].reshape(len(q), 2, 7).max(axis=(0, 2)).tolist(),
                min_normal_N_LR=normal.min(axis=0).round(6).tolist(),
                max_normal_N_LR=normal.max(axis=0).round(6).tolist(),
                roll_waist=smooth(vel), shoulder_R=smooth(shoulder_v[:, :3]),
                shoulder_L=smooth(shoulder_v[:, 3:]))


def measure(data, hz, gains, body):
    """Check command timing and actual motion independently on every saved frame."""
    require(hz in HZ and len(gains) == 6 and 0. <= gains[5] <= 1. and 0 < gains[0] <= 1.3 and 0 < gains[1] <= 1.3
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
    return dict(continuity=velocity, winding=wrap,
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
    report = read(key + '_cedar')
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
