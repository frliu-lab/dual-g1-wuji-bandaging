"""Read-only Sharpa motion diagnostics from full 500 Hz coupled logs.

    python -B work/spiral/silk_stats.py mesh4v1 mesh4v1Half

All timestamps are elapsed video seconds. Filtered traces are diagnostic
copies. The actual state, rendered motion and physical gates stay untouched.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt
from scene import build, mj, out


ROOT = out / 'feed'
HZ = 500
SIDES = ('right', 'left')
DIGITS = ('thumb', 'index', 'middle', 'ring', 'pinky')
FLEX = [[5, 7, 8], [9, 11, 12], [13, 15, 16], [18, 20, 21]]
PHASES = (
    ('pickup', 0., 3.6), ('leader', 3.6, 5.6), ('wind', 5.6, 13.56),
    ('reach_tool', 13.56, 17.16), ('carry_cut', 17.16, 21.),
    ('return', 21., 24.84), ('approach_tip', 24.84, 26.6),
    ('press', 26.6, 28.2), ('withdraw', 28.2, 32.),
)


def runs(active):
    return np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2)


def kinematics(model, q, body):
    """Read positions via FK only. Compute pad centers in world and palm frames."""
    hands = np.stack([q[:, 7:29], q[:, 36:58]], axis=1)
    names = [[model.joint(i).name for i in range(model.njnt)
              if model.joint(i).name.startswith(tuple(f'{side}_{d}_' for d in DIGITS))]
             for side in SIDES]
    addr = [[int(model.joint(name).qposadr[0]) for name in hand] for hand in names]
    np.testing.assert_allclose(hands, body[:, addr], rtol=0, atol=1e-10)
    for side, labels in zip(SIDES, names):
        expected = [f'{side}_{d}_{j}' for d in DIGITS[1:] for j in ('MCP_FE', 'PIP', 'DIP')]
        if np.array(labels)[FLEX].ravel().tolist() != expected:
            raise ValueError('Unexpected finger order')
    palm = [model.body(f'{side}_hand_C_MC').id for side in SIDES]
    pads = [model.geom(f'{side}_{d}_elastomer').id for side in SIDES for d in DIGITS]
    ids, offset = model.geom_bodyid[pads], model.geom_pos[pads]
    center = np.empty((len(q), 2, 3))
    rot = np.empty((len(q), 2, 3, 3))
    xyz = np.empty((len(q), 10, 3))
    data = mj.MjData(model)
    for k, row in enumerate(body):
        data.qpos[:] = row
        mj.mj_kinematics(model, data)
        center[k] = data.xpos[palm]
        rot[k] = data.xmat[palm].reshape(2, 3, 3)
        xyz[k] = data.xpos[ids] + np.einsum('ijk,ik->ij', data.xmat[ids].reshape(10, 3, 3), offset)
    xyz = xyz.reshape(len(q), 2, 5, 3)
    local = np.einsum('nsdi,nsij->nsdj', xyz - center[:, :, None], rot)
    return hands, names, xyz, local, center, rot


def peak(a, t, labels=None):
    i, j = np.unravel_index(np.abs(a).argmax(), a.shape)
    event = dict(max=float(abs(a[i, j])), t_s=round(float(t[i]), 5))
    if labels is not None:
        event['at'] = labels[j]
    return event


def derivative_stats(q, rate, start, end, labels):
    result = {}
    for n, name in enumerate(('speed_rad_s', 'accel_rad_s2', 'jerk_rad_s3'), 1):
        # Assign each finite difference to the center of its time stencil.
        # Take differences on the full timeline to retain boundary transients.
        t = (np.arange(len(q)-n) + n/2) / rate
        idx = (t >= start) & (t < end)
        if not idx.any():
            continue
        x = np.diff(q, n, axis=0)[idx] * rate**n
        result[name] = dict(rms=float(np.mean(x*x)**.5),
                            p99=float(np.quantile(np.abs(x), .99)), **peak(x, t[idx], labels))
    return result


def visible_rhythm(q25, start, end):
    v = np.rad2deg(np.diff(q25, axis=0)) * 25.
    t = (np.arange(len(v)) + .5)/25
    use = (t >= start) & (t < end)
    speed = np.max(abs(v), axis=1)
    bursts = find_peaks(speed, prominence=10., distance=5)[0]
    bursts = bursts[use[bursts]]
    quiet = speed[use] < 1.
    lengths = runs(quiet)
    # Use the four non-opposable digits. Thumb opposition is a different axis.
    flex = v[use][:, FLEX].mean(2)
    closing, opening = (flex > 5.).sum(1), (flex < -5.).sum(1)
    moving = (closing + opening) > 0
    sync = (closing == 4) | (opening == 4)
    # A one-frame reversal can be conspicuous even at modest joint speeds.
    # Ignore small reversals from contact vibration and slow holds.
    turn = ((flex[:-1]*flex[1:] < 0) & (np.abs(flex[:-1]) > 5) & (np.abs(flex[1:]) > 5))
    together = (closing + opening) >= 2
    pair = flex[:, 2:]
    strong = (np.max(np.abs(pair), axis=1) > 5)
    energy = np.prod(np.linalg.norm(pair[strong], axis=0))
    couple = float(pair[strong, 0] @ pair[strong, 1] / energy) if energy > 1e-9 else None
    return dict(frames=int(use.sum()), quiet_s=float(quiet.sum()/25),
                longest_quiet_s=float(np.diff(lengths, axis=1).max(initial=0)/25),
                speed_bursts_s=t[bursts].round(3).tolist(),
                active_curl_s=float(moving.sum()/25),
                two_or_more_active_s=float(together.sum()/25),
                fast_reversals_by_finger=dict(zip(DIGITS[1:], turn.sum(0).tolist())),
                active_ring_pinky_cosine=couple,
                four_closing_s=float((closing == 4).sum()/25),
                four_opening_s=float((opening == 4).sum()/25),
                opposing_curl_s=float(((closing > 0) & (opening > 0)).sum()/25),
                four_same_direction_active_fraction=float(sync.sum()/moving.sum()) if moving.any() else None)


def jumps(q, labels, xyz, local, center, rot, stride, start, end):
    t = (np.arange(0, len(q)-stride, stride) + stride/2)/HZ
    use = (t >= start) & (t < end)
    t = t[use]
    def delta(x):
        return np.diff(x[::stride], axis=0)[use]
    def displacement(x, names=None):
        mm = np.linalg.norm(delta(x), axis=-1)*1000.
        return peak(mm.reshape(len(t), -1), t, names)
    # Frobenius inner product equals the trace of the relative rotation.
    r = rot[::stride]
    trace = np.einsum('ijk,ijk->i', r[:-1], r[1:])[use]
    angle = np.rad2deg(np.arccos(np.clip((trace-1)*.5, -1., 1.)))
    # Remove constant-speed motion with the central linear prediction error.
    ts = np.arange(stride, len(q)-stride, stride)/HZ
    inside = (ts >= start) & (ts < end)
    err = -.5 * np.diff(q[::stride], 2, axis=0)[inside]
    return dict(joint_deg=peak(np.rad2deg(delta(q)), t, labels),
                joint_midpoint_error_deg=peak(np.rad2deg(err), ts[inside], labels),
                pad_world_mm=displacement(xyz, DIGITS), pad_palm_mm=displacement(local, DIGITS),
                palm_world_mm=displacement(center), palm_rotation_deg=peak(angle[:, None], t))


def analyze(key, model):
    if not key or Path(key).name != key or key in ('.', '..'):
        raise ValueError('Use a feed case key')
    path = ROOT / (key + '.npz')
    with np.load(path, allow_pickle=False) as z:
        if 'offline_replay' in z and bool(z['offline_replay']):
            raise ValueError('Expected a coupled trajectory')
        t, q, body, fn = (z[k] for k in ('t', 'q', 'body_q', 'fn'))
        dt = float(z['dt'])
    np.testing.assert_allclose(t, np.arange(16001)/HZ-5.6, rtol=0, atol=1e-9)
    if q.shape != (16001, 58) or body.shape != (16001, model.nq) or fn.shape != (16001, 6):
        raise ValueError('Expected all 32 s of finger, body and pad logs')
    if not all(np.isfinite(x).all() for x in (q, body, fn)):
        raise ValueError('Nonfinite log')
    hands, labels, xyz, local, center, rot = kinematics(model, q, body)
    smooth = sosfiltfilt(butter(4, 10., fs=HZ, output='sos'), hands, axis=0)
    phases = [('all', 0., 32.), *PHASES]
    transfers = [(i/HZ, j/HZ) for i, j in runs(fn.min(1) > .8) if j-i >= 5]
    for n, (a, b) in enumerate(transfers, 1):
        phases.append((f'transfer_{n}', max(0., a-.25), min(32., b+.25)))
    result = dict(key=key, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  dt_s=dt, log_hz=HZ, visible_hz=25, simultaneous_load_s=transfers,
                  notes=[
                      'Diagnostics only. No change to commands, logs or video. No human reference score.',
                      'Fixed phase windows in elapsed seconds. Transfer detail spans six roll pads above 0.8 N plus 250 ms each side.',
                      'Raw and filtered differences use actual finger angles with midpoint timestamps. RMS and p99 pool time and joints.',
                      'Filtered copy uses fourth-order Butterworth at 10 Hz forward and backward. Visible samples use unfiltered angles every 40 ms.',
                      'Quiet requires all 22 joint speeds below 1 deg/s. Bursts use max absolute speed, 10 deg/s prominence, 200 ms separation.',
                      'Curl uses mean MCP flexion, PIP and DIP velocity above 5 deg/s in magnitude per non-thumb finger. Same-direction fractions condition on any active curl.',
                      'A reversal requires active opposite curl rates on consecutive frames. Ring-pinky cosine uses signed curl rates whenever either is active.',
                      'Jumps are maximum consecutive displacements. Pad centers are reconstructed from full body positions by forward kinematics.',
                      'Midpoint error is absolute deviation of a sample from the average of its two neighbors. Constant velocity gives zero.',
                  ], phases={})
    for phase, start, end in phases:
        segment = dict(start_s=start, end_s=end)
        for i, side in enumerate(SIDES):
            x, y, names = hands[:, i], smooth[:, i], labels[i]
            args = (x, names, xyz[:, i], local[:, i], center[:, i], rot[:, i])
            segment[side] = dict(
                raw=derivative_stats(x, HZ, start, end, names),
                filtered=derivative_stats(y, HZ, start, end, names),
                visible=derivative_stats(x[::20], 25, start, end, names),
                rhythm=visible_rhythm(x[::20], start, end),
                jump_2ms=jumps(*args, 1, start, end),
                jump_40ms=jumps(*args, 20, start, end))
        result['phases'][phase] = segment
    (ROOT/(key+'_motion.json')).write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('keys', nargs='+')
    args = parser.parse_args()
    model = build('bare')
    print('case hand | jerk RMS raw/10Hz/25fps (rad/s^3) | quiet s | same4 % | deg/2ms | deg/40ms @ s | pad/palm mm/40ms')
    for key in args.keys:
        all_hands = analyze(key, model)['phases']['all']
        for side in SIDES:
            row = all_hands[side]
            jerk = '/'.join(f"{row[k]['jerk_rad_s3']['rms']:.2f}" for k in ('raw','filtered','visible'))
            rhythm, jumps40 = row['rhythm'], row['jump_40ms']
            frac = rhythm['four_same_direction_active_fraction']
            sync = '-' if frac is None else f'{100*frac:.1f}'
            joint = jumps40['joint_deg']
            print(f"{key} {side} | {jerk} | {rhythm['quiet_s']:.2f} | {sync} | "
                  f"{row['jump_2ms']['joint_deg']['max']:.3f} | {joint['max']:.2f} @ {joint['t_s']:.2f} | "
                  f"{jumps40['pad_palm_mm']['max']:.2f}", flush=True)


if __name__ == '__main__':
    main()

