"""Offline checks of a free cylinder lifted from a static box by two hands.

All time intervals start at the first step on or after the stated time.
The traces contain pre-step states, so n samples cover n solver intervals.
Clearance, drift, force and limits use every step. Slip is a sampled measure
of roll-centre motion in each palm frame, not integrated surface slip.
"""
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation


SIDES = ('right', 'left')
DIGITS = ('thumb', 'index', 'middle', 'ring', 'little', 'palm')
# Simulation acceptance thresholds, not hardware or clinical safety limits.
LIMITS = dict(hold_s=1.5, clearance_mm=60., drift_mm=3., slip_mm=5.,
              initial_gap_mm=1., tilt_deg=10., penetration_mm=.30,
              joint_overshoot_rad=.001, contact_N=.05)


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _length(v):
    return np.linalg.norm(v, axis=-1)


def _angle(rot, at):
    """Full rotation angle, including spin about the cylinder axis."""
    cosine = ((rot*rot[at]).sum(axis=(-2, -1))-1.)*.5
    return np.rad2deg(np.arccos(np.clip(cosine, -1., 1.)))


def _roll(m, d, q):
    body, cyl, bench = m.body('roll').id, m.geom('bandage').id, m.geom('bench').id
    j = m.body_jntadr[body]
    _check(j >= 0 and m.jnt_type[j] == mj.mjtJoint.mjJNT_FREE
           and m.jnt_qposadr[j] == m.nq-7 and m.jnt_dofadr[j] == m.nv-6
           and m.geom_bodyid[cyl] == body and m.geom_type[cyl] == mj.mjtGeom.mjGEOM_CYLINDER,
           'Expected a final free roll joint with a cylinder on that body')
    _check(m.geom_type[bench] == mj.mjtGeom.mjGEOM_BOX
           and m.body_weldid[m.geom_bodyid[bench]] == 0, 'Expected a static box bench')
    d.qpos[:] = q[0]
    mj.mj_fwdPosition(m, d)
    # Include the cylinder's own offset and orientation in the free body.
    R = Rotation.from_quat(q[:, [-3, -2, -1, -4]]).as_matrix()
    center = q[:, -7:-4]+R@m.geom_pos[cyl]
    rotation = R@Rotation.from_quat(m.geom_quat[cyl, [1, 2, 3, 0]]).as_matrix()
    axis = rotation[:, :, 2]
    box = d.geom_xmat[bench].reshape(3, 3).copy()
    if box[2, 2] < 0:
        box[:, 2] *= -1
    relative = (center-d.geom_xpos[bench])@box
    # Exact support function of a finite cylinder, including end faces.
    radius, half_length = m.geom_size[cyl, :2]
    cosine = np.clip(abs(axis@box), 0., 1.)
    extent = half_length*cosine + radius*np.sqrt(np.maximum(0., 1.-cosine**2))
    gap = (relative[:, 2]-extent[:, 2]-m.geom_size[bench, 2])*1000.
    edge = m.geom_size[bench, :2]-abs(relative[:, :2])-extent[:, :2]
    return center, rotation, relative[:, 2], gap, float(edge.min()*1000.)


def _palm_samples(m, d, q, center, R, idx, hold):
    palms = [m.body(name).id for name in ('capitate', 'L_capitate')]
    loc = np.empty((len(idx), 2, 3))
    rot = np.empty((len(idx), 2, 3, 3))
    for j, i in enumerate(idx):
        d.qpos[:] = q[i]
        mj.mj_kinematics(m, d)
        inv = d.xmat[palms].reshape(2, 3, 3).transpose(0, 2, 1)
        loc[j] = (inv@(center[i]-d.xpos[palms])[..., None])[..., 0]
        rot[j] = inv@R[i]
    offset = 1000.*(loc-loc[0])
    slip = _length(offset)
    axial = (offset*rot[0, :, :, 2]).sum(axis=-1)
    k = int(np.searchsorted(idx, hold))
    return dict(max_slip_mm=slip.max(axis=0).tolist(),
                hold_slip_mm=(_length(loc[k:]-loc[k])*1000.).max(axis=0).tolist(),
                max_axial_slip_mm=abs(axial).max(axis=0).tolist(),
                max_relative_rotation_deg=_angle(rot, 0).max(axis=0).tolist(),
                palm_samples=len(idx))


def _hand(raw, fb, lift, hold, dt):
    f = raw[lift:]
    measured = f[:, :5] >= LIMITS['contact_N']
    opposed = measured[:, 0] & (measured[:, 1:].sum(axis=1) >= 2)
    changes = np.flatnonzero(np.diff(np.r_[False, ~opposed, False]))
    gaps = np.diff(changes.reshape(-1, 2), axis=1)
    return dict(raw_peak_N=raw.max(axis=0).tolist(), raw_min_N=f.min(axis=0).tolist(),
                raw_mean_N=f.mean(axis=0).tolist(), hold_mean_N=raw[hold:].mean(axis=0).tolist(),
                filtered_min_N=fb[lift:].min(axis=0).tolist(),
                min_loaded_digits=int(measured.sum(axis=1).min()),
                min_sum_normal_N=float(f.sum(axis=1).min()),
                opposition_fraction=float(opposed.mean()), lost_samples=int((~opposed).sum()),
                longest_loss_ms=float(gaps.max(initial=0)*dt*1000.))


def _control(m, ctrl, lift):
    muscle = m.actuator_gaintype == mj.mjtGain.mjGAIN_MUSCLE
    limited = m.actuator_ctrllimited.astype(bool)
    lo = np.where(limited, m.actuator_ctrlrange[:, 0], -np.inf)
    hi = np.where(limited, m.actuator_ctrlrange[:, 1], np.inf)
    lo[muscle], hi[muscle] = np.maximum(0., lo[muscle]), np.minimum(1., hi[muscle])
    left = np.array([m.actuator(j).name.startswith('L_') for j in range(m.nu)], dtype=bool)
    active = ctrl[lift:].max(axis=0) > 1.e-5
    return dict(peak=float(abs(ctrl).max(initial=0.)),
                rms=float(np.sqrt(np.mean(ctrl**2))) if m.nu else 0.,
                peak_change=float(abs(np.diff(ctrl, axis=0)).max(initial=0.)),
                outside_limits=int(((ctrl < lo-1.e-9) | (ctrl > hi+1.e-9)).sum()),
                saturated_fraction=float((ctrl >= hi-1.e-6).mean()) if m.nu else 0.,
                active_muscles=[int((active & muscle & mask).sum()) for mask in (~left, left)])


def metrics(m, z):
    """Return JSON-native results. Hand vectors are ordered right, left.

    The hand load summaries start at lift_start unless explicitly labelled
    hold or peak. The peak and joint/geometry checks cover the entire trace.
    """
    t = np.asarray(z['t'], dtype=float)
    n, dt = len(t), float(m.opt.timestep)
    _check(n >= 2 and t.shape == (n,) and dt > 0.
           and np.allclose(np.diff(t), dt, rtol=1.e-7, atol=1.e-10), 'Incomplete solver clock')

    def trace(name, *shape):
        x = np.asarray(z[name])
        _check(x.shape == (n, *shape) and np.isfinite(x).all(), 'Bad trace '+name)
        return x

    q, v = trace('q', m.nq), trace('v', m.nv)
    raw, fb = trace('raw', 2, 6), trace('fb', 2, 6)
    ctrl, gaps = trace('ctrl', m.nu), trace('min_gap')
    _check(raw.min() >= 0. and fb.min() >= 0., 'Negative normal force')
    lift_s, hold_s = float(z['lift_start']), float(z['hold_start'])
    lift, hold = np.searchsorted(t, np.array([lift_s, hold_s])-dt*1.e-6)
    _check(t[0]-dt*1.e-6 <= lift_s < hold_s and 0 <= lift < hold < n, 'Invalid lift/hold windows')
    norms = _length(q[:, -4:])
    _check(norms.min() > 0., 'Missing roll orientation')
    d = mj.MjData(m)
    center, R, height, gap, edge = _roll(m, d, q)
    axis = R[:, :, 2]
    tilt = np.rad2deg(np.arccos(np.clip(axis@axis[lift], -1., 1.)))
    drift = 1000.*_length(center[hold:]-center[hold])
    stride = max(1, round(.020/dt))
    idx = np.unique(np.r_[np.arange(lift, n, stride), hold, n-1])
    palm = _palm_samples(m, d, q, center, R, idx, hold)
    limited = (m.jnt_type == mj.mjtJoint.mjJNT_HINGE) & m.jnt_limited.astype(bool)
    lower, upper = m.jnt_range[limited].T
    angles = q[:, m.jnt_qposadr[limited]]
    excess = np.maximum(lower-angles, angles-upper)
    hands = {s: _hand(raw[:, i], fb[:, i], lift, hold, dt) for i, s in enumerate(SIDES)}
    return dict(steps=n, dt_s=dt, lift_start_s=float(t[lift]), hold_start_s=float(t[hold]),
                hold_s=float((n-hold)*dt), palm_interval_s=float(stride*dt),
                initial_clearance_mm=float(gap[0]), min_clearance_mm=float(gap[hold:].min()),
                min_clearance_all_mm=float(gap.min()), min_edge_margin_mm=edge,
                lift_mm=float((height[hold]-height[0])*1000.),
                peak_lift_mm=float((height.max()-height[0])*1000.),
                hold_drift_mm=float(drift.max()), hold_height_range_mm=float(np.ptp(height[hold:])*1000.),
                hold_peak_speed_mm_s=float(_length(v[hold:, -6:-3]).max()*1000.),
                hold_peak_angular_speed_rad_s=float(_length(v[hold:, -3:]).max()),
                max_tilt_deg=float(tilt[lift:].max()), max_rotation_deg=float(_angle(R, 0).max()),
                hold_rotation_deg=float(_angle(R, hold)[hold:].max()),
                quaternion_norm_error=float(abs(norms-1.).max()),
                joint_overshoot_rad=float(excess.max(initial=0.)),
                penetration_mm=max(0., -1000.*float(gaps.min())),
                channels=list(DIGITS), hands=hands, ctrl=_control(m, ctrl, lift), **palm)


def gates(r):
    """Return all failed simulation checks. A malformed trace raises in metrics."""
    checks = dict(initial_contact=abs(r['initial_clearance_mm']) <= LIMITS['initial_gap_mm'],
                  hold_duration=r['hold_s'] >= LIMITS['hold_s']-1.e-10,
                  clearance=r['min_clearance_mm'] >= LIMITS['clearance_mm'],
                  lift=r['lift_mm'] >= LIMITS['clearance_mm'],
                  drift=r['hold_drift_mm'] <= LIMITS['drift_mm'],
                  tilt=r['max_tilt_deg'] <= LIMITS['tilt_deg'],
                  orientation=r['quaternion_norm_error'] <= 1.e-6,
                  joint_limits=r['joint_overshoot_rad'] <= LIMITS['joint_overshoot_rad'],
                  penetration=r['penetration_mm'] <= LIMITS['penetration_mm'],
                  ctrl_limits=r['ctrl']['outside_limits'] == 0)
    for i, side in enumerate(SIDES):
        checks[side+'_slip'] = r['max_slip_mm'][i] <= LIMITS['slip_mm']
        checks[side+'_opposition'] = r['hands'][side]['lost_samples'] == 0
        checks[side+'_muscles'] = r['ctrl']['active_muscles'][i] > 0
    return [name for name, ok in checks.items() if not ok]
