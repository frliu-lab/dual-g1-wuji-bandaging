"""Audit one free roll from a two-hand lift through right-hand-only suspension.

Force, geometry of the cylinder, drift and slip integration use the native
solver clock. Palm-frame displacements and left skin clearance are sampled
at 20 ms intervals including endpoints. Forces are world vertical components
in R/L/table order. Digit vectors use sense.CHANNELS. All results are JSON.
"""
import mujoco as mj
import numpy as np

if __package__:
    from . import lift_audit as lift
    from .sense import Touch
else:
    import lift_audit as lift
    from sense import Touch


PHASES = ('lift', 'hold', 'shift', 'release', 'solo')
LIMITS = dict(lift.LIMITS, solo_s=3., withdrawal_mm=20., hold_rotation_deg=15.,
              solo_rotation_deg=5., balance_N=.001, dual_share=.25,
              right_share_before_release=.65, right_share_gain=.10,
              solo_load_error_fraction=.15, cone_tolerance=1.e-6)


def _left_distance(m, d, q, solo, stride, last_second):
    """Use only the simulated skin, excluding meshes and tendon routing geoms."""
    roll = m.geom('bandage').id
    sensor = Touch(m, [roll], m.opt.timestep)
    ids = [gid for gid, (h, _) in sensor.channel_by_geom.items() if h == 1]
    lift._check(ids and sensor.available[1].all(), 'Missing left hand collision channels')
    idx = np.unique(np.r_[np.arange(solo, len(q), stride), last_second, len(q)-1])
    gaps = np.empty((len(idx), len(ids)))
    for row, i in enumerate(idx):
        d.qpos[:] = q[i]
        # Kinematics alone does not update MuJoCo's geom_xpos/geom_xmat arrays.
        mj.mj_fwdPosition(m, d)
        for col, gid in enumerate(ids):
            gaps[row, col] = 1000.*mj.mj_geomDistance(m, d, gid, roll, 2., None)
    lift._check(np.isfinite(gaps).all(), 'Invalid skin distance')
    i, j = np.unravel_index(gaps.argmin(), gaps.shape)
    return dict(left_min_gap_mm=float(gaps[i, j]), left_nearest_geom=m.geom(ids[j]).name,
                left_nearest_step=int(idx[i]), left_final_gap_mm=float(gaps[idx >= last_second].min()),
                left_end_gap_mm=float(gaps[-1].min()), left_gap_samples=len(idx),
                left_skin_geoms=len(ids))


def _phase(a, b, dt, support, weight, residual, speed, raw, gap, center, rotation):
    forces = support[a:b]
    total = forces.sum(axis=1)
    return dict(start_step=int(a), stop_exclusive=int(b), duration_s=float((b-a)*dt),
                support_mean_N=forces.mean(axis=0).tolist(), support_min_N=forces.min(axis=0).tolist(),
                support_max_N=forces.max(axis=0).tolist(),
                support_fraction=(forces.mean(axis=0)/weight).tolist(),
                max_abs_weight_error_N=float(abs(total-weight).max()),
                vertical_residual_N=float(abs(residual[a:b]).max(initial=0.)),
                min_clearance_mm=float(gap[a:b].min()),
                drift_mm=float(1000.*lift._length(center[a:b]-center[a]).max()),
                rotation_deg=float(lift._angle(rotation[a:b], 0).max()),
                min_digit_N=raw[a:b, :, :5].min(axis=(0, 2)).tolist(),
                slip_mm=(speed[a:b].sum(axis=0)*dt*1000.).tolist())


def metrics(m, z):
    """Run native-rate lift checks and evaluate transfer-specific time windows.

    Left opposition is required through the initial dual hold. During load
    sharing the left fingers can unload, but left palm motion is measured
    until intentional withdrawal. Loaded release drag still counts as slip.
    """
    r = lift.metrics(m, z)
    dt = r['dt_s']
    t, q, raw, fb = (np.asarray(z[name]) for name in ('t', 'q', 'raw', 'fb'))
    n = len(t)
    events = np.asarray([float(z[name+'_start']) for name in PHASES])
    bounds = np.searchsorted(t, events-dt*1.e-6)
    lift._check(np.isfinite(events).all() and (np.diff(bounds) > 0).all()
                and bounds[-1] < n-1, 'Incomplete or unordered transfer stages')
    start, hold, shift, release, solo = bounds

    def trace(name, *shape):
        data = np.asarray(z[name])
        lift._check(data.shape == (n, *shape) and np.isfinite(data).all(), 'Bad trace '+name)
        return data

    act, support = trace('act', m.na), trace('support', 3)
    speed, cone = trace('slip_speed', 2, 6), trace('cone_ratio', 2, 6)
    lift._check(speed.min() >= 0 and cone.min() >= 0, 'Invalid contact magnitudes')
    height = trace('height')
    body = m.body('roll').id
    mass = float(m.body_mass[body])
    weight = -mass*float(m.opt.gravity[2])
    lift._check(weight > 0 and not m.body_gravcomp[body], 'A gravity-loaded roll is required')
    # A pre-step state has a measured successor except at the final sample.
    residual = mass*np.diff(z['v'][:, -4])/dt+weight-support[:-1].sum(axis=1)
    d = mj.MjData(m)
    center, rot, _, gap, _ = lift._roll(m, d, q)
    stride = max(1, round(.020/dt))
    last_second = max(solo, np.searchsorted(t, t[-1]-1.-dt*1.e-6))
    r.update(_left_distance(m, d, q, solo, stride, last_second))
    idx = np.unique(np.r_[np.arange(start, release, stride), hold, shift, release])
    left = lift._palm_samples(m, d, q, center, rot, idx, hold)
    # Keep the two reporting windows unambiguous. A withdrawn palm has
    # intentionally moved away from the roll and is no longer a slip probe.
    r['left_palm_samples'] = len(idx)
    r['left_palm_end_s'] = float(t[release])
    for k in ('max_slip_mm', 'hold_slip_mm', 'max_axial_slip_mm', 'max_relative_rotation_deg'):
        r[k][1] = left[k][1]
    r['hands']['left'] = lift._hand(raw[:shift, 1], fb[:shift, 1], start, hold, dt)
    r['hands']['left']['opposition_until_exclusive_s'] = float(t[shift])
    phases = {name: _phase(a, b, dt, support, weight, residual, speed, raw, gap, center, rot)
              for name, a, b in zip(PHASES, bounds, np.r_[bounds[1:], n], strict=True)}
    r['phases'] = phases
    if 'withdraw_start' in z:
        # Preserve the aggregate release window, and distinguish loss of grip
        # while opening from drag once the donor's arm actually moves away.
        exit_time = float(z['withdraw_start'])
        withdraw = int(np.searchsorted(t, exit_time-dt*1.e-6))
        lift._check(release < withdraw < solo, 'Invalid withdrawal window')
        r['withdraw_start_s'] = float(t[withdraw])
        r['release_parts'] = {
            key: _phase(a, b, dt, support, weight, residual, speed, raw, gap, center, rot)
            for key, a, b in (('opening', release, withdraw), ('withdrawal', withdraw, solo))
        }
    shared, single = phases['hold'], phases['solo']
    end_shift = max(shift, release-round(.10/dt))
    share = float(support[end_shift:release, 0].mean()/weight)
    slip = speed[start:].sum(axis=0)*dt*1000.
    axis = rot[solo:, :, 2]
    tilt = np.rad2deg(np.arccos(np.clip(axis@axis[0], -1., 1.)))
    r.update(shift_start_s=float(t[shift]), release_start_s=float(t[release]),
             solo_start_s=float(t[solo]), solo_s=float(t[-1]-t[solo]), weight_N=weight,
             right_pre_release_fraction=share, right_share_gain=share-shared['support_fraction'][0],
             solo_drift_mm=single['drift_mm'], solo_rotation_deg=single['rotation_deg'],
             solo_max_tilt_deg=float(tilt.max()), solo_min_clearance_mm=single['min_clearance_mm'],
             left_solo_peak_N=float(raw[solo:, 1].max()),
             solo_right_error_N=float(abs(support[solo:, 0]-weight).max()),
             solo_left_support_N=float(abs(support[solo:, 1]).max()),
             bench_peak_after_hold_N=float(abs(support[hold:, 2]).max()),
             min_bench_N=float(support[:, 2].min()), vertical_residual_N=float(abs(residual).max()),
             slip_mm=slip.tolist(), max_finger_slip_mm=slip[:, :5].max(axis=1).tolist(),
             cone_fraction=float(cone[start:].max()), cone_saturated_steps=int(
                 np.count_nonzero((cone[start:] >= 1.-1.e-6).any(axis=(1, 2)))),
             unexpected=int(z['unexpected']), peak_act=float(act.max(initial=0.)),
             min_act=float(act.min(initial=0.)), nominal_height_mm=float(height[hold]*1000.))
    if 'applied' in z:
        applied = trace('applied', m.nv)
        r['direct_roll_wrench'] = bool(np.any(applied[:, -6:]))
    return r


def gates(r):
    """Return failed gate names. Initial lift gates use the adjusted left windows."""
    failed = lift.gates(r)
    dual = r['phases']['hold']
    checks = dict(
        unexpected_contacts=r['unexpected'] == 0,
        no_direct_roll_wrench=not r.get('direct_roll_wrench', False),
        activation=r['min_act'] >= -1.e-8 and r['peak_act'] <= 1.+1.e-8,
        force_balance=r['vertical_residual_N'] <= LIMITS['balance_N'],
        no_bench_pull=r['min_bench_N'] >= -1.e-8,
        airborne=r['bench_peak_after_hold_N'] <= 1.e-8,
        dual_support=min(dual['support_min_N'][:2]) >= LIMITS['dual_share']*r['weight_N'],
        load_shift=r['right_pre_release_fraction'] >= LIMITS['right_share_before_release']
                   and r['right_share_gain'] >= LIMITS['right_share_gain'],
        solo_duration=r['solo_s'] >= LIMITS['solo_s']-1.e-9,
        solo_right_load=r['solo_right_error_N'] <= r['weight_N']*LIMITS['solo_load_error_fraction'],
        left_detached=r['left_solo_peak_N'] <= 1.e-8 and r['solo_left_support_N'] <= 1.e-8
                      and r['left_min_gap_mm'] > 0.,
        left_withdrawal=r['left_final_gap_mm'] >= LIMITS['withdrawal_mm']-1.e-8,
        solo_drift=r['solo_drift_mm'] <= LIMITS['drift_mm'],
        hold_rotation=r['hold_rotation_deg'] <= LIMITS['hold_rotation_deg'],
        solo_rotation=r['solo_rotation_deg'] <= LIMITS['solo_rotation_deg'],
        friction_cone=r['cone_fraction'] <= 1.+LIMITS['cone_tolerance'])
    for h, name in enumerate(lift.SIDES):
        checks[name+'_surface_slip'] = r['max_finger_slip_mm'][h] <= LIMITS['slip_mm']+1.e-9
    return failed+[name for name, ok in checks.items() if not ok]
