"""Native-clock audit of a two-hand lift followed by right-hand takeover.

Support vectors are world vertical forces on the roll, ordered right,
left, bench. A slip trace contains the fastest loaded contact per digit
channel at each step, integrated as a nonnegative path length. It is not
net displacement or the sum over every point of a multi-contact patch.
Slip uses only the two linear tangent axes. The friction audit covers
every loaded contact and includes torsion and rolling for condim 6.
"""
from math import hypot, isfinite

import numpy as np
import mujoco as mj

if __package__:
    from . import lift_replay
    from .sense import Touch
else:
    import lift_replay
    from sense import Touch


def _input(z, key, shape):
    a = np.asarray(z[key], dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError('Invalid trace '+key)
    return a


def _timing(t, dt, z):
    keys = ('lift_start', 'hold_start', 'shift_start', 'release_start', 'solo_start')
    events = np.array([float(z[key]) for key in keys])
    idx = np.searchsorted(t, events - dt*1.e-6)
    if (not np.isfinite(events).all() or abs(t[0]) > dt*1.e-6 or idx[0] < 1
            or idx[-1] >= len(t) or np.any(np.diff(idx) <= 0)
            or not np.allclose(t, np.arange(len(t))*dt, atol=1.e-9, rtol=0.)):
        raise ValueError('Invalid transfer phases or missing native clock')
    return idx


def _cone_usage(wrench, friction, dim):
    """Elliptic norm in the contact frame using the *mixed* coefficients.

    The last three coefficients for a soft patch are moment arms in m.
    Their normalized moments share the same budget as tangential forces.
    """
    if dim not in (3, 6):
        raise ValueError('Expected a 3- or 6-dimensional loaded contact')
    normal = float(wrench[0])
    mu = friction[:dim-1]
    if not (isfinite(normal) and normal > 0. and all(isfinite(x) and x > 0. for x in mu)):
        raise ValueError('Invalid loaded contact pressure or friction')
    tangent = hypot(wrench[1]/mu[0], wrench[2]/mu[1])/normal
    spin = abs(float(wrench[3]/mu[2]))/normal if dim == 6 else 0.
    rolling = hypot(wrench[4]/mu[3], wrench[5]/mu[4])/normal if dim == 6 else 0.
    full = hypot(tangent, spin, rolling)
    if not isfinite(full):
        raise ValueError('Nonfinite contact wrench ratio')
    return full, tangent, spin, rolling


def _native(m,z,solo):
    """Recompute all solved roll contacts from pre-step state, without log loads."""
    t = np.asarray(z['t'])
    n = len(t)
    body, roll, table = (m.body('roll').id, m.geom('bandage').id, m.geom('bench').id)
    if m.opt.cone != mj.mjtCone.mjCONE_ELLIPTIC:
        raise ValueError('Contact velocities require the elliptic cone')
    data = mj.MjData(m)
    channels = Touch(m,roll,m.opt.timestep,tau=0.).channel_by_geom
    left = [g for g,(side,_) in channels.items() if side == 1]
    if not left or not any(side==0 for side,_ in channels.values()):
        raise ValueError('Two collision-enabled hands required')
    raw, slip, constraint_speed = np.zeros((3,n,2,6))
    force = np.zeros((n,4,3))
    jac_a, jac_b = np.empty((2,3,m.nv))
    wrench = np.empty(6)
    left_contact = np.zeros(n, bool)
    velocity_error = 0.
    gap = np.full(n-solo,.05)
    loaded = 0
    by_dim, hand_dims = {}, set()
    peak = hand_peak = tangent_peak = spin_peak = rolling_peak = 0.
    # Pull NPZ fields out of the loop. Direct archive access would inflate
    # each compressed array once per solver tick.
    q,v,act,u,applied = [np.asarray(z[key]) for key in ('q','v','act','ctrl','applied')]
    for i in range(n):
        data.time = t[i]
        data.qpos[:] = q[i]
        data.qvel[:] = v[i]
        data.act[:] = act[i]
        data.ctrl[:] = u[i]
        data.qfrc_applied[:] = applied[i]
        data.qacc_warmstart.fill(0.)
        mj.mj_forward(m,data)
        if (data.warning.number.any() or not np.isfinite(data.qacc).all()
                or np.any(data.xfrc_applied[body])):
            raise ValueError('Invalid independent dynamics at step '+str(i))
        if i >= solo:
            for gid in left:
                gap[i-solo] = min(gap[i-solo], mj.mj_geomDistance(m,data,gid,roll,.05,None))
        for j,c in enumerate(data.contact):
            a,b = int(c.geom1),int(c.geom2)
            on_roll = roll in (a,b)
            if on_roll:
                other = a if b == roll else b
                side, digit = channels.get(other,(2 if other == table else 3,-1))
                if side == 1 and c.dist <= c.includemargin:
                    left_contact[i] = True
            adr = c.efc_address
            if adr < 0:
                continue
            mj.mj_contactForce(m,data,j,wrench)
            if wrench[0] == 0.:
                if np.any(wrench[1:]):
                    raise ValueError('Friction without a normal load')
                continue
            dim = int(c.dim)
            usage, linear, spin, rolling = _cone_usage(wrench,c.friction,dim)
            by_dim[dim] = by_dim.get(dim,0)+1
            peak = max(peak,usage)
            tangent_peak = max(tangent_peak,linear)
            spin_peak = max(spin_peak,spin)
            rolling_peak = max(rolling_peak,rolling)
            if not on_roll:
                continue
            frame = c.frame.reshape(3,3)
            force[i,side] += (1. if b == roll else -1.)*(wrench[:3] @ frame)
            if side >= 2:
                continue
            hand_dims.add(dim)
            hand_peak = max(hand_peak,usage)
            raw[i,side,digit] += wrench[0]
            loaded += 1
            # Independently reconstruct velocity at the *same* spatial
            # contact point on each body. Include roll spin and finger
            # rotation, then remove the normal component.
            mj.mj_jac(m,data,jac_a,None,c.pos,m.geom_bodyid[a])
            mj.mj_jac(m,data,jac_b,None,c.pos,m.geom_bodyid[b])
            delta = (jac_b-jac_a) @ data.qvel
            tangent = frame[1:] @ delta
            solver = data.efc_vel[adr+1:adr+3]
            velocity_error = max(velocity_error, float(np.linalg.norm(tangent-solver)))
            ix = (i,side,digit)
            slip[ix] = max(slip[ix],np.linalg.norm(tangent))
            constraint_speed[ix] = max(constraint_speed[ix],np.linalg.norm(solver))
    if (not np.isfinite(force).all() or not np.isfinite(slip).all()
            or not np.isfinite(constraint_speed).all() or not np.isfinite(raw).all()
            or not np.isfinite(gap).all()):
        raise ValueError('Non-finite recomputed load or speed')
    cone = dict(contact_dimensions=sorted(by_dim), hand_contact_dimensions=sorted(hand_dims),
                full_cone_contacts=sum(by_dim.values()),
                cone_contacts_by_dimension={str(k):v for k,v in sorted(by_dim.items())},
                max_full_cone_usage=peak, max_hand_full_cone_usage=hand_peak,
                max_tangent_cone_usage=tangent_peak, max_spin_cone_usage=spin_peak,
                max_rolling_cone_usage=rolling_peak)
    return raw,slip,constraint_speed,force,left_contact,gap,loaded,velocity_error,cone


def replay(m,z):
    """Return JSON-native diagnostics. A malformed input raises ValueError."""
    if hasattr(z,'files'):
        z = {key:z[key] for key in ('t','q','v','act','ctrl','applied','raw','support',
             'slip_speed','lift_start','hold_start','shift_start','release_start','solo_start')}
    dt = float(m.opt.timestep)
    t = np.asarray(z['t'],float)
    n = len(t)
    lift,hold,shift,release,solo = _timing(t,dt,z)
    support = _input(z,'support',(n,3))
    speeds = _input(z,'slip_speed',(n,2,6))
    if np.any(speeds<0):
        raise ValueError('Negative slip speed')
    # This also checks structure, pose integration, all-frame contact
    # geometry, no roll actuation, and the independent impulse envelope.
    r = lift_replay.replay(m,z)
    raw,slip,efc,forces,left_contact,gap,count,jac_err,cone = _native(m,z,solo)
    r.update(cone)
    vertical = forces[:,:3,2]
    needed = r['mass_kg']*(np.diff(np.asarray(z['v'])[:,-6:-3],axis=0)/dt - m.opt.gravity)
    residual = needed-forces[:-1,:3,:].sum(axis=1)
    record_error = needed[:,2]-support[:-1].sum(axis=1)
    scale = 1000.*dt
    phases = dict(initial=slice(0,lift),lift=slice(lift,hold),both=slice(hold,shift),
                  shift=slice(shift,release),release=slice(release,solo),solo=slice(solo,None))
    warm = (t>=.4) & (t<min(.8,t[lift]))
    if not warm.any():
        warm = t<t[lift]*.5
    both = vertical[hold:shift,:2]
    solo_f = vertical[solo:]
    before = vertical[max(shift,release-round(.1/dt)):release,0]
    weight = r['weight_N']
    # The initial reach and opening are reported separately from load
    # transport. Retain the left withdrawal slide in the loaded total.
    cumulative = slip[lift:].sum(axis=0)*scale
    r.update(
        dt_s=dt, steps=n, solved_steps=n, checked_loaded_contacts=count,
        duration_s=float(n*dt), solo_duration_s=float((n-solo)*dt),
        solo_span_s=float(t[-1]-t[solo]),
        native_support_order=['right','left','bench'],
        native_vertical_mean_N={name:vertical[idx].mean(0).tolist() for name,idx in phases.items()},
        initial_bench_mean_N=float(vertical[warm,2].mean()),
        initial_hand_peak_N=float(raw[warm].max()),
        min_table_force_N=float(vertical[:,2].min()),
        max_logged_support_error_N=float(abs(vertical-support).max()),
        support_error_by_source_N=abs(vertical-support).max(axis=0).tolist(),
        native_normal_error_N=float(abs(raw-np.nan_to_num(z['raw'])).max()),
        native_vector_balance_error_N=float(np.linalg.norm(residual,axis=1).max()),
        vertical_residual_N=float(abs(record_error).max()),
        max_native_extra_support_N=float(np.linalg.norm(forces[:,3],axis=1).max()),
        both_min_support_N=both.min(axis=0).tolist(),
        both_mean_support_N=both.mean(axis=0).tolist(),
        right_pre_release_fraction=float(before.mean()/weight),
        right_share_gain=float((before.mean()-both[:,0].mean())/weight),
        solo_right_mean_N=float(solo_f[:,0].mean()),
        solo_right_min_N=float(solo_f[:,0].min()),
        solo_right_peak_N=float(solo_f[:,0].max()),
        solo_right_max_error_N=float(abs(solo_f[:,0]-weight).max()),
        solo_left_support_peak_N=float(abs(solo_f[:,1]).max()),
        solo_left_normal_peak_N=float(raw[solo:,1].max()),
        solo_left_contact_steps=int(left_contact[solo:].sum()),
        solo_min_left_gap_mm_capped_at_50=float(1000.*gap.min()),
        final_left_gap_mm_capped_at_50=float(1000.*gap[-round(1/dt)-1:].min()),
        solo_table_peak_N=float(abs(solo_f[:,2]).max()),
        max_jacobian_efc_error_m_s=jac_err,
        max_slip_speed_replay_error_m_s=float(abs(slip-speeds).max()),
        integrated_slip_error_mm=float((abs(slip-speeds).sum(axis=0)*scale).max()),
        integrated_jacobian_efc_error_mm=float((abs(slip-efc).sum(axis=0)*scale).max()),
        slip_channels=list(Touch.channels), slip_hand_order=list(Touch.sides),
        slip_mm_by_phase={name:(slip[idx].sum(axis=0)*scale).tolist() for name,idx in phases.items()},
        total_surface_slip_mm=cumulative.tolist(), max_loaded_slip_mm=float(cumulative.max()),
        max_loaded_finger_slip_mm=float(cumulative[:,:5].max()),
        whole_trace_surface_slip_mm=(slip.sum(axis=0)*scale).tolist())
    return r


def validate(r):
    """Return failed simulation checks, independently of the controller."""
    w = r['weight_N']
    checks = dict(
        free_roll=r['roll_free'] and r['no_other_support'] and not r['other_contact_steps']
            and r['max_native_extra_support_N']<1e-8 and r['hold_bench_max_N']<1e-8,
        initial_support=r['initial_hand_peak_N']<1e-6 and abs(r['initial_bench_mean_N']-w)<.02*w
            and r['min_table_force_N']>=-1e-8,
        integration=r['max_position_error_m']<1.e-8 and r['max_rotation_error_rad']<1.e-8
            and r['max_impulse_error_Ns']<1.e-6 and r['max_airborne_impulse_bound_excess_Ns']<1.e-6,
        force_replay=r['solved_steps']==r['steps'] and r['max_replay_error_N']<.001
            and r['native_normal_error_N']<.001 and r['max_orphan_channel_N']<1.e-6
            and r['max_logged_support_error_N']<.001,
        balance=r['max_balance_error_N']<.001 and r['max_constraint_error_N']<.001
            and r['native_vector_balance_error_N']<.001 and r['vertical_residual_N']<.001,
        bilateral_load=min(r['both_min_support_N'])>=.25*w,
        transfer_load=r['right_pre_release_fraction']>=.65 and r['right_share_gain']>=.10,
        left_clear=not r['solo_left_contact_steps'] and r['solo_left_normal_peak_N']<1.e-6
            and r['solo_left_support_peak_N']<1.e-6 and r['solo_min_left_gap_mm_capped_at_50']>0.
            and r['final_left_gap_mm_capped_at_50']>=20.-1.e-8,
        solo_hold=r['solo_span_s']>=3.-1.e-9 and r['solo_table_peak_N']<1.e-8
            and r['solo_right_max_error_N']<=.15*w,
        full_wrench_cone=set() < set(r['hand_contact_dimensions']) <= set(r['contact_dimensions']) <= {3,6}
            and r['full_cone_contacts']>=r['checked_loaded_contacts']>0
            and 0.<=r['max_hand_full_cone_usage']<=r['max_full_cone_usage']<=1.+1.e-6
            and all(0.<=r[key]<=r['max_full_cone_usage'] for key in
                    ('max_tangent_cone_usage','max_spin_cone_usage','max_rolling_cone_usage')),
        slip_replay=r['checked_loaded_contacts']>0 and r['max_jacobian_efc_error_m_s']<1.e-8
            and r['integrated_jacobian_efc_error_mm']<1.e-6
            and r['max_slip_speed_replay_error_m_s']<1.e-6
            and r['integrated_slip_error_mm']<.001,
        loaded_slip=r['max_loaded_finger_slip_mm']<=5.+1.e-9)
    return [name for name,ok in checks.items() if not ok]
