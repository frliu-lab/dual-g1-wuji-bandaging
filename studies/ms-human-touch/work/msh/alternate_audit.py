"""One native-clock replay of a free-roll lift and two opposite handoffs.

All events are pre-step times. Windows are half open, except for the last
hold which ends at the last recorded state. Force, torque, contact, palm
motion and slip use every solver sample. Donor distances use at most 20 ms
between probes and include both ends of each solo window.
"""
import mujoco as mj
import numpy as np

if __package__:
    from . import lift_audit as lift, lift_replay
    from .sense import Touch
    from .transfer_replay import _cone_usage, _input
else:
    import lift_audit as lift, lift_replay
    from sense import Touch
    from transfer_replay import _cone_usage, _input


EVENTS = ('lift', 'hold', 'shift', 'release', 'withdraw', 'solo', 'return',
          'regrip', 'reshift', 'rerelease', 'rewithdraw', 'final')
LIMITS = dict(lift.LIMITS, solo_s=3., donor_gap_mm=20., dual_fraction=.25,
              receiver_fraction=.65, solo_weight_error_fraction=.15,
              little_cone=.95, cone_tolerance=1e-6, balance_N=.001)


def _events(t, dt, z):
    times = np.array([float(z[k+'_start']) for k in EVENTS])
    idx = np.searchsorted(t, times-dt*1.e-6)
    lift._check(np.isfinite(times).all() and abs(t[0])<dt*1.e-6 and idx[0]>0
                and idx[-1]<len(t)-1 and (np.diff(idx)>0).all(),
                'Incomplete or unordered handoff events')
    return dict(zip(EVENTS, idx.tolist()))


def _native(m, state, t, ids, touch, e):
    """Re-solve every state without the logged sensor, load or slip values."""
    body, roll, bench = ids
    n, dt = len(t), float(m.opt.timestep)
    q, v, act, ctrl, applied = (state[k] for k in ('q','v','act','ctrl','applied'))
    lift._check(m.opt.cone == mj.mjtCone.mjCONE_ELLIPTIC, 'Expected elliptic friction')
    d = mj.MjData(m)
    palms = [m.body(k).id for k in ('capitate','L_capitate')]
    channel = touch.channel_by_geom
    skins = [[g for g,(h,_) in channel.items() if h==side] for side in (0,1)]
    # Probe only the withdrawn hand, and still flag every contact between probes.
    stride = max(1, int(.020/dt))
    probe = np.full(n, -1)
    for donor,a,b in ((1,e['solo'],e['return']), (0,e['final'],n)):
        probe[a:b:stride] = probe[b-1] = donor
    clearance = np.full(n, np.nan)
    raw, speed, cone = np.zeros((3,n,2,6))
    force = np.zeros((n,3,3))
    contact = np.zeros((n,3),bool)
    palm = np.empty((n,2,3))
    jac_a, jac_b = np.empty((2,3,m.nv))
    wrench = np.empty(6)
    arm_moment, moment, rot_error = np.empty((3,3))
    next_pose = np.empty(m.nq)
    unexpected = set()
    dims = set()
    peak = min_gap = jac_error = torque_error = force_error = 0.
    position_error = rotation_error = direct = 0.
    moments = np.zeros((n,3))
    friction_error = 0.
    expected_friction = np.array([.8,.8,.004,.003,.003])
    loaded = 0
    for i in range(n):
        d.time = t[i]
        d.qpos[:], d.qvel[:], d.act[:], d.ctrl[:] = q[i], v[i], act[i], ctrl[i]
        d.qfrc_applied[:] = applied[i]
        d.qacc_warmstart.fill(0.)
        mj.mj_forward(m,d)
        if d.warning.number.any() or not np.isfinite(d.qacc).all() or d.xfrc_applied[body].any():
            raise ValueError('Invalid replay state at step '+str(i))
        direct = max(direct, abs(d.qfrc_actuator[-6:]).max(), abs(d.qfrc_passive[-6:]).max())
        center = d.xipos[body]
        for h,p in enumerate(palms):
            palm[i,h] = (d.geom_xpos[roll]-d.xpos[p]) @ d.xmat[p].reshape(3,3)
        if probe[i]>=0:
            clearance[i] = 1000.*min(mj.mj_geomDistance(m,d,g,roll,2.,None) for g in skins[probe[i]])
        moment.fill(0.)
        for j,c in enumerate(d.contact):
            a,b = int(c.geom1),int(c.geom2)
            min_gap = min(min_gap, c.dist)
            other = a if b == roll else b
            if roll not in (a,b) or (other not in channel and other != bench):
                unexpected.add(tuple(sorted((a,b))))
                continue
            h,k = channel.get(other,(2,-1))
            if c.dist <= c.includemargin:
                contact[i,h] = True
            adr = c.efc_address
            if adr<0:
                continue
            mj.mj_contactForce(m,d,j,wrench)
            if wrench[0]==0.:
                lift._check(not wrench[1:].any(), 'Friction without normal load')
                continue
            usage = _cone_usage(wrench,c.friction,c.dim)[0]
            peak = max(peak, usage)
            frame = c.frame.reshape(3,3)
            # Contact frame acts on geom2. Sum both the lever-arm moment
            # and the patch torque, then compare with the free joint.
            if a==roll:
                wrench *= -1.
            f = wrench[:3] @ frame
            force[i,h] += f
            mj.mju_cross(arm_moment,c.pos-center,f)
            moment += arm_moment + wrench[3:] @ frame
            if h==2:
                continue
            loaded += 1
            dims.add(int(c.dim))
            friction_error = max(friction_error,abs(c.friction-expected_friction).max())
            raw[i,h,k] += abs(wrench[0])
            cone[i,h,k] = max(cone[i,h,k],usage)
            mj.mj_jac(m,d,jac_a,None,c.pos,m.geom_bodyid[a])
            mj.mj_jac(m,d,jac_b,None,c.pos,m.geom_bodyid[b])
            tangent = frame[1:] @ ((jac_b-jac_a) @ d.qvel)
            jac_error = max(jac_error,abs(tangent-d.efc_vel[adr+1:adr+3]).max())
            speed[i,h,k] = max(speed[i,h,k],np.linalg.norm(tangent))
        moments[i] = moment @ d.xmat[body].reshape(3,3)
        torque_error = max(torque_error, abs(moments[i]-d.qfrc_constraint[-3:]).max())
        force_error = max(force_error, abs(force[i].sum(0)-d.qfrc_constraint[-6:-3]).max())
        if i+1<n:
            next_pose[:] = q[i]
            mj.mj_integratePos(m,next_pose,v[i+1],dt)
            mj.mju_subQuat(rot_error,next_pose[-4:],q[i+1,-4:])
            position_error = max(position_error,abs(next_pose[:-4]-q[i+1,:-4]).max())
            rotation_error = max(rotation_error,np.linalg.norm(rot_error))
    # Body-frame Euler equation about the free body's centre of mass.
    # Compare the cold solve with recorded angular momentum in N m so
    # tolerances are independent of timestep and the principal inertia.
    axes = np.empty(9)
    mj.mju_quat2Mat(axes,m.body_iquat[body])
    axes = axes.reshape(3,3)
    inertia = (axes*m.body_inertia[body]) @ axes.T
    omega = v[:,-3:]
    angular_momentum = omega @ inertia
    required = np.diff(angular_momentum,axis=0)/dt + np.cross(omega[:-1],angular_momentum[:-1])
    angular_error = lift._length(required-moments[:-1]).max()
    tolerance = LIMITS['balance_N']*np.linalg.norm(m.geom_size[roll,:2])
    info = dict(solved_steps=n, checked_loaded_contacts=loaded, hand_contact_dimensions=sorted(dims),
                max_full_cone_usage=peak, max_jacobian_error_m_s=float(jac_error),
                max_friction_parameter_error=float(friction_error),
                max_constraint_force_error_N=float(force_error),
                max_constraint_torque_error_Nm=float(torque_error),
                moment_balance_error_Nm=float(angular_error), moment_tolerance_Nm=float(tolerance),
                max_position_step_error=float(position_error), max_rotation_error_rad=float(rotation_error),
                unintended_pairs=len(unexpected), penetration_mm=float(-1000.*min_gap),
                direct_actuator_or_passive_wrench=float(direct), distance_interval_s=stride*dt)
    return info, raw, speed, cone, force, contact, palm, clearance


def _opposition_loss(raw):
    on = raw[:,:5]>=LIMITS['contact_N']
    return int(np.count_nonzero(~on[:,0] | (on[:,1:].sum(1)<2)))


def _handoffs(e, t, dt, weight, raw, cone, vertical, contact, palm, clearance, center, gap):
    """Report each transfer relative to its own donor and receiver."""
    windows = ((e['hold'],e['shift'],e['release'],e['withdraw'],e['solo'],e['return']),
               (e['regrip'],e['reshift'],e['rerelease'],e['rewithdraw'],e['final'],len(t)))
    result = {}
    for h,(both,shift,release,withdraw,a,b) in enumerate(windows):
        donor = 1-h
        solo = slice(a,b)
        pre = slice(max(shift, release-round(.1/dt)),release)
        probes = clearance[solo]
        probes = probes[np.isfinite(probes)]
        supported = slice(e['lift'] if h==0 else both, e['reshift'] if h==0 else b)
        shared = slice(e['lift'] if h==0 else both, shift)
        result[Touch.sides[h]] = dict(
            bilateral_share=(vertical[both:shift,:2].mean(0)/weight).tolist(),
            pre_release_share=float(vertical[pre,h].mean()/weight),
            receiver_opposition_losses=_opposition_loss(raw[supported,h]),
            donor_opposition_losses=_opposition_loss(raw[shared,donor]),
            solo_s=float((t[b] if b<len(t) else t[-1])-t[a]),
            solo_min_digit_N=raw[solo,h,:5].min(0).tolist(),
            solo_peak_cone=cone[solo,h].max(0).tolist(),
            solo_peak_normal_N=raw[solo,h].max(0).tolist(),
            solo_mean_support_N=float(vertical[solo,h].mean()),
            solo_weight_error_N=float(abs(vertical[solo,h]-weight).max()),
            solo_min_clearance_mm=float(gap[solo].min()),
            solo_drift_mm=float(lift._length(center[solo]-center[a]).max()*1000.),
            solo_palm_motion_mm=float(lift._length(palm[solo,h]-palm[a,h]).max()*1000.),
            solo_donor_min_gap_mm=float(probes.min()), donor_distance_samples=len(probes),
            donor_contact_steps=int(contact[withdraw:b,donor].sum()),
            donor_peak_after_withdraw_N=float(raw[withdraw:b,donor].max()))
    return result


def _gates(r):
    w = r['weight_N']
    checks = dict(
        free_roll=r['direct_actuator_or_passive_wrench']<1e-10 and abs(r['mass_kg']-.11)<1e-9,
        support=r['support_error_N']<.001 and r['normal_error_N']<.001 and r['feedback_error_N']<.001,
        wrench=r['max_constraint_force_error_N']<1e-7 and r['max_constraint_torque_error_Nm']<1e-7,
        dynamics=r['balance_error_N']<LIMITS['balance_N']
                 and r['moment_balance_error_Nm']<r['moment_tolerance_Nm'],
        integration=r['max_position_step_error']<1e-8 and r['max_rotation_error_rad']<1e-8,
        collision=not r['unintended_pairs'] and not r['logged_unexpected'],
        penetration=r['penetration_mm']<=LIMITS['penetration_mm'],
        joint_limits=r['joint_overshoot_rad']<=LIMITS['joint_overshoot_rad'],
        control=not r['ctrl']['outside_limits'] and min(r['ctrl']['active_muscles'])>0
                and r['activation_excess']<=1e-8,
        table=abs(r['initial_clearance_mm'])<=LIMITS['initial_gap_mm']
              and abs(r['initial_bench_N']-w)<.02*w and r['initial_hand_peak_N']<1e-6
              and r['min_table_N']>=-1e-8 and not r['table_steps_after_hold'],
        clearance=r['min_clearance_mm']>=LIMITS['clearance_mm'],
        full_wrench_cone=r['hand_contact_dimensions']==[6] and r['max_friction_parameter_error']<1e-9
                         and r['max_full_cone_usage']<=1.+LIMITS['cone_tolerance'],
        slip_replay=r['max_jacobian_error_m_s']<1e-8 and r['slip_replay_error_mm']<.001,
        whole_trace_slip=max(r['max_slip_mm'])<=LIMITS['slip_mm']+1e-9,
        left_recontact=r['left_return_contact_s'] is not None,
        right_little_load=r['right']['solo_min_digit_N'][4]>=LIMITS['contact_N'],
        right_little_cone=r['right']['solo_peak_cone'][4]<=LIMITS['little_cone'])
    for side in Touch.sides:
        s = r[side]
        for name,ok in dict(
            shared=min(s['bilateral_share'])>=LIMITS['dual_fraction'],
            transfer=s['pre_release_share']>=LIMITS['receiver_fraction'],
            opposition=not s['receiver_opposition_losses'] and not s['donor_opposition_losses'],
            duration=s['solo_s']>=LIMITS['solo_s']-1e-9,
            support=s['solo_weight_error_N']<=w*LIMITS['solo_weight_error_fraction'],
            drift=s['solo_drift_mm']<=LIMITS['drift_mm'],
            palm=s['solo_palm_motion_mm']<=LIMITS['slip_mm'],
            donor_clear=not s['donor_contact_steps'] and s['donor_peak_after_withdraw_N']<=1e-8
                        and s['solo_donor_min_gap_mm']>=LIMITS['donor_gap_mm']).items():
            checks[side+'_'+name] = ok
    return [key for key,ok in checks.items() if not ok]


def free_span(t,raw,vertical,cone,speed,e,h):
    """From the very first unsupported step through approach, before the next touch."""
    donor=1-h
    end=e['return'] if h==0 else len(t)
    previous=np.flatnonzero(raw[:end,donor].max(1)>0.)
    if not previous.size:
        raise ValueError('Donor did not touch the roll')
    first=int(previous[-1]+1)
    following=np.flatnonzero(raw[end:,donor].max(1)>0.)
    last=int(end+following[0]) if following.size else len(t)
    if first>=last or first>e['final' if h else 'solo']:
        raise ValueError('Missing unsupported interval')
    take=slice(first,last)
    ratios=cone[take,h,:5]
    return dict(start_s=float(t[first]),end_s=float(t[last-1]),
                duration_s=float(t[last-1]-t[first]),steps=last-first,
                peak_cone=ratios.max(axis=0).tolist(),
                saturated_steps=(ratios>=1.-1.e-6).sum(axis=0).tolist(),
                min_normal_N=raw[take,h,:5].min(0).tolist(),
                peak_other_support_N=float(abs(vertical[take][:,[donor,2]]).max()),
                mean_vertical_N=float(vertical[take,h].mean()),
                slip_mm=(speed[take,h,:5].sum(0)*(t[1]-t[0])*1000.).tolist())

def audit(m,z,*,include_native=False):
    """Audit a single clock. Invalid models or malformed traces raise ValueError."""
    if hasattr(z,'files'):
        keys = ('q','v','t','raw','act','applied','ctrl','fb','slip_speed','support','unexpected')
        z = {k:z[k] for k in (*keys, *(name+'_start' for name in EVENTS))}
    ids = lift_replay._structure(m)
    dt, mass = float(m.opt.timestep), float(m.body_mass[ids[0]])
    weight = -mass*float(m.opt.gravity[2])
    touch = Touch(m,ids[1],dt)
    lift._check(touch.available.all(),'Missing hand channels')
    t,_,_,state,logged = lift_replay._trace(m,z,touch.available)
    e = _events(t,dt,z)
    n, q, v = len(t), state['q'], state['v']
    support = _input(z,'support',(n,3))
    speeds = _input(z,'slip_speed',(n,2,6))
    fb = _input(z,'fb',(n,2,6))
    lift._check(speeds.min()>=0 and fb.min()>=0,'Negative speed or filtered load')
    center,_,_,gap,_ = lift._roll(m,mj.MjData(m),q)
    r,raw,speed,cone,force,contact,palm,clearance = _native(m,state,t,ids,touch,e)
    vertical = force[:,:,2]
    residual = mass*(np.diff(v[:,-6:-3],axis=0)/dt-m.opt.gravity)-force[:-1].sum(1)
    slip = speed.sum(0)*dt*1000.
    filtered = touch.alpha*raw
    filtered[1:] += (1.-touch.alpha)*fb[:-1]
    start = e['return']
    recontact = np.flatnonzero(raw[start:e['regrip']+1,1,:5].max(1)>=LIMITS['contact_N'])
    warm = (t>=.4) & (t<min(.8,t[e['lift']]))
    if not warm.any():
        warm = t<t[e['lift']]*.5
    limited = m.jnt_limited.astype(bool) & (m.jnt_type==mj.mjtJoint.mjJNT_HINGE)
    lo,hi = m.jnt_range[limited].T
    angles = q[:,m.jnt_qposadr[limited]]
    act = state['act']
    r.update(dt_s=dt, steps=n, mass_kg=mass, weight_N=weight, events_s={k:float(t[i]) for k,i in e.items()},
             channels=list(Touch.channels), hand_order=list(Touch.sides),
             initial_clearance_mm=float(gap[0]), initial_bench_N=float(vertical[warm,2].mean()),
             initial_hand_peak_N=float(raw[warm].max()), min_table_N=float(vertical[:,2].min()),
             min_clearance_mm=float(gap[e['hold']:].min()),
             table_steps_after_hold=int(contact[e['hold']:,2].sum()),
             support_error_N=float(abs(support-vertical).max()), normal_error_N=float(abs(logged-raw).max()),
             feedback_error_N=float(abs(filtered-fb).max()), balance_error_N=float(lift._length(residual).max()),
             slip_replay_error_mm=float(abs(speeds-speed).sum(0).max()*dt*1000.),
             whole_trace_surface_slip_mm=slip.tolist(), max_slip_mm=slip.max(1).tolist(),
             whole_trace_peak_cone=cone.max(0).tolist(), logged_unexpected=int(z['unexpected']),
             left_return_contact_s=float(t[start+recontact[0]]) if recontact.size else None,
             joint_overshoot_rad=float(np.maximum(lo-angles,angles-hi).max(initial=0.)),
             ctrl=lift._control(m,state['ctrl'],e['lift']),
             activation_excess=float(max(0.,-act.min(initial=0.),act.max(initial=0.)-1.)))
    r.update(_handoffs(e,t,dt,weight,raw,cone,vertical,contact,palm,clearance,center,gap))
    r['failures'] = _gates(r)
    for h,side in enumerate(Touch.sides):
        try:
            span=free_span(t,raw,vertical,cone,speed,e,h)
        except ValueError as error:
            r[side]['free_span']=None
            r[side]['free_span_error']=str(error)
            r['failures'].append(side+'_continuous_free_span')
            continue
        r[side]['free_span']=span
        if span['peak_other_support_N']>1.e-8 or span['duration_s']<LIMITS['solo_s']:
            r['failures'].append(side+'_continuous_free_span')
        if h==0 and (span['peak_cone'][4]>LIMITS['little_cone'] or
                     span['min_normal_N'][4]<LIMITS['contact_N']):
            r['failures'].append('right_little_during_release_and_approach')
    if include_native:
        return r,t,e,raw,speed,cone
    return r
