"""Independent checks of a free, unactuated bandage roll in MuJoCo.

Inputs are pre-step states. The sparse force audit uses fresh dynamics
solves. The full-clock audit uses a collision pass and momentum bounds,
without treating per-channel normal loads as measured force vectors.
"""
import mujoco as mj
import numpy as np

if __package__:
    from .sense import Touch
else:
    from sense import Touch


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _structure(m):
    """Exclude alternate force paths in this single-free-body task."""
    body = m.body('roll').id
    roll, table = m.geom('bandage').id, m.geom('bench').id
    free = np.flatnonzero(m.jnt_type == mj.mjtJoint.mjJNT_FREE)
    _require(len(free) == 1 and m.jnt_bodyid[free[0]] == body and
             m.jnt_qposadr[free[0]] == m.nq-7 and m.jnt_dofadr[free[0]] == m.nv-6 and
             m.body_parentid[body] == 0 and not np.any(m.body_parentid == body),
             'Expected one terminal free roll with no child supports')
    joint = int(free[0])
    _require(m.geom_bodyid[roll] == body and m.geom_type[roll] == mj.mjtGeom.mjGEOM_CYLINDER
             and m.geom_type[table] == mj.mjtGeom.mjGEOM_BOX
             and m.body_weldid[m.geom_bodyid[table]] == 0, 'Unexpected roll or table')
    _require(np.linalg.norm(m.body_ipos[body]) < 1e-10 and m.body_mass[body] > 0,
             'Requires a free joint at the roll centre of mass')
    _require(np.allclose(m.opt.gravity, [0,0,-9.81], rtol=0., atol=1e-9)
             and not (m.opt.disableflags & mj.mjtDisableBit.mjDSBL_GRAVITY)
             and m.body_gravcomp[body] == 0., 'Gravity missing, changed or compensated')
    _require(not m.jnt_limited[joint] and not m.jnt_stiffness[joint]
             and not m.dof_armature[-6:].any() and not m.dof_frictionloss[-6:].any()
             and not m.dof_damping[-6:].any() and not m.opt.density
             and not m.opt.viscosity, 'Unexpected roll inertia, damping or passive supports')
    # The bilateral model has only arm-joint equalities. Reject a weld,
    # connect, tendon equality or an equality target even when deactivated.
    _require(np.all(m.eq_type == mj.mjtEq.mjEQ_JOINT)
             and not np.any(m.eq_obj1id == joint) and not np.any(m.eq_obj2id == joint),
             'Unverified equality coupling')
    _require(not m.nplugin and not m.nflex and not m.nmocap,
             'Unexpected plugin, deformable attachment or mocap support')
    _require(m.opt.integrator in (mj.mjtIntegrator.mjINT_EULER,
                                  mj.mjtIntegrator.mjINT_IMPLICIT,
                                  mj.mjtIntegrator.mjINT_IMPLICITFAST),
             'Expected a semi-implicit position update')
    for kind, obj in zip(m.wrap_type, m.wrap_objid):
        if kind == mj.mjtWrap.mjWRAP_JOINT:
            _require(obj != joint, 'Tendon drives roll')
        elif kind == mj.mjtWrap.mjWRAP_SITE:
            _require(m.site_bodyid[obj] != body, 'Tendon anchored to roll')
        elif kind in (mj.mjtWrap.mjWRAP_SPHERE, mj.mjtWrap.mjWRAP_CYLINDER):
            _require(m.geom_bodyid[obj] != body, 'Tendon routed over roll')
    for kind, (obj, _) in zip(m.actuator_trntype, m.actuator_trnid):
        _require(kind == mj.mjtTrn.mjTRN_TENDON or
                 (kind in (mj.mjtTrn.mjTRN_JOINT, mj.mjtTrn.mjTRN_JOINTINPARENT)
                  and obj != joint), 'Unverified actuator path')
    return body, roll, table


def _trace(m, z, available):
    dt = float(m.opt.timestep)
    t = np.asarray(z['t'], float)
    n = len(t)
    _require(t.shape == (n,) and n >= 61 and np.isfinite(t).all() and
             np.allclose(np.diff(t), dt, rtol=0., atol=1e-9), 'Invalid simulation clock')
    lift, hold = float(z['lift_start']), float(z['hold_start'])
    _require(t[0]-dt*1e-6 <= lift < hold <= t[-2]+dt*1e-6, 'Missing lift or hold interval')
    values = {}
    for k, size in [('q', m.nq), ('v', m.nv), ('act', m.na),
                    ('ctrl', m.nu), ('applied', m.nv)]:
        a = np.asarray(z[k])
        _require(a.shape == (n, size) and np.isfinite(a).all(), 'Invalid trace '+k)
        values[k] = a
    _require(not values['applied'][:, -6:].any(), 'Applied force or torque on roll')
    quat_norm = np.linalg.norm(values['q'][:, -4:], axis=1)
    _require(np.max(abs(quat_norm-1.)) < 1e-6, 'Invalid free-joint orientation')
    raw = np.asarray(z['raw'], float)
    _require(raw.shape == (n,2,6) and np.isfinite(raw[:,available]).all()
             and (raw[:,available] >= 0).all()
             and np.all(np.isnan(raw[:,~available]) | (raw[:,~available] == 0)),
             'Invalid hand loads')
    return t, lift, hold, values, np.nan_to_num(raw)


def _sample(t, lift, hold):
    # Reserve samples on both sides of task transitions. Each sample
    # has a recorded successor for a contact impulse check.
    idx = np.linspace(0,len(t)-2,90,dtype=int)
    edges = np.searchsorted(t,[lift, hold])[:,None] + np.arange(-2,3)
    steady = np.linspace(np.searchsorted(t,hold),len(t)-2,16,dtype=int)
    return np.unique(np.r_[idx,edges.ravel(),steady].clip(0,len(t)-2))


def _contacts(m, body, roll, table, data, channels, solve):
    # MuJoCo contact normals point from geom1 to geom2. The contact
    # wrench in the local frame acts on geom2. Rows are right, left,
    # table and all other sources respectively.
    for i,c in enumerate(data.contact):
        a, b = int(c.geom1), int(c.geom2)
        if m.geom_bodyid[b] == body:
            obj, other, sign = b, a, 1.
        elif m.geom_bodyid[a] == body:
            obj, other, sign = a, b, -1.
        else:
            continue
        if obj != roll:
            group = 3
        elif other in channels:
            group = channels[other][0]
        else:
            group = 2 if other == table else 3
        if solve:
            if c.efc_address < 0:
                continue
            wrench = np.empty(6)
            mj.mj_contactForce(m,data,i,wrench)
            yield group, sign * (wrench[:3] @ c.frame.reshape(3,3))
        elif c.dist <= c.includemargin:
            yield group, (other, c, sign)


def replay(m,z):
    """Return JSON-safe measurements. Invalid model/trace structure raises ValueError.

    Positive vertical contributions act upwards on the roll. Means are
    calculated over sparse force probes. The impulse bound and geometry
    checks cover the native recording clock, including unsampled states.
    """
    body, roll, table = _structure(m)
    dt, mass = float(m.opt.timestep), float(m.body_mass[body])
    gravity = m.opt.gravity.copy()
    touch = Touch(m, roll, dt, tau=0.)
    channels = touch.channel_by_geom
    t,lift,hold,values,raw = _trace(m,z,touch.available)
    q, v = values['q'], values['v']
    lift -= 1e-6*dt
    hold -= 1e-6*dt
    idx = _sample(t,lift,hold)
    data = mj.MjData(m)
    forces = np.zeros((len(idx),4,3))
    raw_error, balance, constraint, impulse = [], [], [], []
    for k,i in enumerate(idx):
        mj.mj_resetData(m,data)
        data.time = t[i]
        data.qpos[:] = q[i]
        data.qvel[:] = v[i]
        data.act[:] = values['act'][i]
        data.ctrl[:] = values['ctrl'][i]
        data.qfrc_applied[:] = values['applied'][i]
        mj.mj_forward(m,data)
        _require(not data.warning.number.any() and np.isfinite(data.qacc).all(),
                 'Replay dynamics warning')
        _require(not np.any(data.xfrc_applied[body]) and
                 np.max(abs(data.qfrc_actuator[-6:])) < 1e-10 and
                 np.max(abs(data.qfrc_passive[-6:])) < 1e-10,
                 'Unexpected external, passive or active forces on roll')
        touch.update(data)
        raw_error.append(np.max(abs(np.nan_to_num(touch.raw)-raw[i])))
        for group, force in _contacts(m, body, roll, table, data, channels, True):
            forces[k,group] += force
        resultant = forces[k].sum(axis=0)
        constraint.append(np.linalg.norm(resultant-data.qfrc_constraint[-6:-3]))
        net = resultant + mass*gravity
        balance.append(np.linalg.norm(net-mass*data.qacc[-6:-3]))
        impulse.append(np.linalg.norm(net*dt-mass*(v[i+1,-6:-3]-v[i,-6:-3])))
    _require(np.isfinite(forces).all(), 'Nonfinite solved contact force')

    # Geometry-only pass on every pre-step state. Unlike the sparse
    # forward solves it needs no muscle evaluations or contact impulses.
    # A summed normal channel can distribute its load over several points.
    # Bound each component by the envelope of their friction cones.
    n = len(t)
    bench = np.zeros(n, bool)
    unknown = np.zeros(n, bool)
    clearance = np.empty(n)
    rotation_error = np.empty(n-1)
    rotvec = np.empty(3)
    contacts = []
    records = []
    for i in range(n):
        data.qpos[:] = q[i]
        mj.mj_kinematics(m,data)
        mj.mj_collision(m,data)
        normal = data.geom_xmat[table].reshape(3,3)[:,2]
        axis = data.geom_xmat[roll].reshape(3,3)[:,2]
        cosine = abs(normal @ axis)
        radius,half = m.geom_size[roll,:2]
        extent = radius*np.sqrt(max(0.,1.-cosine**2)) + half*cosine
        clearance[i] = ((data.geom_xpos[roll]-data.geom_xpos[table]) @ normal
                        - m.geom_size[table,2] - extent)
        for group, (other,c,sign) in _contacts(m,body,roll,table,data,channels,False):
            if group == 2:
                bench[i] = True
            elif group == 3:
                unknown[i] = True
            else:
                channel = channels[other][1]
                mu = max(c.friction[0],c.friction[1]) if c.dim>1 else 0.
                contacts.append((i,group,channel))
                records.append((sign*c.frame[0],sign*c.frame[1],sign*c.frame[2],mu))
        if i+1 < n:
            mj.mj_integratePos(m,data.qpos,v[i+1],dt)
            mj.mju_subQuat(rotvec,data.qpos[-4:],q[i+1,-4:])
            rotation_error[i] = np.linalg.norm(rotvec)
    lower = np.full((n,2,6,3),np.inf)
    upper = np.full_like(lower,-np.inf)
    if records:
        keys = tuple(np.asarray(contacts).T)
        c = np.asarray(records)
        spread = c[:,3,None]*np.sqrt(np.maximum(0.,1.-c[:,:3]**2))
        np.minimum.at(lower,keys,c[:,:3]-spread)
        np.maximum.at(upper,keys,c[:,:3]+spread)
    absent = np.isinf(lower[...,0])
    orphan = float(raw[absent].max(initial=0.))
    lower[absent] = upper[absent] = 0.
    low = (lower*raw[...,None]).sum(axis=(1,2))
    high = (upper*raw[...,None]).sum(axis=(1,2))
    needed = mass*(np.diff(v[:,-6:-3],axis=0)-gravity*dt)
    excess = np.maximum(0.,np.maximum(needed-high[:-1]*dt,low[:-1]*dt-needed))
    air = ~(bench[:-1]|unknown[:-1])
    position = np.diff(q[:,-7:-4],axis=0)-dt*v[1:,-6:-3]
    held = t>=hold
    support = forces[held[idx],:,2]
    vertical = {}
    for phase,mask in [('prelift', t[idx]<lift), ('lifting', (t[idx]>=lift)&(t[idx]<hold)),
                       ('held',held[idx])]:
        mean = forces[mask,:,2].mean(axis=0) if mask.any() else None
        vertical[phase] = None if mean is None else dict(zip(
            ('right','left','bench','other'),mean.tolist()))
    other_max = float(np.linalg.norm(forces[:,3],axis=1).max())
    return dict(roll_free=True, roll_equality_count=0, gravity_m_s2=gravity.tolist(),
                mass_kg=mass, weight_N=float(-mass*gravity[2]),
                sampled_vertical_mean_N=vertical,
                prelift_bench_peak_N=float(forces[t[idx]<lift,2,2].max(initial=0.)),
                replayed_states=len(idx), hold_replayed_states=len(support),
                max_replay_error_N=float(max(raw_error)),
                max_balance_error_N=float(max(balance)),
                max_constraint_error_N=float(max(constraint)),
                max_impulse_error_Ns=float(max(impulse)),
                max_position_error_m=float(np.linalg.norm(position,axis=1).max()),
                max_rotation_error_rad=float(rotation_error.max()),
                full_clock_intervals=n-1, airborne_intervals=int(air.sum()),
                max_airborne_impulse_bound_excess_Ns=float(excess[air].max(initial=0.)),
                max_orphan_channel_N=orphan,
                hold_right_mean_N=float(support[:,0].mean()),
                hold_left_mean_N=float(support[:,1].mean()),
                hold_right_min_N=float(support[:,0].min()),
                hold_left_min_N=float(support[:,1].min()),
                hold_bench_max_N=float(abs(support[:,2]).max()),
                hold_min_gap_mm=float(1000.*clearance[held].min()),
                hold_two_hands_fraction=float(np.mean((support[:,:2]>0.).all(axis=1))),
                hold_table_contact_steps=int(bench[held].sum()),
                table_contact_steps=int(bench.sum()),
                other_support_max_N=other_max,
                other_contact_steps=int(unknown.sum()),
                no_other_support=bool(not unknown.any() and not bench[held].any()
                                      and other_max == 0. and not support[:,2].any()))
