"""Post-solve verification for the complete floating-body run."""
import wbc_model as wm
import wbc_audit as audit
from wbc_drive import m,d,mj,fv,av,dv,np,qidx
def replay(z):
    # Inverse dynamics residuals recomputed independently from sampled states
    # via recursive Newton-Euler, without reusing the forward-solve matrix.
    buf=mj.MjData(m)
    m.dof_armature[dv]=wm.armatures(m)
    loads=z['body_ext'].copy()
    loads[:,dv]+=z['body_motor']
    speed=z['body_v'][:,fv]
    loss=m.dof_frictionloss[fv]*np.tanh(speed/.07)+m.dof_damping[fv]*speed
    loads[:,fv]+=z['finger_trace'][:,2]-loss
    rne=np.zeros(m.nv)
    for k in range(len(loads)):
        buf.qpos[:]=z['body_q'][k]
        buf.qvel[:]=z['body_v'][k]
        buf.qacc[:]=z['body_acc'][k]
        mj.mj_kinematics(m,buf)
        mj.mj_comPos(m,buf)
        mj.mj_comVel(m,buf)
        mj.mj_rne(m,buf,1,rne)
        loads[k]+=wm.foot_jac(m,buf).T@z['body_wrench'][k].ravel()-rne-m.dof_armature*buf.qacc
    return np.max(abs(loads),axis=0)
def assess(z):
    result=audit.audit(z,m)
    dt=float(z['dt'])
    expected=round(32.12/dt)+1
    sole=z['sole_trace']
    assert np.array_equal(sole[round(.12/dt)::round(.002/dt)],z['body_wrench'])
    # Feet are in rigid sticking contact. At each dynamics step check the full
    # wrench in the fixed stance frame as well as the moving frame replay test.
    for j,vtx in enumerate(wm.local_soles(m)):
        w=sole[:,j]
        margin=audit.margins(vtx,w[:,[4,3]]*[-1.,1.]/w[:,2:3])
        mu,_=audit._friction(vtx,w) if margin.min()>0 else (np.ones(1)*1e6,None)
        result['feet'][j].update(all_steps_min_margin_mm=float(margin.min()*1000),
            all_steps_min_N=float(w[:,2].min()),all_steps_required_mu=float(mu.max()))
    residual=replay(z)
    primary=z['wbc_updates']
    ix=np.arange(expected)[::round((1./float(z['policy_hz']))/dt)]
    assert np.array_equal(ix,primary[:,0])
    sel=ix>=round(.12/dt)
    k=np.rint((ix[sel]*dt-.12)*500).astype(int)
    policy_error=np.max(abs(primary[sel,1:30]-z['body_motor'][k]))
    qerror=z['arm_ref']-z['body_q'][:,av+1]
    stats=z['body_peaks']
    report=dict(servo_steps=int(z['body_steps']),policy_hz=float(z['policy_hz']),
        policy_updates=int(sel.sum()),settle_updates=int((~sel).sum()),max_applied_policy_error_Nm=float(policy_error),
        max_body_torque_fraction=float(stats[0]),max_arm_tracking_error_rad=float(abs(qerror).max()),
        max_joint_accel_rad_s2=float(stats[6]), max_joint_speed_rad_s=float(stats[7]),
        max_base_translation_mm=float(stats[4]*1000),max_balance_adjustment_Nm=float(stats[9]),
        max_dynamics_residual=float(stats[1]),max_stance_acceleration_residual=float(stats[2]),
        max_rne_residual=float(residual.max()),max_root_rne_residual=float(residual[:6].max()),
        min_normal_N=float(z['body_min'][0]),min_body_limit_margin_rad=float(z['body_min'][-1]),
        push_N=float(z['push']),foot_checks=result)
    flags=dict(support=result['pass'] and len(sole)==expected and all(foot['all_steps_min_margin_mm']>=1. and
        foot['all_steps_min_N']>0. and foot['all_steps_required_mu']<.8 for foot in result['feet']),
        equilibrium=residual.max()<2e-6 and stats[1]<1e-7 and stats[2]<1e-7,
        coupled=stats[0]<1. and stats[7]<8 and stats[6]<110 and z['body_min'][-1]>0 and
            np.array_equal(z['q'],z['body_q'][:,qidx]) and np.linalg.norm(qerror,axis=0).min()>0 and abs(qerror).max()<.01,
        policy=policy_error<1e-7 and z['body_steps']==expected and np.isfinite(primary).all())
    return report,flags

