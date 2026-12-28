"""Double-support waist and hip coordination. Only reference commands are changed."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation


def ramp(t):
    s = np.clip(t, 0., 1.)
    return s**3 * (10. + s*(-15. + 6.*s))


def posture(t, reach, sway, wrap=0., finish=0., flow=0., balance=0.):
    """Local pelvis translation, pelvis roll and the three waist joints in SI."""
    t = np.asarray(t)
    def pulse(a,b,c,d):
        return ramp((t-a)/(b-a))*ramp((d-t)/(d-c))
    # During the two-handed set-down, rotate about the waist roll pivot.
    # The counter-rotation lets the hand controller keep its world frame.
    shift = sway*(pulse(21.15,22.9,23.45,25.4) - .50*pulse(21.,21.65,21.72,22.7))
    if wrap:
        for start,sign in ((5.75,-1.), (7.75,1.), (9.75,-1.), (11.75,1.)):
            shift += wrap*sign*pulse(start,start+.83,start+1.10,start+1.92)
    # Transfer weight after the right hand has rolled away. Finish
    # following the remaining arc as the two feet stay planted.
    if finish:
        shift -= finish*pulse(12.32,13.47,13.86,15.35)
    roll = np.deg2rad(3.8)*shift
    # Follow the pressing hand. Bend both knees and bring the chest
    # forward. Recover as the hand clears the wrapped forearm.
    lean = reach*pulse(25.42,27.34,28.11,30.78)
    turn = reach*pulse(25.50,26.68,27.02,28.74)
    base=np.column_stack((-.014*lean, .035*np.sin(roll)-.009*turn,
                            .035*(1.-np.cos(roll))-.012*lean,
                            roll, -np.deg2rad(2.8)*turn, -roll, np.deg2rad(5.2)*lean))

    if flow:
        # Roll changes hands twice each turn. Let the centre of support
        # travel towards the carrier and let the chest follow reel reach.
        # The quarter-cycle phase between turn and reach avoids a stop
        # or a reversal of the whole trunk between handoffs.
        w=flow*pulse(4.55,5.58,13.61,15.6)
        angle=(t-7.92)*(.5*np.pi)
        near=np.cos(angle)
        reach_fraction=.5+.5*near
        carrier=np.sin(angle+.19)
        tilt=np.deg2rad(2.35)*carrier*w
        base+=np.column_stack((
            (.001+.008*reach_fraction)*w,
            .008*carrier*w,
            -(.004+.007*reach_fraction)*w,
            tilt,
            np.deg2rad(1.85)*w*np.sin(angle-.12),
            -tilt*.80,
            np.deg2rad(.7+3.2*reach_fraction)*w))
        if balance:
            # With one elbow almost extended, counter-shift the pelvis.
            # Use the G1 trunk height to stay near the shoulder workspace.
            pitch=np.deg2rad(.70+2.50*reach_fraction)*w
            shoulder=np.column_stack((
                -.23778*np.sin(pitch)+.0012*w,
                .035*np.sin(tilt),
                .035*(1.-np.cos(tilt))+.23778*(1.-np.cos(pitch))-.0015*w,
                tilt, np.deg2rad(.32)*w*np.sin(angle-.12), -tilt, pitch))
            base+=balance*(shoulder-base)*(w!=0.)[:,None]
    return base


def compensate(m, initial, ids, nominal, delta, seeds=None):
    """Plan arm offsets for the two wrist frames before integrating the plant."""
    import mujoco as mj
    ref=mj.MjData(m)
    buf=mj.MjData(m)
    out=np.zeros((len(delta),14))
    pj,rj=np.empty((2,3,m.nv))
    wrists=[m.body(side+'_wrist_yaw_link').id for side in ('right','left')]
    ref.qpos[:]=initial
    for i,p in enumerate(delta):
        if not np.any(p): continue
        ref.qpos[ids]=nominal[i]
        mj.mj_kinematics(m,ref)
        buf.qpos[:]=ref.qpos
        buf.qpos[:3]+=p[:3]
        buf.qpos[3:7]=[np.cos(.5*p[3]),np.sin(.5*p[3]),0.,0.]
        buf.qpos[19:22]+=p[4:]
        if seeds is not None:
            buf.qpos[ids]+=seeds[i]
        for side,wrist in enumerate(wrists):
            use=slice(side*7,side*7+7)
            arm=ids[use]
            for _ in range(25):
                mj.mj_kinematics(m,buf)
                mj.mj_comPos(m,buf)
                R=ref.xmat[wrist].reshape(3,3)@buf.xmat[wrist].reshape(3,3).T
                err=np.r_[ref.xpos[wrist]-buf.xpos[wrist],Rotation.from_matrix(R).as_rotvec()]
                if abs(err).max()<1.e-10: break
                mj.mj_jacBody(m,buf,pj,rj,wrist)
                J=np.vstack((pj,rj))[:,arm-1]
                # Guard against a large elbow step near full extension.
                step=J.T@np.linalg.solve(J@J.T+2.e-6*np.eye(6),err)
                buf.qpos[arm]+=step*min(1.,.11/max(abs(step)))
            if abs(err).max()>1.e-7:
                raise ValueError('posture wrist reach')
            out[i,use]=buf.qpos[arm]-nominal[i,use]
    return out


def prepare(drive, m, ctrl, arm_ids):
    """Feed the references through the existing torque and foot-constrained WBC."""
    dt=drive.dt
    t=np.arange(len(drive.nom))*dt-.12
    reach,sway,wrap=ctrl.body_reach,ctrl.body_sway,ctrl.body_wrap
    flow=ctrl.body_flow
    balance=getattr(ctrl,'body_balance',0.)
    pose=posture(t,reach,sway,wrap,ctrl.body_finish,flow,balance)
    velocity=np.diff(pose,axis=0,prepend=pose[:1])/dt
    acc=np.diff(velocity,axis=0,append=velocity[-1:])/dt
    k=drive.controller.posture
    drive.controller.posture_ff=acc+1.85*k*velocity+k*k*pose
    # Compensate for the lean during pressing. Counter-rotated poses
    # already keep the thorax stationary and need no arm compensation.
    if reach or flow:
        step=round(.01/dt)
        ix=np.arange(0,len(t),step)
        adjust=compensate(m,drive.controller.initial,arm_ids,drive.nom[ix],posture(t[ix],reach,0.,flow=flow,balance=balance))
        if ctrl.body_smooth:
            # Limit elbow redundancy drift during extension. Start the
            # second IK solve near the locally averaged posture and
            # re-impose BOTH wrist frames at every knot.
            from scipy.ndimage import gaussian_filter1d
            seed=gaussian_filter1d(adjust,ctrl.body_smooth*.1,axis=0)
            use=(t[ix]>4.55)&(t[ix]<15.60)
            adjust[use]=compensate(m,drive.controller.initial,arm_ids,drive.nom[ix[use]],
                                   posture(t[ix[use]],0.,0.,flow=flow,balance=balance),seeds=seed[use])
        if getattr(ctrl,'body_map',0.):
            # Re-express the closed-loop part of each wrist command in
            # the new shoulder frame. Leave finger commands unchanged.
            use=(t[ix]>=4.50)&(t[ix]<=15.65)
            times=t[ix[use]]
            maps=transfer_map(m,drive.controller.initial,arm_ids,drive.nom[ix[use]],adjust[use],
                              posture(times,0.,0.,flow=flow,balance=balance))
            drive.feedback_first=int(ix[use][0])
            drive.feedback_stop=int(ix[use][-1])
            period=t[drive.feedback_first:drive.feedback_stop]
            drive.feedback_map=ctrl.body_map*CubicSpline(times,maps,bc_type='clamped')(period)
        extra=CubicSpline(t[ix],adjust,bc_type='clamped')(t)
        extra[(t<=4.55)|((t>=15.60)&(t<=25.42))|(t>=30.78)]=0.
        drive.arm_shift=extra
        drive.nom=drive.nom+extra
        drive.vel=np.diff(drive.nom,axis=0,prepend=drive.nom[:1])/dt
        drive.acc=np.diff(drive.vel,axis=0,append=drive.vel[-1:])/dt


def transfer_map(m, initial, ids, nominal, shifts, poses):
    import mujoco as mj
    wrists=[m.body(side+'_wrist_yaw_link').id for side in ('right','left')]
    buf=mj.MjData(m)
    pj,rj=np.empty((2,3,m.nv))
    def wrist_jac(p,q):
        buf.qpos[:]=initial
        buf.qpos[ids]=q
        buf.qpos[:3]+=p[:3]
        buf.qpos[3:7]=[np.cos(.5*p[3]),np.sin(.5*p[3]),0.,0.]
        buf.qpos[19:22]+=p[4:]
        mj.mj_kinematics(m,buf)
        mj.mj_comPos(m,buf)
        js=[]
        for side,wrist in enumerate(wrists):
            mj.mj_jacBody(m,buf,pj,rj,wrist)
            js.append(np.vstack((pj,rj))[:,ids[7*side:7*(side+1)]-1])
        return np.stack(js)
    out=np.zeros((len(poses),2,7,7))
    for i,(arm,shift,pose) in enumerate(zip(nominal,shifts,poses,strict=True)):
        if not np.any(pose):continue
        ref=wrist_jac(np.zeros(7),arm)
        J=wrist_jac(pose,arm+shift)
        JT=J.transpose(0,2,1)
        out[i]=JT@np.linalg.solve(J@JT+2.e-8*np.eye(6),ref-J)
    return out
