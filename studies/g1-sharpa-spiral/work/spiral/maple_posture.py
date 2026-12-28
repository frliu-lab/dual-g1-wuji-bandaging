"""Double-support waist and hip coordination. Only reference commands are changed."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation


def ramp(t):
    s = np.clip(t, 0., 1.)
    return s**3 * (10. + s*(-15. + 6.*s))


def posture(t, reach, sway, wrap=0., finish=0.):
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
    return np.column_stack((-.014*lean, .035*np.sin(roll)-.009*turn,
                            .035*(1.-np.cos(roll))-.012*lean,
                            roll, -np.deg2rad(2.8)*turn, -roll, np.deg2rad(5.2)*lean))


def compensate(m, initial, ids, nominal, delta):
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
        for side,wrist in enumerate(wrists):
            use=slice(side*7,side*7+7)
            arm=ids[use]
            for _ in range(7):
                mj.mj_kinematics(m,buf)
                mj.mj_comPos(m,buf)
                R=ref.xmat[wrist].reshape(3,3)@buf.xmat[wrist].reshape(3,3).T
                err=np.r_[ref.xpos[wrist]-buf.xpos[wrist],Rotation.from_matrix(R).as_rotvec()]
                if abs(err).max()<1.e-10: break
                mj.mj_jacBody(m,buf,pj,rj,wrist)
                J=np.vstack((pj,rj))[:,arm-1]
                buf.qpos[arm]+=J.T@np.linalg.solve(J@J.T+1.e-10*np.eye(6),err)
            if abs(err).max()>1.e-7:
                raise ValueError('posture wrist reach')
            out[i,use]=buf.qpos[arm]-nominal[i,use]
    return out


def prepare(drive, m, ctrl, arm_ids):
    """Feed the references through the existing torque and foot-constrained WBC."""
    dt=drive.dt
    t=np.arange(len(drive.nom))*dt-.12
    reach,sway,wrap=ctrl.body_reach,ctrl.body_sway,ctrl.body_wrap
    pose=posture(t,reach,sway,wrap,ctrl.body_finish)
    velocity=np.diff(pose,axis=0,prepend=pose[:1])/dt
    acc=np.diff(velocity,axis=0,append=velocity[-1:])/dt
    k=drive.controller.posture
    drive.controller.posture_ff=acc+1.85*k*velocity+k*k*pose
    # Compensate for the lean during pressing. Counter-rotated poses
    # already keep the thorax stationary and need no arm compensation.
    if reach:
        step=round(.01/dt)
        ix=np.arange(0,len(t),step)
        adjust=compensate(m,drive.controller.initial,arm_ids,drive.nom[ix],posture(t[ix],reach,0.))
        extra=CubicSpline(t[ix],adjust,bc_type='clamped')(t)
        extra[(t<=25.42)|(t>=30.78)]=0.
        drive.arm_shift=extra
        drive.nom=drive.nom+extra
        drive.vel=np.diff(drive.nom,axis=0,prepend=drive.nom[:1])/dt
        drive.acc=np.diff(drive.vel,axis=0,append=drive.vel[-1:])/dt
