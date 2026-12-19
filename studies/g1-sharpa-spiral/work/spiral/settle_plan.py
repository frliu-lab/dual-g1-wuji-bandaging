"""Create thumb-to-palm clearance at the command level, before dynamics."""
import numpy as np

def quintic(x):
    u=np.clip(x,0.,1.)
    return u*u*u*(10.+u*(-15.+6.*u))

def reserve(nom,clock,kinematics,turn,*,start=29,arm_weight=.64):
    """Turn is an angular offset in degrees for thumb CMC AA.
    Correct all three planned pad centres, leaving this angle fixed.
    """
    if not (start in (0,29) and .1<=arm_weight<=2. and np.isfinite(turn).all()
            and np.shape(turn)==clock.shape and np.max(abs(turn))<=3.):
        raise ValueError('clearance parameters')
    weights=np.r_[np.full(7,arm_weight),np.ones(13)]
    weights[8]=0.
    sl=slice(start,start+20)
    for j in np.flatnonzero(turn):
        q=nom[j]
        pads=kinematics(q,False).copy()
        q[start+8]+=np.deg2rad(turn[j])
        for _ in range(6):
            current,J=kinematics(q,True)
            delta=(pads-current).ravel()
            if np.linalg.norm(delta)<1e-10:break
            step=np.linalg.lstsq(J[:,:20]*weights,delta,rcond=1.e-8)[0]
            q[sl]+=weights*step
        else:raise ValueError('finger projection did not converge')

def prepare(nom,times,left_tripod,ctrl):
    t=times
    turn=-ctrl.thumb_margin*quintic((t-10.15)/.24)*quintic((10.86-t)/.255)
    reserve(nom,t,left_tripod,turn,arm_weight=ctrl.arm_weight or .64)

