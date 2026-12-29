"""Shared-load handoff on the same free body, contact law and muscles as alternate.py."""
import numpy as np
import mujoco as mj
from alternate import Alternate, DAMPING, DT_CONTROL, run as simulate
from alternate_fit import DIR as PREVIOUS
from lift_plan import arm, CENTER, TRAVEL, stock, palm
from muscle import smooth

DIR = PREVIOUS.parent/'shared'
DIR.mkdir(exist_ok=True)

# Residuals for the synchronized return, expressed in mN m and mrad.
CATCH = np.array([1.9712124006283722, 0.948075487785701, 4.48655996760117, -5.853012798594681, 1.2739002292581927, -14.70107491404996, -2.76724361721617])
# Additional little-finger force components (N), opening time and duration (s),
# and final opening offsets for abduction, MCP, PIP and DIP (mrad).
RELEASE = np.array([0.04469603162706185, 0.22060519867975098, 0.3401485185184356, 0.4807423000381773, 0.2005436408801243, -12.712162969193367, -102.4213941774382, -35.19306790598109, -8.155412723734647])


def wrist_offset(plan):
    """Linearize the nominal arm IK at the lifted pose in the mirrored arm frame."""
    m, d = stock()
    q = plan['arm_q'][-1]
    d.qpos[:20] = q
    mj.mj_kinematics(m,d)
    P,A = palm(d)
    centre = CENTER + [0.,0.,TRAVEL]
    offset = A.T @ (centre-P)
    def solve(dx):
        pose, err = arm(m,d,centre+dx*.001,A,offset,q)
        if np.linalg.norm(err)>.2:
            raise ValueError('return wrist IK')
        return pose
    jac = np.array([(solve(x)-solve(-x))*.5 for x in np.eye(3)])
    return np.array([1.15,.10,.40]) @ jac


def pulse(t, start, rise, stop, fall):
    return smooth((t-start)/rise)*(1.-smooth((t-stop)/fall))


class Shared(Alternate):
    def __init__(self,m,ids,p):
        super().__init__(m,ids,p)
        self.step = .43
        self.offset = wrist_offset(p)
        self.moment = np.zeros(3)
        self.rot = np.zeros((3,m.nv))

    def tactile_moment(self,moment,dt):
        # Sum of the fingertip contact couples on the roll, in world coordinates.
        self.moment += (-np.expm1(-dt/.007))*(moment-self.moment)

    def joints(self,t):
        q = super().joints(t)
        ret = self.timers[0]
        if ret>0:
            q[20:] += pulse(t-ret,.65,.41,1.53,1.25)*self.offset
        return q

    def load_adjustment(self,t,h):
        # Balance the returning hand as the departing digits finish unloading.
        if h==0:
            return self.add
        mix = smooth((t-self.timers[2]-1.2)/1.8)
        return np.array([.33,.46,.68]) + mix*np.array([-.04,0.,.06])

    def adapt_grasp(self,t,h,ramp,target):
        if h!=0:
            return
        ret,_,swap = self.timers[:3]
        if ret<0:
            # Move part of the rolling load to the ring finger during the lift.
            a = smooth((t-2.75)/1.2)
            bias = (1.-self.ramp)*(a*np.array([.32,.14,.16])+(1.-a)*np.array([.24,.08,.16]))
        else:
            bias = smooth((t-ret-1.37)/.44)*np.array([.42,.31,.24])
            # Opposite tangential adjustments leave net axial force unchanged.
            axial = -.13*pulse(t-ret,1.02,.46,1.56,.68)
            target[4,1] += axial
            target[3,1] -= axial
        correction = bias*ramp
        if swap>0:
            correction += pulse(t-swap,0.,1.0931033525525164,1.06,.37)*RELEASE[:3]
        u,v,w = correction
        target[4] += u*self.axes[h,4]+[0.,v,w]
        target[0] += u*self.axes[h,0]
        target[3,2] -= w

    def preshape(self,t,h,targets):
        ret,_,swap = self.timers[:3]
        if h==0:
            targets[-4:] += pulse(t,1.4,.13,1.64,.19)*np.array([-.016,-.015,.007,-.004])
            if swap>0:
                targets[-4:] += pulse(t-swap,RELEASE[3],RELEASE[4],1.94,.84)*(RELEASE[5:]*.001)
        elif ret>0:
            # Keep the ring finger off the cylinder until the thumb can oppose it.
            s = t-ret
            thumb = smooth((s-1.04+.055)/.53)
            targets[:5] = self.finger[h,0,:5]*(1.-thumb)+self.finger[h,1,:5]*thumb
            fade = pulse(s,.66,.35,1.4,.42)
            targets[14] -= fade*.032
            slow = pulse(s,1.32,.185,1.515,.21)
            targets[0] += slow*(.001*CATCH[3])
            targets[14:16] += slow*(.001*CATCH[4:6])
            targets[14] += (.001*CATCH[6])*pulse(s,1.30,.055,1.35,.09)
            targets[14] -= fade*.02*smooth((s-1.28)/.19)

    def adapt_torque(self,m,d,t,h,qs,tau):
        ret = self.timers[0]
        if ret>0 and t-ret>=.644-1.e-9:
            # Engage as the left wrist starts its alignment correction.
            # Keep the thumb MCP below the abrupt EPL routing change near .390 rad.
            tau[2] -= 3.*max(0.,d.qpos[qs][2]-.386)
        if h==0:
            gid = self.targets[h,4]
            mj.mj_jac(m,d,None,self.rot,d.geom_xpos[gid],m.geom_bodyid[gid])
            tau -= 7.*(self.moment@self.rot[:,qs])
            if ret>0:
                tau += pulse(t-ret,1.31,.125,1.43,.15)*(CATCH[:3]@self.rot[:,qs])*.001


def run(hz=2000, *, p=None, verbose=False, stop=22.5):
    if p is None:
        with np.load(DIR/'grasp.npz') as data:
            p = dict(data)
    return simulate(hz,p=p,verbose=verbose,stop=stop,controller=Shared)
