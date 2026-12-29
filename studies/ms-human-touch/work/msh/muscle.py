"""Muscle commands from finger position error and contact load error."""
import numpy as np
import mujoco as mj
from scipy.optimize import nnls

def smooth(x):
    x=max(0.,min(1.,x))
    return x*x*x*(10.+x*(6.*x-15.))

class Grip:
    def __init__(self,m,ids,ctr,B,ref,closed=True):
        self.ref=ref
        self.closed=closed
        self.alloc=np.zeros((m.nu,m.nv))
        self.J=np.zeros((3,m.nv))
        self.motor=[i+h*81 for h in range(2) for i in range(43,81)]
        self.gpar=[(m.actuator_lengthrange[i],m.actuator_acc0[i],m.actuator_gainprm[i,:9]) for i in self.motor]
        self.integral=np.zeros((2,5))
        directions=np.array([[1,1,1],[1,-1,1]])
        self.center=directions*ctr
        self.axis=directions*B[:,0]
        self.reg=.062*np.eye(38)
        self.targets=ids[:,2::3]
        self.guard=1.
        self.force=np.array([2.,1.65,1.4,1.25,1.05])
        self.gain=.65
        self.kp=.30
        self.ki=22.
        self.last=np.zeros((2,5))
        self.des=np.zeros((2,5))

    def apply(self,m,d,t,feedback,period):
        mj.mju_sparse2dense(self.alloc,d.actuator_moment,d.moment_rownnz,d.moment_rowadr,d.moment_colind)
        active=np.array([mj.mju_muscleGain(d.actuator_length[i],d.actuator_velocity[i],*par)
                         for i,par in zip(self.motor,self.gpar)])
        passive=d.actuator_force[self.motor]-active*d.act[self.motor]
        for h in (0,1):
            u=t-.14*h
            reach=smooth((u-.20)/.64)*smooth((4.94-u)/.65)
            ramp=smooth((u-.70)/.48)*smooth((4.33-u)/.38)
            self.des[h]=self.force*ramp
            if self.closed:
                err=self.des[h]-feedback[h,:5]
                self.integral[h]=np.clip(self.integral[h]+period*self.ki*err,-2.,6.) if ramp else 0.
                press=np.maximum(0.,self.des[h]+self.integral[h]+self.kp*err)
            else:press=self.des[h]
            self.last[h]=press
            targets=self.ref[0]*(1.-reach)+self.ref[1]*reach
            qs=slice(h*42+20,h*42+42)
            ms=slice(43+h*81,81+h*81)
            gs=slice(38*h,38*(h+1))
            tau=self.gain*(targets-d.qpos[qs])+d.qfrc_bias[qs]
            # Repulsion inside the joint bounds, through the muscle allocator.
            tau+=self.guard*(np.maximum(0.,m.jnt_range[qs,0]+.09-d.qpos[qs])
                           -np.maximum(0.,d.qpos[qs]-m.jnt_range[qs,1]+.025))
            axis=self.axis[h]
            for gid,fn in zip(self.targets[h],press):
                if not fn:continue
                r=d.geom_xpos[gid]-self.center[h]
                norm=r-axis*(axis@r)
                norm/=np.linalg.norm(norm)
                mj.mj_jacGeom(m,d,self.J,None,gid)
                tau-=fn*(norm@self.J[:,qs])
            R=self.alloc[ms,qs].T
            y=tau-R@passive[gs]
            C=R*active[gs]
            # Bias weakly toward small activations to resolve redundancy.
            x,_=nnls(np.vstack((C,self.reg)),np.r_[y,np.zeros(38)])
            d.ctrl[ms]=np.minimum(1.,x)
