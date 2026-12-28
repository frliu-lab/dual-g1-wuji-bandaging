"""Reduced inverse-dynamics QP and rigid contact forward dynamics for one G1."""
from pathlib import Path
import numpy as np
import mujoco as mj
import wbc_model as feet
from wbc_model import dv
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]/'wuji_multiagent'))
from direct_wbc_qp import solve_direct

body=np.r_[:6,dv]
def skew(r):
    x,y,z=r
    return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
class Balance:
    def __init__(self,m,d,dt,rate=100.,freq=150.,posture=65.,knee=.38):
        self.dt=dt
        self.rate=rate
        self.skip=round((1/rate)/dt)
        self.freq=freq
        self.posture=posture
        self.posture_ff=None
        self.floor=feet.stance(m,d,knee)
        self.foot0=feet.foot_origins(m,d)
        self.initial=d.qpos.copy()
        self.cap=feet.torque_limits(m)
        m.dof_armature[dv]=feet.armatures(m)
        self.lo,self.hi=m.jnt_range[m.dof_jntid[dv]].T
        self.diff=np.empty(m.nv)
        self.A=np.zeros((m.nv+12,m.nv+12))
        self.residual=np.zeros(29)
        self.warmup=round(.12/dt)
        self.recent=np.zeros(14)
        self.velocity=np.zeros(14)
        self.frames=[];self.updates=[];self.steps=0
        self.peaks=np.zeros(12)
        self.peak_t=np.zeros(12)
        self.minima=np.full(5,1e8)
        self.mint=np.zeros(5)
        self.qpinfo=dict(B=np.eye(35)[:,6:],fixed_hand=np.array([],int),fixed_tau=np.empty(0),
              acc_lo=np.full(35,-300.),acc_hi=np.full(35,300.),
              lo=-self.cap,hi=self.cap,mu=np.full(10,.8),
              weights=np.r_[np.full(6,80.),np.full(12,8.),np.full(3,90.),np.full(14,35.)],
              taskJ=np.zeros((0,35)),task_weight=np.empty(0),tasktarget=np.empty(0),
              mask=np.arange(30),contact_weight=np.full(30,150.),
              forceweight=np.tile([.008,.014,.014],10))
        self.Jmap=np.zeros((30,12))
        for i,points in enumerate(feet.local_soles(m)):
            for j,r in enumerate(points):
                a=i*15+j*3
                self.Jmap[a:a+3,i*6:i*6+6]=np.column_stack([np.eye(3),-skew(r)])[[2,0,1]]
    def objectives(self,m,d,j,command,nom,speed,accel):
        h=self.dt
        J=feet.foot_jac(m,d)
        V=J@d.qvel
        jd=feet.foot_jac(m,d,True)@d.qvel
        anchor=-jd-80*V
        mj.mj_differentiatePos(m,self.diff,1.,d.qpos,self.initial)
        desired=np.zeros(m.nv)
        k=self.posture
        desired[:21]=k*k*self.diff[:21]-1.85*k*d.qvel[:21]
        if self.posture_ff is not None:
            target=self.posture_ff[j]
            desired[:4]+=target[:4]
            desired[18:21]+=target[4:]
        # The twelve leg accelerations must respect both stationary contact frames.
        desired[6:18]=np.linalg.solve(J[:,6:18],anchor-J[:,:6]@desired[:6])
        u=command-nom
        du=(u-self.recent)/h
        ddu=(du-self.velocity)/h
        self.recent=u;self.velocity=du
        err=command-d.qpos[dv[15:]+1]
        vel=speed+du-d.qvel[dv[15:]]
        desired[dv[15:]]=accel+np.clip(ddu,-15.,15.)+self.freq**2*err+1.84*self.freq*vel
        return J,anchor,desired
    def solve(self,m,d,j,M,bias,external,est,fm,fi,J,anchor,desired,save):
        # Convert a base wrench to a feasible initial split about the two ankles.
        # The QP chooses actual support sharing and torques at policy ticks.
        need=M@desired+bias-est
        F=need[:3]
        C=d.xmat[1].reshape(3,3)@need[3:6]
        P=feet.foot_origins(m,d)
        C+=skew(d.qpos[:3]-P.mean(0))@F
        x,y=-C[1]/F[2],C[0]/F[2]
        span=P[0,1]-P[1,1]
        share=.5+y/span
        turn=(C[2]-x*F[1]+y*F[0])/span
        fl=F*share
        fl[0]-=turn
        fr=F-fl
        support=np.array([*fl,0.,-x*fl[2],x*fl[1],*fr,0.,-x*fr[2],x*fr[1]])
        feed=need[dv]-J[:,dv].T@support
        if j%self.skip==0:
            B=M[body[:,None],body]
            self.qpinfo.update(M=B,J=self.Jmap@J[:,body],target=self.Jmap@anchor,desired=desired[body],
                h=need[body]-B@desired[body],force_goal_weighted=np.zeros(30))
            a,tau,f,stats=solve_direct(self.qpinfo)
            self.residual=tau-feed
            self.updates.append(np.r_[j,tau,a,f])
        act=feed+self.residual
        motor=np.clip(act,-self.cap,self.cap)
        # Independent forward solve with actual forces and bounded motors.
        # Unknowns: all 79 accelerations and both six-axis contact wrenches.
        # There is no actuated entry in the floating root.
        tau=external-bias
        tau[dv]+=motor
        tau[fi]+=fm
        A=self.A
        A[:79,:79]=M;A[:79,79:]=-J.T;A[79:,:79]=J
        sol=np.linalg.solve(A,np.concatenate((tau,anchor)))
        acc=sol[:79];w=sol[79:].reshape(2,6)
        res=M@acc-tau-J.T@sol[79:]
        cop=-w[:,4]/w[:,2]
        coy=w[:,3]/w[:,2]
        maxima=np.array([np.max(abs(act)/self.cap),np.max(abs(res)),np.max(abs(J@acc-anchor)),np.max(abs(J@d.qvel)),
            np.max(abs(d.qpos[:3]-self.initial[:3])),np.max(abs(d.qpos[4:7])),np.max(abs(acc[dv])),np.max(abs(d.qvel[dv])),
            np.max(np.abs(w[:,:2]).sum(1)/w[:,2]),np.max(abs(self.residual)),np.max(abs(desired[dv]-acc[dv])),np.max(abs(P-self.foot0))])
        minima=np.array([w[:,2].min(),np.min(cop+.05),np.min(.14-cop),np.min(.025-abs(coy)),min((self.hi-d.qpos[dv+1]).min(),(d.qpos[dv+1]-self.lo).min())])
        self.peak_t[maxima>self.peaks]=j;self.mint[minima<self.minima]=j
        self.peaks=np.maximum(self.peaks,maxima);self.minima=np.minimum(self.minima,minima)
        if save:self.frames.append((d.qpos.copy(),d.qvel.copy(),motor.copy(),w.copy(),acc.copy(),desired.copy(),external.copy()))
        if j==0:
            self.wlog=np.empty((round(32.12/self.dt)+1,2,6))
        self.wlog[j]=w
        self.steps+=1
        if min(w[:,2])<0 or np.max(abs(d.qvel))>35 or not np.isfinite(sol).all():
            raise RuntimeError(f'Dynamics invalid at {j*self.dt-.12:.6f} s, {w}, {self.peaks}')
        return acc
    def export(self):
        names=['body_q','body_v','body_motor','body_wrench','body_acc','body_desired','body_ext']
        ans={name:np.array(v) for name,v in zip(names,zip(*self.frames))}
        ans.update(sole_trace=self.wlog[:self.steps],wbc_updates=np.array(self.updates),body_peaks=self.peaks,body_min=self.minima,body_steps=self.steps,
            body_peak_times=self.peak_t*self.dt-.12,body_min_times=self.mint*self.dt-.12,body_caps=self.cap,floor_z=self.floor,policy_hz=self.rate)
        return ans
