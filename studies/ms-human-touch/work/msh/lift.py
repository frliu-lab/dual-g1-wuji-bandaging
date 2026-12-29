"""Bimanual touch-gated lift. Forces are applied only at arm joints."""
import numpy as np
import mujoco as mj
from scipy.optimize import nnls
from scipy.interpolate import CubicSpline
from muscle import Grip,smooth
from sense import Touch
from lift_scene import make,ARM
from lift_plan import MASS,BASE,CENTER,AXIS,TRAVEL
DT_CONTROL=.004
DESCEND=.90
DURATION=1.15
HOLD=3.00

class Control(Grip):
    def __init__(self,m,ids,plan,closed=True,force=(2.476,.86,.67,.57,.4)):
        super().__init__(m,ids,CENTER,np.column_stack((AXIS,[1.,0.,0.],[0.,0.,1.])),plan['ref'],closed)
        self.force=np.array(force)
        self.ready=0.
        self.start=None
        self.path=CubicSpline(plan['levels'],plan['arm_q'])
    def cycle(self,m,d,t,obs):
        if self.start is None:
            ok=np.all(obs[:,:5]>self.force*.44) and np.all(obs[:,:5]<self.force*1.7)
            self.ready=self.ready+DT_CONTROL if ok else 0.
            if self.ready>=.144 and t>1.6:self.start=t
        # Follow the nominal axis inferred from the commanded wrist path.
        self.center[:]=CENTER+[0,0,self.height(t)]
        self.apply(m,d,t,obs,DT_CONTROL)
    def height(self,t):
        if self.start is None:return TRAVEL*(1.-smooth((t-.16)/DESCEND))
        return TRAVEL*smooth((t-self.start)/DURATION)

    def apply(self,m,d,t,feedback,period):
        mj.mju_sparse2dense(self.alloc,d.actuator_moment,d.moment_rownnz,d.moment_rowadr,d.moment_colind)
        active=np.array([mj.mju_muscleGain(d.actuator_length[i],d.actuator_velocity[i],*par)
                         for i,par in zip(self.motor,self.gpar)])
        passive=d.actuator_force[self.motor]-active*d.act[self.motor]
        for h in (0,1):
            reach=smooth((t-1.04)/.55)
            ramp=smooth((t-1.44)/.46)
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

def run(hz=2000,*,plan=None,verbose=False,stop=7.0,force=(2.476,.86,.67,.57,.4),mass=MASS,
        mu=.8,closed=True,save=None,kp=.30,ki=22.,gain=.65):
    if plan is None:plan=dict(np.load(BASE/'design.npz'))
    dt=1./hz
    m,d,ids,roll=make(dt,plan,mass=mass,mu=mu)
    ctl=Control(m,ids,plan,closed,force)
    ctl.kp=kp;ctl.ki=ki;ctl.gain=gain
    sensor=Touch(m,roll,dt)
    fb=sensor.filtered.copy()
    ks=np.tile([6000.]*16+[1500.]*4,2)
    damp=m.dof_damping[ARM]
    times=np.arange(round(stop*hz))/hz
    height=np.array([ctl.height(t) for t in times])
    path=ctl.path(height)
    vel=np.gradient(path,dt,axis=0)
    count=len(times)
    z={k:np.empty((count,*shape)) for k,shape in dict(q=d.qpos.shape,v=d.qvel.shape,act=d.act.shape,
          applied=d.qfrc_applied.shape,ctrl=d.ctrl.shape,fb=(2,6),raw=(2,6),shear=(2,6),
          min_gap=(),support=(3,),slip_speed=(2,6),cone_ratio=(2,6),levels=(2,6),press=(2,5),goal=(2,5)).items()}
    wrench=np.empty(6)
    forbidden={}
    bench=m.geom('bench').id
    stride=round(hz*DT_CONTROL)
    for j,t in enumerate(times):
        if j%stride==0:
            mj.mj_forward(m,d)
            ctl.cycle(m,d,t,fb)
            if ctl.start==t and j+1<len(times):
                height[j:]=[ctl.height(ti) for ti in times[j:]]
                path[j:]=ctl.path(height[j:])
                vel[j:]=np.gradient(path[j:],dt,axis=0)
        d.qfrc_applied[ARM]=d.qfrc_bias[ARM]+ks*(np.tile(path[j],2)-d.qpos[ARM])+damp*np.tile(vel[j],2)
        z['q'][j]=d.qpos;z['v'][j]=d.qvel;z['act'][j]=d.act;z['ctrl'][j]=d.ctrl
        z['applied'][j]=d.qfrc_applied
        mj.mj_step(m,d)
        if d.warning.number.any() or abs(d.time-t-dt)>1.e-8:raise ValueError('integration')
        fb=sensor.update(d)
        z['raw'][j]=sensor.raw;z['shear'][j]=sensor.shear;z['levels'][j]=sensor.levels
        z['fb'][j]=fb;z['press'][j]=ctl.last;z['goal'][j]=ctl.des
        z['min_gap'][j]=min([0.]+[c.dist for c in d.contact])
        z['support'][j]=0.
        z['slip_speed'][j]=0.
        z['cone_ratio'][j]=0.
        for ci,c in enumerate(d.contact):
            a,b=c.geom
            other=a if b==roll else b
            if (a!=roll and b!=roll) or (other!=bench and other not in sensor.channel_by_geom):
                forbidden.setdefault((m.geom(a).name,m.geom(b).name),t)
                continue
            if c.efc_address<0:continue
            mj.mj_contactForce(m,d,ci,wrench)
            h,f=(2,0) if other==bench else sensor.channel_by_geom[other]
            z['support'][j,h]+=(1. if b==roll else -1.)*(wrench[:3]@c.frame[2::3])
            # Relative velocity at each loaded contact point, in the tangent plane.
            if h<2 and wrench[0]>0:
                if c.dim!=3:raise RuntimeError('expected normal + two tangent axes')
                a0=c.efc_address
                speed=np.linalg.norm(d.efc_vel[a0+1:a0+3])
                z['slip_speed'][j,h,f]=max(z['slip_speed'][j,h,f],speed)
                ratio=np.linalg.norm(wrench[1:3]/c.friction[:2])/wrench[0]
                z['cone_ratio'][j,h,f]=max(z['cone_ratio'][j,h,f],ratio)
        if verbose and j%round(.2*hz)==0:
            print(f'{t:.1f}',((d.qpos[-7:-4]-CENTER)*1000).round(2),fb[0,:5].round(2),ctl.last[0].round(2),
                    'qd',d.qvel[-3:].round(2),flush=True)
        if ctl.start is not None and t>=ctl.start+DURATION+HOLD:break
    z={k:x[:j+1] for k,x in z.items()}
    z.update(t=times[:j+1],lift_start=ctl.start if ctl.start is not None else -1.,hold_start=ctl.start+DURATION if ctl.start is not None else -1.,
             unexpected=len(forbidden),height=height[:j+1])
    if save is not None:np.savez_compressed(BASE/(save+'.npz'),**z)
    print('lift',ctl.start,'unexpected',forbidden,'minGap',round(z['min_gap'].min()*1000,3),
          'peak',round(z['raw'].max(),3),'ctrl',round(z['ctrl'].max(),3),'label',save,flush=True)
    return m,z
