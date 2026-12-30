"""Muscle-driven tabletop lift with closed-loop transfer in both directions."""
import numpy as np
import mujoco as mj
from scipy.optimize import nnls

from alternate_fit import DIR
from transfer import Transfer as OneWay, DEFAULT
from transfer_plan import setup, ARM
from sense import Touch
from lift import DT_CONTROL, DURATION
from lift_plan import CENTER, MASS
from muscle import smooth

# New simulation assumption. This coefficient is constant for the entire trial.
# Both middle and ring fingers, MCP abduction/flexion, PIP and DIP.
DAMPING=.125
DIGIT_DOF=np.r_[28:32,33:37,70:74,75:79]


class Alternate(OneWay):
    def __init__(self,m,ids,p):
        super().__init__(m,ids,p,DEFAULT,.35)
        self.patch=np.zeros((2,5,3))
        self.sensor_mask=np.zeros((2,5),bool)
        self.offsets=np.zeros((2,5,3))
        self.full=np.array([p['full_force'],p['full_force']*[1,-1,1]])
        self.squeeze=self.full-self.gravity
        self.load=np.sum(self.axes*self.full,axis=2)
        # Return, grasp confirmation, reverse transfer, open, clear, left hold.
        self.timers=np.full(6,-1.)
        self.extra=np.zeros(2)
        self.time=1.3
        self.unload=1.35
        self.opening=.95
        self.add=(.23,.37,.46)
        self.stiff=self.lgain=70.
        self.pi_leak=1.5
        self.reg=.006*np.eye(38)
        self.gain=1.1
        self.kp=.2
        self.ki=1.
        # Raise the returning wrist by 0.26 mm during the second load ramp.
        self.step=.26

    def confirm(self,ok,seconds,elapsed):
        self.counter=self.counter+DT_CONTROL if ok else 0.
        if elapsed and self.counter>=seconds:
            self.counter=0.
            return True
        return False

    def cycle(self,m,d,t,obs):
        supported=(obs[:,0]>.10)&((obs[:,1:5]>.05).sum(1)>=2)
        share=self.fz/(MASS*9.81)
        dual=supported.all() and np.all(share>.25)
        def takeover(h):
            return supported[h] and .72<share[h]<1.10 and -.10<share[1-h]<.28
        def alone(h):
            return supported[h] and abs(share[h]-1.)<.05 and obs[1-h].max()<.008
        self.force=self.load
        if self.start is None:
            if self.confirm(supported.all(),.12,t>=1.91):self.start=t
        elif self.shift is None:
            if self.confirm(dual,.16,t>=self.start+DURATION+.50):self.shift=t
        elif self.release is None:
            self.ramp=smooth((t-self.shift)/self.time)
            if self.confirm(takeover(0),.12,t>=self.shift+self.time+.18):self.release=t
        elif self.exit is None:
            if self.confirm(alone(0),.12,t>=self.release+self.unload+.17):self.exit=t
        elif self.solo is None:
            if self.confirm(alone(0),.40,t>=self.exit+1.10):self.solo=t
        elif self.timers[0]<0:
            if self.confirm(alone(0),3.,t>=self.solo+3.01):self.timers[0]=t
        elif self.timers[1]<0:
            if self.confirm(supported.all(),.10,t>=self.timers[0]+1.91):self.timers[1]=t
        elif self.timers[2]<0:
            if self.confirm(dual,.16,t>=self.timers[1]+.55):self.timers[2]=t
        elif self.timers[3]<0:
            if self.confirm(takeover(1),.12,t>=self.timers[2]+self.time+.16):self.timers[3]=t
        elif self.timers[4]<0:
            if self.confirm(alone(1),.12,t>=self.timers[3]+self.unload+.17):self.timers[4]=t
        elif self.timers[5]<0:
            if self.confirm(alone(1),.40,t>=self.timers[4]+1.10):self.timers[5]=t
        self.center[:]=CENTER+[0,0,self.height(t)]
        for h in (0,1):
            if self.sensor_mask[h].sum()<3 or self.start is None:continue
            points=self.patch[h,self.sensor_mask[h]]
            W=np.column_stack([np.ones(len(points)),points[:,1]])
            e=points[:,[0,2]]-self.center[0,[0,2]]
            line=np.linalg.lstsq(W,e,rcond=None)[0]
            error=line[0]+self.points[h,:,1:2]*line[1]
            self.offsets[h][:,[0,2]]+=.4*(error-self.offsets[h][:,[0,2]])
        self.apply(m,d,t,obs,DT_CONTROL)

    def joints(self,t):
        height=self.height(t)
        goal=self.path(height)
        if self.start is not None:
            b=smooth((t-self.start)/1.12)
            k=smooth((t-self.shift)/self.time) if self.shift is not None else 0.
            goal[20:]=self.path(height+.001*b*(-self.drop*k))[20:]
        if self.exit is not None:
            ret,grip,swap,rel,out,fin=self.timers
            u=smooth((t-self.exit)/1.05)
            if ret>0:
                u=1.-smooth((t-ret)/1.05)
                y=smooth((t-ret)/.94)
                z=smooth((t-swap)/self.time) if swap>0 else 0.
                goal[20:]=self.path(height+.001*(-self.drop*(1.-y)+self.step*z))[20:]
            goal[20:]+=self.withdraw(u)-self.withdraw(0.)
            if out>0:
                goal[:20]+=self.withdraw(smooth((t-out)/1.05))-self.withdraw(0.)
        return goal

    def load_adjustment(self,t,h):
        return self.add

    def adapt_grasp(self,t,h,ramp,target):
        """Optional tactile controller adjustment, before the force servo."""

    def preshape(self,t,h,targets):
        """Optional adjustment of the desired finger joint angles."""

    def adapt_torque(self,m,d,t,h,qs,tau):
        """Optional adjustment before allocating muscle excitations."""

    def apply(self,m,d,t,feedback,period):
        mj.mju_sparse2dense(self.alloc,d.actuator_moment,d.moment_rownnz,d.moment_rowadr,d.moment_colind)
        active=np.array([mj.mju_muscleGain(d.actuator_length[i],d.actuator_velocity[i],*par)
                         for i,par in zip(self.motor,self.gpar)])
        passive=d.actuator_force[self.motor]-active*d.act[self.motor]
        for h in (0,1):
            reach=smooth((t-1.04)/.55)
            ramp=smooth((t-1.44)/.46)
            if h==1:
                ramp*=1.-self.opening*self.ramp
                if self.release is not None:
                    ramp*=1.-smooth((t-self.release)/self.unload)
                    reach*=1.-smooth((t-self.release-.09)/(self.unload+.06))
            share=.50+(.5 if h==0 else -.5)*self.ramp
            self.extra[:]=[self.ramp,0.]
            ret,grip,swap,rel,out,fin=self.timers
            if ret>0:
                b=smooth((t-ret-1.37)/.44)
                x=smooth((t-swap)/self.time) if swap>0 else 0.
                if h==1:
                    reach=smooth((t-ret-1.04)/.53)
                    ramp=b
                else:
                    ramp=1.-self.opening*x
                    if rel>0:
                        ramp*=1.-smooth((t-rel)/self.unload)
                        reach*=1.-smooth((t-rel-.09)/(self.unload+.06))
                share=.50*(b+x) if h==1 else 1.-.50*(b+x)
                self.extra[:]=[1.-b,x]
            weight=smooth((t-self.start+.05)/.14)*share if self.start is not None else 0.
            target=self.squeeze[h]*ramp+weight*self.gravity[h]
            self.des[h]=np.sum(target*self.axes[h],axis=1)
            # Move downward shear off the little finger, opposing the change at the ring finger.
            if self.extra[h]:
                u,v,w=self.load_adjustment(t,h)
                target[4]+=self.extra[h]*(u*self.axes[h,4]+[0.,v if h==0 else -v,w])
                target[0]+=self.extra[h]*u*self.axes[h,0]
                target[3,2]-=self.extra[h]*w
            self.adapt_grasp(t,h,ramp,target)
            error=target-self.actual[h]
            if not ramp:self.acc[h]=0.
            self.acc[h]=np.clip(self.acc[h]*(1.-self.pi_leak*period)+self.ki*period*error,-.45,.45)
            action=target+self.kp*error+self.acc[h]
            if h==0:action-=np.clip(self.stiff*self.offsets[h],-.6,.6)
            elif ret>0:action-=np.clip(self.lgain*self.offsets[h],-.6,.6)*ramp
            self.last[h]=np.sum(action*self.axes[h],axis=1)
            targets=self.finger[h,0]*(1.-reach)+self.finger[h,1]*reach
            self.preshape(t,h,targets)
            qs=slice(h*42+20,h*42+42)
            ms=slice(43+h*81,81+h*81)
            gs=slice(38*h,38*(h+1))
            tau=self.gain*(targets-d.qpos[qs])+d.qfrc_bias[qs]
            # Repulsion inside the joint bounds, through the muscle allocator.
            tau+=self.guard*(np.maximum(0.,m.jnt_range[qs,0]+.008-d.qpos[qs])
                           -np.maximum(0.,d.qpos[qs]-m.jnt_range[qs,1]+.006))
            for j,gid in enumerate(self.targets[h]):
                if not ramp:continue
                pt=d.geom_xpos[gid]+self.shift_point[h,j]
                mj.mj_jac(m,d,self.J,None,pt,m.geom_bodyid[gid])
                tau+=action[j]@self.J[:,qs]
            self.adapt_torque(m,d,t,h,qs,tau)
            seg=np.empty(6)
            for a,b in self.avoid[h]:
                gap=mj.mj_geomDistance(m,d,a,b,.0018,seg)
                if gap>=.0018:continue
                mj.mj_jac(m,d,self.J,None,seg[:3],m.geom_bodyid[a])
                mj.mj_jac(m,d,self.posj,None,seg[3:],m.geom_bodyid[b])
                vec=(seg[3:]-seg[:3])/max(gap,.00001)
                tau+=1800.*(.0018-gap)*(vec@(self.posj[:,qs]-self.J[:,qs]))
            R=self.alloc[ms,qs].T
            y=tau-R@passive[gs]
            C=R*active[gs]
            # Bias weakly toward small activations to resolve redundancy.
            # Project both 4th/5th metacarpal rows onto the actual independent axis.
            C[12]+=2.72*C[17]
            y[12]+=2.72*y[17]
            C[17]=0.;y[17]=0.
            prior=self.tonic*ramp
            AA=np.vstack((C,self.reg))
            bb=np.r_[y,self.reg[0,0]*prior]
            x,_=nnls(AA,bb)
            while x.max()>.89:
                k=x.argmax()
                bb-=.89*AA[:,k]
                AA[:,k]=0.
                active_mask=~AA.any(axis=0)
                x,_=nnls(AA,bb)
                x[active_mask]=.89
            d.ctrl[ms]=x


SPIN_M=0.004
ROLLING_M=0.003


def scene(hz,p):
    """Use the same free body as in the two-hand lift, now with finite contact patches."""
    m,d,ids,roll=setup(hz,p)
    m.opt.impratio=40.
    # The table has higher priority and retains its original contact law.
    m.geom_condim[roll]=6
    m.geom_friction[roll,1:]=[SPIN_M,ROLLING_M]
    m.dof_damping[DIGIT_DOF]=DAMPING
    return m,d,ids,roll


def run(hz=2000,*,p=None,verbose=False,stop=22.5,controller=Alternate):
    if p is None:
        with np.load(DIR/'grasp.npz') as f:
            p=dict(f)
    if hz not in (2000,4000):
        raise ValueError('Choose the 2000 or 4000 Hz physics clock')
    dt=1./hz
    m,d,ids,roll=scene(hz,p)
    ctl=controller(m,ids,p)
    moment=np.zeros(3)
    use_torque=hasattr(ctl,"tactile_moment")
    sensor=Touch(m,roll,dt)
    fb=sensor.filtered.copy()
    ks=np.tile([6000.]*16+[1500.]*4,2)
    damp=m.dof_damping[ARM]
    times=np.arange(round(stop*hz))/hz
    height=np.zeros(len(times))
    qref=ctl.joints(0.)
    count=len(times)
    z={k:np.empty((count,*shape)) for k,shape in dict(q=d.qpos.shape,v=d.qvel.shape,act=d.act.shape,
          applied=d.qfrc_applied.shape,ctrl=d.ctrl.shape,fb=(2,6),raw=(2,6),shear=(2,6),
          min_gap=(),support=(3,),slip_speed=(2,6),cone_ratio=(2,6),levels=(2,6),press=(2,5),goal=(2,5)).items()}
    net=np.zeros((2,5,3))
    wrench=np.empty(6)
    forbidden={}
    bench=m.geom('bench').id
    stride=round(hz*DT_CONTROL)
    for j,t in enumerate(times):
        if j%stride==0:
            mj.mj_forward(m,d)
            ctl.cycle(m,d,t,fb)
        height[j]=ctl.height(t)
        last=qref
        qref=ctl.joints(t)
        d.qfrc_applied[ARM]=d.qfrc_bias[ARM]+ks*(qref-d.qpos[ARM])+damp*(qref-last)/dt
        if hasattr(ctl,'steer'):
            ctl.steer(m,d,t,roll)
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
        net.fill(0.)
        moment.fill(0.)
        ctl.sensor_mask[:]=False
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
            if use_torque and h==0 and f==4:
                moment+=(1. if b==roll else -1.)*(wrench[3:]@c.frame.reshape(3,3))
            if h<2 and f<5:net[h,f]+=(1. if b==roll else -1.)*(wrench[:3]@c.frame.reshape(3,3))
            if h<2 and f<5 and wrench[0]>.025:
                ctl.sensor_mask[h,f]=True
                ctl.patch[h,f]=c.pos+(.024 if b==roll else -.024)*c.frame[:3]
            if h<2 and wrench[0]>0:
                if c.dim!=m.geom_condim[roll]:raise RuntimeError('unexpected finger contact dimension')
                a0=c.efc_address
                speed=np.linalg.norm(d.efc_vel[a0+1:a0+3])
                z['slip_speed'][j,h,f]=max(z['slip_speed'][j,h,f],speed)
                ratio=np.linalg.norm(wrench[1:c.dim]/c.friction[:c.dim-1])/wrench[0]
                z['cone_ratio'][j,h,f]=max(z['cone_ratio'][j,h,f],ratio)
        if use_torque:ctl.tactile_moment(moment,dt)
        ctl.actual+=(-np.expm1(-dt/.005))*(net-ctl.actual)
        ctl.fz+=(-np.expm1(-dt/.012))*(z['support'][j,:2]-ctl.fz)
        if verbose and j%round(.25*hz)==0:
            print(f'{t:.2f}',((d.qpos[-7:-4]-CENTER)*1000).round(2),'fz',ctl.fz.round(2),'N',fb[0,:5].round(2),fb[1,:5].round(2),'tilt',round(np.degrees(np.arcsin(np.clip(d.geom_xmat[roll,8],-1,1))),3),flush=True)
        if ctl.timers[-1]>0 and t>=ctl.timers[-1]+3.006:break
        if t>2.75 and ctl.start is None:break
        if t>3.4 and (abs(d.geom_xmat[roll,8])>.35 or d.qpos[-5]<1.05):break
    z={k:x[:j+1] for k,x in z.items()}
    z.update(t=times[:j+1],lift_start=ctl.start if ctl.start is not None else -1.,hold_start=ctl.start+DURATION if ctl.start is not None else -1.,
             shift_start=ctl.shift or -1.,release_start=ctl.release or -1.,withdraw_start=ctl.exit or -1.,solo_start=ctl.solo or -1.,
             unexpected=len(forbidden),height=height[:j+1])
    for name,ts in zip(('return','regrip','reshift','rerelease','rewithdraw','final'),ctl.timers):
        z[name+'_start']=ts
    print('lift',ctl.start,'unexpected',list(forbidden.items())[:2],'minGap',round(z['min_gap'].min()*1000,3),
          'peak',round(z['raw'].max(),3),'ctrl',round(z['ctrl'].max(),3),'Hz',hz,flush=True)
    return m,z
