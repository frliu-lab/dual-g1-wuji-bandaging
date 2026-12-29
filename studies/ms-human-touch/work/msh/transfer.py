"""Load-sensitive bimanual transfer on a free, unconstrained roll."""
import numpy as np
import mujoco as mj
from scipy.optimize import nnls
from scipy.interpolate import CubicSpline
from muscle import smooth
from sense import Touch
from lift import Control,DT_CONTROL,DURATION
from lift_plan import TRAVEL,CENTER,MASS
from transfer_plan import DIR,setup,ARM

class Transfer(Control):
    def __init__(self,m,ids,p,load,drop):
        super().__init__(m,ids,p)
        self.finger=np.array([p['receiver'],p['ref']])
        self.path=CubicSpline(p['levels'],np.hstack([p['right_path'],p['arm_q']]))
        self.withdraw=CubicSpline(np.linspace(0.,1.,len(p['withdraw'])),p['withdraw'])
        self.load=np.array(load)
        self.drop=drop
        self.shift=self.release=self.exit=self.solo=None
        self.fz=np.zeros(2)
        self.patch=np.zeros((5,3))
        self.sensor_mask=np.zeros(5,bool)
        self.offsets=np.zeros((5,3))
        self.counter=0.
        self.ramp=0.
        self.actual=np.zeros((2,5,3))
        self.acc=np.zeros_like(self.actual)
        self.feed=np.zeros_like(self.actual)
        self.points=np.zeros_like(self.actual)
        self.avoid=[]
        for row in ids:
            self.avoid.append([(a,b) for k in (3,6,9) for a in row[k:k+3] for b in row[k+3:k+6] if not (a==row[k] and b==row[k+3])])
        self.posj=np.zeros((3,m.nv))
        self.pi_leak=.4
        self.contact_plan(m,p)
    def contact_plan(self,m,p):
        # Solve a static contact wrench balance on the nominal grasp geometry.
        tmp=mj.MjData(m)
        tmp.qpos[:84]=np.r_[p['right_path'][0],p['receiver'][1],p['arm_q'][0],p['ref'][1]]
        mj.mj_forward(m,tmp)
        self.axes=np.zeros_like(self.actual)
        self.squeeze=np.zeros_like(self.actual)
        self.gravity=np.zeros_like(self.actual)
        for h in (0,1):
            for i,g in enumerate(self.targets[h]):
                mid=tmp.geom_xpos[g]-CENTER
                axis=tmp.geom_xmat[g].reshape(3,3)[:,2]*m.geom_size[g,1]
                dx=axis*[1.,0.,1.]
                point=mid+axis*np.clip(-(mid@dx)/(dx@dx),-1.,1.)
                radial=point*[1.,0.,1.]
                self.axes[h,i]=-radial/np.linalg.norm(radial)
                self.points[h,i]=point+self.axes[h,i]*m.geom_size[g,0]
            G=np.tile(np.eye(3),(1,5))
            skew=[np.array([[0,-z,y],[z,0,-x],[-y,x,0]]) for x,y,z in self.points[h]]
            G=np.vstack((G,np.hstack(skew)))
            weights=np.repeat(self.load[h],3)*np.tile([.5,1.,1.],5)
            P=weights[:,None]*G.T@np.linalg.inv((G*weights)@G.T)
            f=(self.axes[h]*self.load[h,:,None]).ravel()
            self.squeeze[h]=(f-P@(G@f)).reshape(5,3)
            self.gravity[h]=P[:,2].reshape(5,3)*MASS*9.81
        self.tonic=p['full_act']
        self.squeeze[0]=p['full_force']-self.gravity[0]
        self.load[0]=np.sum(self.axes[0]*p['full_force'],axis=1)
        self.shift_point=self.points-(tmp.geom_xpos[self.targets]-CENTER)
    def cycle(self,m,d,t,obs):
        # State transitions depend on filtered touch from previous steps only.
        # No pose, velocity or force is read from the free joint by the policy.
        supported=(obs[:,0]>.10)&((obs[:,1:5]>.05).sum(1)>=2)
        share=self.fz/(MASS*9.81)
        dual=supported.all() and np.all(share>=.25)
        ready=(supported.all() and .79<=share[0]<=1.06 and -.06<=share[1]<=.21)
        clear=(supported[0] and obs[1].max()<.008 and abs(share[0]-1.)<.06)
        self.force=self.load
        if self.start is None:
            ok=np.all(obs[:,:5]>self.force*.35) and np.all(obs[:,:5]<self.force*2.)
            self.ready=self.ready+DT_CONTROL if ok else 0.
            if self.ready>=.144 and t>1.6:self.start=t
        elif self.shift is None:
            self.counter=self.counter+DT_CONTROL if dual else 0.
            if t>=self.start+DURATION+.55 and self.counter>=.20:
                self.shift=t
                self.counter=0.
        elif self.release is None:
            self.ramp=smooth((t-self.shift)/.95)
            self.counter=self.counter+DT_CONTROL if ready else 0.
            if t>=self.shift+1.05 and self.counter>=.12:
                self.release=t
                self.counter=0.
        elif self.exit is None:
            self.counter=self.counter+DT_CONTROL if clear else 0.
            if t>self.release+.64 and self.counter>=.12:
                self.exit=t
                self.counter=0.
        elif self.solo is None:
            self.counter=self.counter+DT_CONTROL if clear else 0.
            if t>=self.exit+1.1 and self.counter>=.5:self.solo=t
        self.center[:]=CENTER+[0,0,self.height(t)]
        if self.sensor_mask.sum()>=3 and self.start is not None:
            points=self.patch[self.sensor_mask]
            W=np.column_stack([np.ones(len(points)),points[:,1]])
            e=points[:,[0,2]]-self.center[0,[0,2]]
            line=np.linalg.lstsq(W,e,rcond=None)[0]
            error=line[0]+self.points[0,:,1:2]*line[1]
            self.offsets[:,[0,2]]+=.4*(error-self.offsets[:,[0,2]])
        self.apply(m,d,t,obs,DT_CONTROL)

    def joints(self,t):
        height=self.height(t)
        goal=self.path(height)
        if self.start is not None:
            b=smooth((t-self.start)/1.12)
            k=smooth((t-self.shift)/.95) if self.shift is not None else 0.
            goal[20:]=self.path(height+.001*b*(self.pre*(1.-k)-self.drop*k))[20:]
        if self.exit is not None:
            goal[20:]+=self.withdraw(smooth((t-self.exit)/1.05))-self.withdraw(0.)
        return goal

    def apply(self,m,d,t,feedback,period):
        mj.mju_sparse2dense(self.alloc,d.actuator_moment,d.moment_rownnz,d.moment_rowadr,d.moment_colind)
        active=np.array([mj.mju_muscleGain(d.actuator_length[i],d.actuator_velocity[i],*par)
                         for i,par in zip(self.motor,self.gpar)])
        passive=d.actuator_force[self.motor]-active*d.act[self.motor]
        for h in (0,1):
            reach=smooth((t-1.04)/.55)
            ramp=smooth((t-1.44)/.46)
            if h==1:
                ramp*=1.-.67*self.ramp
                if self.release is not None:
                    ramp*=1.-smooth((t-self.release)/.35)
                    reach*=1.-smooth((t-self.release-.05)/.53)
            self.des[h]=self.load[h]*ramp
            share=.50+(.5 if h==0 else -.5)*self.ramp
            weight=smooth((t-self.start+.05)/.14)*share if self.start is not None else 0.
            target=self.squeeze[h]*ramp+weight*self.gravity[h]
            self.des[h]=np.sum(target*self.axes[h],axis=1)
            if h==0 and self.release is not None:
                # Reinforce the ulnar pad if its normal support declines.
                preload=np.clip((.16-feedback[0,4])/.10,0.,1.)*0.3
                target[4]+=preload*self.axes[0,4]
                target[0]+=preload*self.axes[0,0]
                target[4,2]+=2*preload
                target[1,2]-=2*preload
            error=target-self.actual[h]
            if not ramp:self.acc[h]=0.
            self.acc[h]=np.clip(self.acc[h]*(1.-self.pi_leak*period)+self.ki*period*error,-.45,.45)
            action=target+self.kp*error+self.acc[h]
            if h==0:action-=np.clip(self.stiff*self.offsets,-.6,.6)
            self.last[h]=np.sum(action*self.axes[h],axis=1)
            targets=self.finger[h,0]*(1.-reach)+self.finger[h,1]*reach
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
            if h==0:
                prior=self.tonic*ramp
                strength=self.reg[0,0]
                AA=np.vstack((C,strength*np.eye(38)))
                bb=np.r_[y,strength*prior]
            else:
                AA=np.vstack((C,self.reg))
                bb=np.r_[y,np.zeros(38)]
            x,_=nnls(AA,bb)
            while x.max()>.89:
                k=x.argmax()
                bb-=.89*AA[:,k]
                AA[:,k]=0.
                active_mask=~AA.any(axis=0)
                x,_=nnls(AA,bb)
                x[active_mask]=.89
            d.ctrl[ms]=x

DEFAULT=((2.476,1.44,.58,.3,.18),(2.476,.86,.67,.57,.4))

SPIN_M=0.004
ROLLING_M=0.003
AXIAL_OFFSET_MM=4.


def scene(hz,p):
    """Use the same free body as in the two-hand lift, now with finite contact patches."""
    m,d,ids,roll=setup(hz,p)
    m.opt.impratio=40.
    # The table has higher priority and retains its original contact law.
    m.geom_condim[roll]=6
    m.geom_friction[roll,1:]=[SPIN_M,ROLLING_M]
    d.qpos[-6]-=AXIAL_OFFSET_MM*.001
    return m,d,ids,roll


def run(hz=2000,*,p=None,verbose=False,stop=10.5):
    if p is None:
        with np.load(DIR/'grasp.npz') as f:
            p=dict(f)
    if hz not in (2000,4000):
        raise ValueError('Choose the 2000 or 4000 Hz physics clock')
    dt=1./hz
    m,d,ids,roll=scene(hz,p)
    ctl=Transfer(m,ids,p,DEFAULT,-2.7)
    ctl.pre=3.4
    ctl.stiff=65.
    ctl.pi_leak=1.5
    ctl.reg=.006*np.eye(38)
    ctl.gain=1.25
    ctl.kp=.2
    ctl.ki=1.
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
            if h<2 and f<5:net[h,f]+=(1. if b==roll else -1.)*(wrench[:3]@c.frame.reshape(3,3))
            if h==0 and f<5 and wrench[0]>.025:
                ctl.sensor_mask[f]=True
                ctl.patch[f]=c.pos+(.024 if b==roll else -.024)*c.frame[:3]
            if h<2 and wrench[0]>0:
                if c.dim!=m.geom_condim[roll]:raise RuntimeError('unexpected finger contact dimension')
                a0=c.efc_address
                speed=np.linalg.norm(d.efc_vel[a0+1:a0+3])
                z['slip_speed'][j,h,f]=max(z['slip_speed'][j,h,f],speed)
                ratio=np.linalg.norm(wrench[1:c.dim]/c.friction[:c.dim-1])/wrench[0]
                z['cone_ratio'][j,h,f]=max(z['cone_ratio'][j,h,f],ratio)
        ctl.actual+=(-np.expm1(-dt/.005))*(net-ctl.actual)
        ctl.fz+=(-np.expm1(-dt/.012))*(z['support'][j,:2]-ctl.fz)
        if verbose and j%round(.25*hz)==0:
            print(f'{t:.2f}',((d.qpos[-7:-4]-CENTER)*1000).round(2),'fz',ctl.fz.round(2),'N',fb[0,:5].round(2),fb[1,:5].round(2),'tilt',round(np.degrees(np.arcsin(np.clip(d.geom_xmat[roll,8],-1,1))),3),flush=True)
        if ctl.solo is not None and t>=ctl.solo+3.004:break
        if t>2.75 and ctl.start is None:break
        if t>3.4 and d.qpos[-5]<1.015:break
    z={k:x[:j+1] for k,x in z.items()}
    z.update(t=times[:j+1],lift_start=ctl.start if ctl.start is not None else -1.,hold_start=ctl.start+DURATION if ctl.start is not None else -1.,
             shift_start=ctl.shift or -1.,release_start=ctl.release or -1.,withdraw_start=ctl.exit or -1.,solo_start=ctl.solo or -1.,
             unexpected=len(forbidden),height=height[:j+1])
    print('lift',ctl.start,'unexpected',forbidden,'minGap',round(z['min_gap'].min()*1000,3),
          'peak',round(z['raw'].max(),3),'ctrl',round(z['ctrl'].max(),3),'Hz',hz,flush=True)
    return m,z
