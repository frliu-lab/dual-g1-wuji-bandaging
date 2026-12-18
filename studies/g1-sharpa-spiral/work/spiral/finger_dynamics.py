"""Torque-actuated Sharpa fingers. Only arm and trunk coordinates are prescribed."""
from bare import m,d,mj,v,qidx,bodies,lo,hi,base,np
import xml.etree.ElementTree as ET
fi=np.r_[7:29,36:58]
ai=np.r_[0:7,29:36]
fv=v[fi];av=v[ai]
fb=bodies.ravel()
def restore_defaults():
    # scene.build imports only the links. Recover the dynamics classes in the source asset.
    loaded=0
    for side in ('left','right'):
        root=ET.parse(base/(side+'_sharpa_wave')/(side+'_sharpa_wave.xml')).getroot()
        defaults={a.get('class'):a.find('joint') for a in root.iter('default') if a.find('joint') is not None}
        for a in root.find('worldbody').iter('joint'):
            if not a.get('name'):continue
            u=m.joint(a.get('name')).dofadr[0]
            b=defaults[a.get('class')]
            for key in ['armature','frictionloss','damping']:
                getattr(m,'dof_'+key)[u]=float(b.get(key))
            loaded+=1
    assert loaded==44 and np.all(m.dof_armature[fv]>0)
restore_defaults()
zero=np.zeros(3)
class Drive:
    def __init__(self,dt,nominal,stiff=1.15,sense_gain=.983,tool_gain=.965,scale=1.,band=.002,balance=.12):
        self.dt=dt
        self.x=nominal[0,fi].copy()
        self.speed=np.zeros(44)
        self.joint=np.zeros(44)
        self.M=np.zeros((m.nv,m.nv))
        self.bias=np.zeros(m.nv)
        self.kp=np.tile([205,205,172,172,62, 155,155,58,43, 155,155,58,43, 114,114,40,27, 21,114,114,40,27],2)*stiff
        self.cap=np.tile([1.35,1.35,1.2,1.2,.55, 1.15,1.15,.52,.33, 1.15,1.15,.52,.33, .9,.9,.42,.25, .38,.9,.9,.42,.25],2)*scale
        self.armdot=np.zeros(14);self.arm=nominal[0,ai].copy()
        self.target=self.x.copy()
        self.ffvel=np.gradient(nominal[:,fi],dt,axis=0)
        self.ffacc=np.gradient(self.ffvel,dt,axis=0)
        self.k=0
        self.filter=np.zeros((3,44))
        self.sensor=np.zeros_like(self.filter)
        self.sg=np.array([sense_gain,tool_gain,sense_gain])
        self.band=band
        self.maxima=np.zeros(7);self.max_idx=np.zeros(7)
        self.stats=[];self.frames=[]
        self.tau_buffers=np.zeros((3,m.nv))
        self.reaction=np.zeros((166,3))
        self.count=0
        self.balance=balance
        self.correction=np.zeros(3)
        self.contact_reading=np.zeros(6)
        self.contact_log=[]
        self.shear=np.zeros(3)
        self.pressure=np.zeros(3)
        d.qvel[:]=0.
    def pose(self,command):
        self.target=command[fi]
        q=command.copy()
        q[fi]=self.x
        d.qpos[qidx]=q
        vel=(command[ai]-self.arm)/self.dt
        self.acc_arm=(vel-self.armdot)/self.dt
        self.armdot=vel
        self.arm=command[ai]
        d.qvel[fv]=self.speed;d.qvel[av]=vel
        mj.mj_kinematics(m,d)
        mj.mj_comPos(m,d)
        return q
    def update(self,j,P,data,forces=None,sites=None,cloth=None,save=False):
        dt=self.dt
        mj.mj_makeM(m,d);mj.mj_comVel(m,d);mj.mj_rne(m,d,0,self.bias);mj.mj_fullM(m,d,self.M)
        block=self.M[fv[:,None],fv]
        base_load=self.bias[fv]+self.M[fv[:,None],av]@self.acc_arm
        self.tau_buffers.fill(0)
        roll,tool,web=self.tau_buffers
        if forces is not None:
            for i in range(6):
                if forces[i].any():mj.mj_applyFT(m,d,-forces[i],zero,sites[i],fb[i],roll)
        if data[13:16].any():
            for i,r in enumerate(data[32:50].reshape(3,6)):
                mj.mj_applyFT(m,d,r[:3],r[3:],P[i],fb[i],tool)
        if cloth is not None:
            G,bid,basis=cloth
            for i in np.flatnonzero(self.reaction.any(1)):
                if i<6:pt,b=P[i],fb[i]
                else:pt,b=G[i-6],bid[i-6]
                mj.mj_applyFT(m,d,basis@self.reaction[i],zero,pt,b,web)
        ext=self.tau_buffers[:,fv]
        # Filtered pad wrenches in joint space. The currently integrated contact
        # never enters the current command. A sample and hold runs at 500 Hz.
        if self.k%round(.002/dt)==0:
            self.sensor[:]=np.round(self.filter/.0005)*.0005
            # Paired normal-load and shear feedback from the last contact samples.
            # Joint-space wrench compensation is augmented at lightly loaded pads.
            self.contact_reading=np.round(np.r_[self.pressure,self.shear]/.01)*.01
            load=self.contact_reading[:3]
            util=self.contact_reading[3:]/(.78*np.maximum(load,.25))
            ref=np.r_[load[1:].sum(),.5*load[0],.5*load[0]]
            weight=np.clip((load-.35)/.7,0.,1.)
            self.correction=self.balance*weight*np.clip((ref-load)/np.maximum(load,.5)+1.5*np.maximum(util-.45,0.),-.45,.75)
        self.pressure+=(data[13:16]-self.pressure)*dt/(.003+dt)
        self.shear+=(data[16:19]-self.shear)*dt/(.003+dt)
        touch=-(self.sg@self.sensor)
        for k,(a,b) in enumerate(((0,5),(5,9),(9,13))):
            touch[a:b]-=self.sg[1]*self.correction[k]*self.sensor[1,a:b]
        net=ext.sum(0)
        self.filter+=(ext-self.filter)*dt/(self.band+dt)
        self.k+=1
        kd=1.74*np.sqrt(self.kp*block.diagonal())
        err=self.target-self.x
        rate=self.ffvel[j]
        fr=m.dof_frictionloss[fv]*np.tanh(self.speed/.07)+m.dof_damping[fv]*self.speed
        act=base_load+block@np.clip(self.ffacc[j],-95.,95.)+fr*.97+self.kp*err+kd*(rate-self.speed)+touch
        motor=np.clip(act,-self.cap,self.cap)
        acc=np.linalg.solve(block,motor+net-base_load-fr)
        speed=self.speed+dt*acc
        x=self.x+dt*speed
        stop=(x<lo[fi])|(x>hi[fi])
        if stop.any():
            speed[stop]=0.
            x=np.clip(x,lo[fi],hi[fi])
        vals=np.array([abs(motor).max(),np.max(abs(act)/self.cap),abs(net).max(),abs(touch).max(),abs(err).max(),abs(speed).max(),abs(acc).max()])
        self.max_idx[vals>self.maxima]=j
        self.maxima=np.maximum(self.maxima,vals)
        self.count+=stop.sum()
        if save:
            self.stats.append(vals)
            self.contact_log.append(np.r_[self.contact_reading,self.correction])
            self.frames.append(np.stack((self.target,self.speed,motor,net,touch,self.sensor[1],acc)))
        self.speed=speed
        self.x=x
    def export(self):
        return dict(contact_log=np.array(self.contact_log),balance=self.balance,finger_trace=np.array(self.frames,dtype='f'),servo_stats=np.array(self.stats),drive_peaks=self.maxima,peak_step=self.max_idx,limits_hit=self.count,act_limits=self.cap,feedback_gain=self.sg)


