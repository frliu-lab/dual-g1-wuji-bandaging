"""Coupled G1 and wave hands with tactile servo. Integrate a single generalized state."""
from finger_dynamics import *
from wbc_balance import Balance,dv
class WholeDrive(Drive):
    def __init__(self,dt,nominal,rate=100.,freq=150.,posture=65.,knee=.38,push=0.,
                 release_damping=0.,release_blend=0.,parking_damping=0.,cut_damping=0.,
                 withdraw_damping=0.,first_soft=0.,third_soft=0.,index_soft=0.,unload_feed=0.,unload_blend=0.,**kw):
        super().__init__(dt,nominal,**kw)
        d.qpos[:]=m.qpos0
        d.qpos[qidx]=nominal[0]
        self.controller=Balance(m,d,dt,rate,freq,posture,knee)
        self.state=d.qpos.copy()
        self.qdot=np.zeros(m.nv)
        self.nom=nominal[:,ai]
        self.arm_shift=None
        self.feedback_map=None
        self.vel=np.diff(self.nom,axis=0,prepend=self.nom[:1])/dt
        self.acc=np.diff(self.vel,axis=0,append=self.vel[-1:])/dt
        self.ext=np.zeros(m.nv)
        self.ref_log=[]
        self.push=push
        self.touch_ms=0.
        self.touch_state=np.zeros(22)
        self.seat_tau_ms=self.carry_blend=self.seat_blend=self.seat_fade=0.
        self.rate_damping=0.
        self.rate_state=np.zeros(22)
        self.release_damping=release_damping
        self.release_blend=release_blend
        self.parking_damping=parking_damping
        self.cut_damping=cut_damping
        self.withdraw_damping=withdraw_damping
        self.first_soft=first_soft
        self.third_soft=third_soft
        self.index_soft=index_soft
        if not 0. <= unload_blend <= 1.:
            raise ValueError('invalid release torque blend')
        self.unload_blend=unload_blend
        self.unload_feed=None
        if unload_feed:
            from ash_feed import ReleaseFeed
            self.unload_feed=ReleaseFeed(dt,unload_feed)
        self.extra_control=any((release_damping,release_blend,parking_damping,cut_damping,withdraw_damping,first_soft,third_soft,index_soft))
        if not (all(0. <= g <= 1.30 for g in (release_damping,parking_damping,cut_damping,withdraw_damping,first_soft,third_soft,index_soft))
                and 0. <= release_blend <= 1.):
            raise ValueError('invalid release control gains')
        self.torso=m.body('torso_link').id
    def pose(self,command):
        self.target=command[fi]
        self.req=command[ai]
        if self.arm_shift is not None:
            self.req=self.req+self.arm_shift[self.k]
            if self.feedback_map is not None and self.feedback_first<=self.k<self.feedback_stop:
                extra=self.feedback_map[self.k-self.feedback_first]
                residual=(self.req-self.nom[self.k]).reshape(2,7,1)
                self.req=self.req+(extra@residual).ravel()
        d.qpos[:]=self.state
        d.qvel[:]=self.qdot
        mj.mj_kinematics(m,d)
        mj.mj_comPos(m,d)
        return self.state[qidx]
    def update(self,j,P,data,forces=None,sites=None,cloth=None,save=False):
        dt=self.dt
        mj.mj_makeM(m,d);mj.mj_comVel(m,d);mj.mj_rne(m,d,0,self.bias);mj.mj_fullM(m,d,self.M)
        block=self.M[fv[:,None],fv]
        J,anchor,ades=self.controller.objectives(m,d,j,self.req,self.nom[j],self.vel[j],self.acc[j])
        base_load=self.bias[fv]+self.M[fv]@ades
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
        if self.touch_ms:
            self.shape_touch(touch,j*dt-.12)
        net=ext.sum(0)
        self.filter+=(ext-self.filter)*dt/(self.band+dt)
        self.k+=1
        kd=1.74*np.sqrt(self.kp*block.diagonal())
        err=self.target-self.x
        rate=self.ffvel[j]
        fr=m.dof_frictionloss[fv]*np.tanh(self.speed/.07)+m.dof_damping[fv]*self.speed
        act=base_load+block@np.clip(self.ffacc[j],-95.,95.)+fr*.97+self.kp*err+kd*(rate-self.speed)+touch
        if self.rate_damping or self.extra_control:
            self.damp_receiver(act,rate-self.speed,kd,j*dt-.12)
        if self.unload_feed is not None:
            self.unload_feed.adjust(j*dt-.12,act,block,kd,self.kp)
        motor=np.clip(act,-self.cap,self.cap)
        # Finger reaction prediction is causal. The plant sees the actual wrenches.
        ades[fv]=np.linalg.solve(block,motor+self.ext[fv]-base_load-fr)
        self.bias[fv]+=fr
        actual=self.tau_buffers.sum(0)
        plant=actual
        if self.push and 18.48<=j*dt-.12<18.6:
            # Unannounced lateral perturbation. No disturbance feedforward.
            plant=actual.copy()
            mj.mj_applyFT(m,d,np.array([0.,self.push,0.]),zero,d.xipos[self.torso],self.torso,plant)
        allacc=self.controller.solve(m,d,j,self.M,self.bias,plant,self.ext,motor,fv,J,anchor,ades,save)
        self.ext=actual
        self.qdot+=dt*allacc
        mj.mj_integratePos(m,self.state,self.qdot,dt)
        acc=allacc[fv];speed=self.qdot[fv];x=self.state[qidx[fi]]
        stop=(x<lo[fi])|(x>hi[fi])
        if save:self.ref_log.append(self.req.copy())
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

    def damp_receiver(self,act,error,kd,t):
        # Reject fast tracking errors while keeping the existing low-frequency
        # impedance. The additional torque is inside the normal actuator limits.
        from winding_support import smooth
        e=error[22:]
        self.rate_state+=self.dt/(.008+self.dt)*(e-self.rate_state)
        if 11.56<t<12.96:
            w=smooth((t-11.56)/.14)*smooth((12.96-t)/.26)
            act[22:]+=w*self.rate_damping*kd[22:]*(e-self.rate_state)
        if getattr(self,'extra_control',False):
            gain=self.release_damping*release_window(t)
            # Avoid extra preload during the long shared-grip phase.
            # This feedback acts only on the velocity tracking transient.
            u=t-(10.433 if t>=9. else 6.429)
            if -.013 < u < .022:
                w=smooth((u+.013)/.010)*smooth((.022-u)/.016)
                g=self.third_soft if t>=9. else self.first_soft
                correction=w*kd[22:]*(e-self.rate_state)
                act[22:27]+=g*correction[:5]
                act[27:31]+=self.index_soft*correction[5:9]
                act[31:35]+=g*correction[9:13]
            if self.withdraw_damping:
                u=t-(10.451 if t>=9. else 6.461)
                if 0.<u<.25:
                    gain+=self.withdraw_damping*smooth(u/.018)*smooth((.25-u)/.10)
            if 23.95<t<24.52:
                gain+=self.parking_damping*smooth((t-23.95)/.15)*smooth((24.52-t)/.18)
            if 20.30<t<20.82:
                gain+=self.cut_damping*smooth((t-20.30)/.17)*smooth((20.82-t)/.16)
            if gain:
                act[22:]+=gain*kd[22:]*(e-self.rate_state)

    def shape_touch(self,touch,t):
        # The 500 Hz sample is held, but feed its cancellation torque into
        # the left hand gradually. The plant still sees the instantaneous wrench.
        from winding_support import smooth
        x=touch[22:]
        # Change the cancellation torque only after the first contact impulse.
        # This is the causal servo state, never a filter on the output trajectory.
        ms=self.touch_ms
        if getattr(self,'seat_tau_ms',0.) and 11.924<t<13.15:
            fade=getattr(self,'seat_fade',0.)
            tail=smooth((fade-t)/.10) if fade else smooth((13.15-t)/.36)
            ms+=self.seat_tau_ms*smooth((t-11.924)/.04)*tail
        self.touch_state+=self.dt/(.001*ms+self.dt)*(x-self.touch_state)
        if 11.56<t<12.96:
            w=smooth((t-11.56)/.14)*smooth((12.96-t)/.26)
            x+=w*(self.touch_state-x)
        elif getattr(self,'unload_blend',0.):
            # Blend in the low-pass wrench estimate during the end of load sharing.
            # Preserve the original measured wrench on the plant and the right hand.
            u=t-(10.4 if t>=9. else 6.4)
            if -.006 < u < .092:
                weight=self.unload_blend*smooth((u+.006)/.024)*smooth((.092-u)/.036)
                x[:13]+=weight*(self.touch_state[:13]-x[:13])
        elif getattr(self,'release_blend',0.):
            x+=self.release_blend*release_window(t)*(self.touch_state-x)
        if getattr(self,'carry_blend',0.) and 12.96<t<20.86:
            w=smooth((t-12.96)/.32)*smooth((20.86-t)/.18)
            x+=self.carry_blend*w*(self.touch_state-x)
        if getattr(self,'seat_blend',0.) and 20.86<t<24.86:
            w=smooth((t-20.86)/.16)*smooth((24.86-t)/.19)
            x+=self.seat_blend*w*(self.touch_state-x)

    def export(self):
        z=super().export()
        z.update(self.controller.export())
        z.update(push=self.push,arm_ref=np.array(self.ref_log),stance_q=self.controller.initial)
        return z


def release_window(t):
    """Weight for the two left-hand unloads. No overlap with the last catch."""
    from winding_support import smooth
    u=t-4. if t>=9. else t
    if not 6.30<u<6.74:
        return 0.
    return smooth((u-6.30)/.10)*smooth((6.74-u)/.16)
