"""MS-Human-700 lift with pressure-aware handoff and a coordinated release."""
import numpy as np

from alternate import DAMPING, DT_CONTROL, run as simulate
from shared import DIR as PREVIOUS, pulse
from muscle import smooth
from onset import Onset
from soft_reflex import project

DIR = PREVIOUS.parent/'soft'
DIR.mkdir(exist_ok=True)

# Offline fit for this roll. The first 18 coordinates parameterize muscle
# allocation torque targets. The final six adjust right arm/wrist alignment.
BIAS = np.array([
    1.8346554732756208, -3.306770003270211, -0.8895730879250565, 0.9773872056313678,
    0.037349616207667795, -0.036508527800413325, -0.005839492713333967, -0.0006694559797909136,
    1.584504646913826, 1.9302127921579015, 0.9601605313646481, -0.3879333345196299,
    -1.4427771518073258, -0.8508088266036063, 2.79552674404376, -1.3014428791934547,
    0.5095902507559691, -1.3064695098267154, 0.8722117220587844, 0.17029319394640852,
    0.28695748849304203, -0.24169284378229153, 0.17015024134908058, -0.21104710204190938,
])
# Two short muscle and wrist adjustments, indexed relative to reverse transfer.
TRIM = np.array([
    -0.22833162310195496, 0.3315239464320776, 0.22914527971979287, 0.05615507343062201,
    -0.14758003441880768, -0.05970643977824556, -0.13675398052619572, 0.1364024379849117,
    0.06633950871057646, -0.07193220189459679, -0.05259696750580303, 0.045349825489546754,
    0.13581406683289995, 0.07482978046779577, -0.19698385384106623, 0.18952369429731034,
    -0.15310250671438907, 0.20135793187866496, -0.008140754740327666, -0.05144340386443014,
    0.07664413820824396, 0.18255408993217473, 0.04194786037441284, 0.164792586121822,
])


class Soft(Onset):
    separating=False

    def steer(self,m,d,t,roll):
        # The primary tactile controller runs at 250 Hz. This predictive
        # layer uses the simulator contact state every physics step.
        ret,_,swap = self.timers[:3]
        if 1.638<=t<1.82:
            project(self,m,d,roll,.94,.2,9)
        elif ret>0 and 1.39<=t-ret<1.6:
            project(self,m,d,roll,.915,.75,9)
        elif swap>0 and .55-1.e-9<=t-swap<.68-1.e-9:
            project(self,m,d,roll,.94,4.,10,True)

    def joints(self,t):
        q=super().joints(t)
        if self.exit is None:
            return q
        # The withdrawal spline already starts and ends at low speed.
        # Undo the second ease-in curve in the inherited arm reference.
        for h,start,direction in [(1,self.exit,1.),(1,self.timers[0],-1.),(0,self.timers[4],1.)]:
            if start<0:
                continue
            w=(t-start)/1.05
            if not 0<w<1.:
                continue
            u=w if direction>0 else 1.-w
            s=smooth(u)
            q[20*h:20*h+20]+=self.withdraw(s+(u-s))-self.withdraw(s)
        if self.timers[2]>0:
            dt=t-self.timers[2]-.548
            q[14:20]+=BIAS[18:24]*.0004*pulse(dt,-.112,.108,.016,.54)
            a=pulse(dt,-.044,.048,.024,.21)
            b=pulse(dt,-.014,.024,.012,.19)
            q[14:20]+=.00024*(a*TRIM[12:18]+b*TRIM[18:24])
        return q

    def adapt_torque(self,m,d,t,h,qs,tau):
        super().adapt_torque(m,d,t,h,qs,tau)
        if h or self.timers[2]<0:
            return
        dt=t-self.timers[2]-.548
        curve=pulse(dt,-.112,.108,.014,.28)
        tau[-4:]+=BIAS[:4]*.01*curve
        tau[-4:]+=BIAS[4:8]*.008*pulse(dt,-.036,.036,.002,.04)
        tau[12:17]+=BIAS[8:13]*.012*curve
        tau[:5]+=BIAS[13:18]*.012*curve

    def cycle(self,m,d,t,obs):
        super().cycle(m,d,t,obs)
        if self.timers[2]<0:
            return
        dt=t-self.timers[2]-.548
        if -.042<dt<.07:
            a=pulse(dt,-.04,.04,.008,.06)
            b=pulse(dt,-.012,.016,.012,.04)
            # Additional recruitment of FDSL, FDPL, EDCL, EDM, ADM and FDM.
            ix=[43,47,51,55,66,67]
            residual=(.5*a*TRIM[:6]+b*TRIM[6:12])*np.array([.012,.005,.04,.02,.015,.01])
            d.ctrl[ix]=np.clip(d.ctrl[ix]+residual,0.,.89)

    def preshape(self,t,h,targets):
        super().preshape(t,h,targets)
        if h==0 and self.timers[2]>0:
            # Relax the donor fingers together after the little finger clears.
            w=pulse(t-self.timers[2],.62,.21,1.96,.72)
            bend=np.array([1.,.52,.28])
            targets[5:8]-=w*.015*bend
            targets[9:12]-=w*.012*bend
            targets[14:17]-=w*.010*bend
            targets[:5]-=w*.021*np.array([.62,.12,.6,.4,.3])
            # Ease little-finger extension after separation to avoid a sharp recoil.
            relax=pulse(t-self.timers[2],.58,.049,1.04,.45)
            targets[-4:]+=np.array([0.,.036,.012,0.])*relax


def run(hz=2000, *, p=None, verbose=False, stop=22.5):
    if p is None:
        with np.load(DIR/'grasp.npz') as data:
            p=dict(data)
    return simulate(hz,p=p,verbose=verbose,stop=stop,controller=Soft)
