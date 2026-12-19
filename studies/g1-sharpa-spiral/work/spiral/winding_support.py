"""Receiver-side preload and torque-driven fingertip adjustments at 500 Hz."""
import numpy as np

def smooth(x):
    s=max(0.,min(1.,x))
    return s**3*(10.-15.*s+6.*s*s)

class TransferSupport:
    """All shifts and counter-roll arc lengths use millimetres. Force redistribution
    uses newtons. All clocks are relative to winding onset. The legacy control
    path has exactly zero increments when these options are omitted.
    """
    original=('anticipate','preload','counter','recover','donor','shift_mm',
           'redistribute','extend_trim','regrip','second')
    names=original+('index_share','align_mm','spread_ratio','tail_share','first_scale','second_only','pad_boost','align_time','thumb_lift_mm','settle_gain')

    def __init__(self,params):
        self.opts={k:float(params.pop(k,0.)) for k in self.names}
        if not np.isfinite(list(self.opts.values())).all() or self.opts['extend_trim']<0.:
            raise ValueError('Invalid transfer support parameters')
        self.__dict__.update(self.opts)
        self.arc=self.arc_m=0.
        self.effort=0.
        self.shift=self.reserve=self.align=self.opening=0.
        self.log=[]

    def ramp(self,t):
        if not self.anticipate:return np.clip((t-6.79)/.20,0.,1.)
        return smooth((t-6.79+self.anticipate)/.24)

    def load(self,t,tension,goal,stable):
        # Winding phase clock starts at 5.60 s. All inputs precede the current step.
        # Right tripod takes over twice. Redistribute normal loads as the
        # left fingers unload and pre-empt the short axial traction transient.
        if .51<t<6.74:
            u=t-4. if t>=4.5 else t
            onset=smooth((u-.68-self.align_time)/.17)
            if t<4.5:onset*=0. if self.second_only else 1.+self.first_scale
            support=onset*smooth((1.35-u)/.28)
            # Allow a small additional common pinch only when web load drops.
            if self.settle_gain and t<1.4:
                weight=smooth((u-.82)/.085)*smooth((1.17-u)/.14)
                goal[:3]*=1.+weight*self.settle_gain*smooth((.32-tension)/.21)
            exit_load=smooth((u-1.91)/.24)*smooth((2.65-u)/.18)
            share=self.index_share*support-self.tail_share*exit_load
            goal[1]+=share+self.pad_boost*support
            goal[2]-=share
            self.align=.001*self.align_mm*onset*smooth((2.41-u)/.61)
        else:self.align=0.
        if not 1.55<t<7.96:return
        # Increase right pad normal loads as the web reaction falls approaching
        # either hand-back. Let the extra load decay before the final release.
        window=sum(smooth((t-start)/.17)*smooth((start+.73-t)/.19) for start in (1.91,5.91))
        self.reserve+=.002/.030*(window*(self.regrip+self.donor*smooth((.35-tension)/.22))-self.reserve)
        goal[:3]*=1.+self.reserve
        middle=self.second*smooth((t-2.33)/.11)*smooth((2.69-t)/.12)
        goal[5]+=middle
        goal[4]-=middle
        w=smooth((t-6.22)/.15)*smooth((7.01-t)/.16)
        low=smooth((.21-tension)/.16)
        self.effort+=.002/.022*(w*self.preload*low-self.effort)
        goal[3:]*=1.+self.effort
        trim=self.redistribute*smooth((t-6.37)/.12)*smooth((6.75-t)/.12)
        goal[5]+=trim
        goal[4]-=trim
        self.opening=.001*self.thumb_lift_mm*smooth((t-6.675)/.097)*smooth((7.03-t)/.19)*smooth(stable[1]/.08)
        self.shift=.001*self.shift_mm*smooth((t-5.21)/.7)*smooth((6.56-t)/.42)
        # Roll the receiving tripod back slightly, then return the pads slowly.
        active=smooth((t-6.51)/.34)*smooth((7.53-t)/.60)
        rate=self.recover*low*w*min(1.,stable[1]/.05)
        self.arc+=.002*(rate-self.arc/.32)
        self.arc=min(2.5,self.arc)
        self.arc_m=(self.counter*active+self.arc)*.001
        self.log.append((t+5.6,tension,self.effort,self.arc_m,self.shift,self.reserve,trim+middle))
        if t>7.9:self.arc_m=0.

    def guide(self,correction,A,normal):
        if self.arc_m:correction[3:]-=self.arc_m*np.cross(A,normal[3:])
        if self.shift:correction[1]+=self.shift*A
        if self.opening:correction[0]+=self.opening*normal[0]
        if self.align:
            correction[1]+=self.align*A
            correction[2]-=self.spread_ratio*self.align*A

    def export(self):
        return dict(**self.opts,receiver_log=np.asarray(self.log))

