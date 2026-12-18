"""Screen the separated cloth on a recorded trajectory; no coupled claims."""
from feed_replay import replay, FOLDER
from feed_pair import schedule
from feed_test import check
import numpy as np
import sys
def screen(key,k,margin=.00085,activation=0.):
    p=schedule(key)
    def opt(lib):
        a=lib.lib
        a.reinforcement(p['thumb'],p['tp_l'],p['thumb_r'],p['tp_r'],p['edge_k'],p['edge_pad'])
        a.support(p.get('mid_k',0.),p.get('mid_pad',.002),p.get('dist_k',0.),p.get('dist_pad',.002))
        a.blend(p['zone'],p['pinky'],1.,5.)
        a.flap(k,margin)
        a.activation(activation)
    force=[]
    def exit_shape(strip,t):
        if t>19.:force.append(strip_load())
        def smooth(x):
            x=min(1.,max(0.,x))
            return x**3*(10-15*x+6*x*x)
        def ramp(t):
            return smooth((t+.19)/.47)*smooth((p.get('decay',1.70)-t)/.86)
        strip.extra_angle=p.get('exit_angle',0.)*(ramp(t)+ramp(t-4.))
    from feedcloth import lib
    strip_load=lib.pressure
    z=replay(FOLDER/(key+'.npz'),module='feedcloth',configure=opt,before_step=exit_shape,**{i:p[i] for i in ('density','padding')})
    h=np.flatnonzero(z['logkey'][:,1]>0)
    b=(z['bonds'][:,55]>=0).sum(1)
    print(key,k,'bond time',np.flatnonzero(b>0).min(initial=9999)/100,'peak',z['logkey'][:,1].max(),'first',h[0]/500 if len(h) else None,'early',b[h[0]//5-1] if len(h) else 0,'final',b[-1],flush=True)
    print('force',activation,round(max(force[:3900]),4),round(max(force[3900:]),4))
    check('flap',z,hz=25,begin=24.8,end=29.9,grid=6)
if __name__=='__main__':screen(sys.argv[1],float(sys.argv[2]),activation=float(sys.argv[3]) if len(sys.argv)>3 else 0.)

