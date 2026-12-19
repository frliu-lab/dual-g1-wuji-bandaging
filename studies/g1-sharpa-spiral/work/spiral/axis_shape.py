"""Approach the bandage end with slower thumb extension before it bears pressure."""
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from nip_exact import Links,m,d,mj,work
from nip_surface import surface
from nip_sim import qidx,check,label,arm

def soften(t):
    r=np.clip(t,0,1)
    return r**3*(10.+r*(-15.+6.*r))
def make(amount):
    t=np.arange(801)/25
    dq=np.zeros((801,58))
    dq[:,9]=-np.deg2rad(amount)*soften((t-26.07)/.37)*soften((26.68-t)/.18)
    return dict(t=t,dq=dq)

def test(z,amount):
    ref=make(amount)
    hand=Links('right')
    v=CubicSpline(ref['t'],ref['dq'],bc_type='clamped')
    faults=[]
    for k in range(2590,2682):
        j=k*5
        d.qpos[:]=z['body_q'][j]
        d.qpos[qidx]+=v(.01*k)
        mj.mj_fwdPosition(m,d)
        V,F=surface(z,k)
        hand.check(k,V,F,V.min(0),V.max(0))
        for c in d.contact:
            if c.dist<0 and check(c) and any('right_thumb' in label(h) for h in c.geom):
                faults.append([k,*[label(h) for h in c.geom]])
    q=z['q'][::20,9]+ref['dq'][:,9]
    print(amount,np.abs(np.diff(q)).max()*180/np.pi,len(faults),faults[:1],[(name,len(g)) for name,g in hand.events.items() if g])
if __name__=='__main__':
    m.geom_size[arm,0]=.046  # same reduced forearm as nip_sim beyond 24.8 s
    for k in (2,4,6):
        np.savez_compressed(work/('thumbEase'+str(k)+'.npz'),**make(k))
    for key in ('braid3','braid3Half'):
        with np.load(work/(key+'.npz')) as src:
            z={k:src[k] for k in ('q','x','axis','refine','web','rows','body_q','logkey')}
        for k in (0,2,4,6):test(z,k)

