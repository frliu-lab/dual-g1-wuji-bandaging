from letgo import *
from pathlib import Path
dest=out/'complete'
dest.mkdir(exist_ok=True)
ref=np.load(folder/'curl.npz')['q']
phi0=phase[0]-np.arccos(.074/radius_track[0])
normal=radial(phi0); back=radial(phi0+np.pi/2)
F=np.array([normal,axis,back])
pre=2.
def lead(t):
    return reels[0]+normal*(.040*(1-smooth((t+1.92)/.64))-.0022*(1-smooth((t+1.08)/.4)))+back*(.0105-(reels[0]-center)@back)*(1-smooth((t+1.09)/.90))
def intro():
    # Fit the three fingertips on a translating roll with constant axis.
    base=ref[0]
    pose(base,reels[0])
    tips0=tips()[1].copy()
    traj=[base.copy()]
    for t in -np.arange(1,51)/25:
        q=traj[-1].copy()
        x=lead(t)
        for it in range(9):
            pose(q,x)
            C,f=avoid(.00055)
            J=np.vstack([pointjac(b,p) for b,p in zip(bodies[1],tips()[1])])
            e=(tips0+(x-reels[0])-tips()[1]).ravel()
            reg=np.diag(np.r_[np.ones(29)*.05,np.ones(7)*.0015,np.ones(22)*.0025])
            try:dq=qp(np.vstack([J,reg]),np.r_[e,reg@(base-q)],C,f,q,.06)
            except ValueError: dq=qp(J,e,*avoid(.0001),q,.09)
            q+=dq*.85
        traj.append(q)
    traj=np.array(traj[::-1])
    errs=[];bad=[]
    for t,q in zip(np.arange(-50,1)/25,traj):
        pose(q,lead(t))
        errs.append(np.linalg.norm(tips()[1]-tips0-(lead(t)-reels[0]),axis=1).max()*1000)
        for c in d.contact:
            if check(c) and c.dist<0:bad.append((-c.dist,t,*[label(g) for g in c.geom]))
    print('start',max(errs),max(bad,default=0),abs(np.diff(traj,axis=0)).max()*25)
    np.savez(dest/'intro.npz',q=traj)
if __name__=='__main__':intro()

