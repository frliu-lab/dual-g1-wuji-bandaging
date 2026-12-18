"""Use finger articulation to re-seat the grasp without a wrist/torso conflict."""
from dex_sim import *
import hand_tool
from scipy.spatial.transform import Rotation
def move(y,X,A,rot):
    q0=y[29:].copy()
    physical(y,X,A)
    U=Rotation.from_rotvec(A*np.deg2rad(rot)).as_matrix()
    goal=(tips()[1]-X)@U.T+X
    q=q0.copy()
    S=clarabel.DefaultSettings();S.verbose=False
    rlo=np.minimum(lo[29:]+.002,q0);rhi=np.maximum(hi[29:]-.002,q0)
    for it in range(9):
        physical(np.r_[y[:29],q],X,A)
        J=np.vstack([pointjac(b,p)[:,29:] for b,p in zip(bodies[1],tips()[1])])
        r=(goal-tips()[1]).ravel()
        M=[np.eye(29),-np.eye(29)];h=[rhi-q,q-rlo]
        for c in d.contact:
            if not check(c) or c.dist>.003 or not any(31<=b<=60 for b in m.geom_bodyid[c.geom]):continue
            b,u=m.geom_bodyid[c.geom]
            a=c.frame[:3]@(pointjac(u,c.pos)-pointjac(b,c.pos))[:,29:]
            if np.linalg.norm(a)<1.e-7:continue
            gap=.0017 if 'torso' in ' '.join(map(label,c.geom)) else .00063
            M.append(-a[None,:]);h.append([c.dist-gap])
        M=np.vstack(M);h=np.concatenate(h)
        W=np.diag([20]*7+[1]*13+[2]*9)
        H=W+J.T@J*1.e8
        g=W@(q-q0)-1.e8*J.T@r
        sol=clarabel.DefaultSolver(sp.csc_matrix(np.triu(H)),g,sp.csc_matrix(M),h,[clarabel.NonnegativeConeT(len(h))],S).solve()
        if str(sol.status) not in ('Solved','AlmostSolved'):raise ValueError(sol.status)
        step=np.array(sol.x)
        q+=step
        if np.max(abs(step))<.00001:break
    physical(np.r_[y[:29],q],X,A)
    return q-q0,np.max(abs(goal-tips()[1]))*1e3
def build_path(deg=7):
    z=dict(np.load(work/'contact9.npz'))
    shape=np.load(work/'final.npz')
    arr=shape['dq'].copy()
    t=shape['t']
    curve=smooth5((t-13.02)/.6)*smooth5((21.93-t)/1.16)
    change=np.zeros_like(arr[:,29:])
    m.geom_margin[:]=.0036
    err=0
    for k in np.flatnonzero(curve>0):
        j=k*20
        d.qpos[:]=z['body_q'][j]
        X,A=z['x'][j],z['axis'][j]
        y=z['q'][j]
        step,e=move(y,X,A,curve[k]*deg)
        err=max(err,e);change[k]=step
    if not np.isfinite(err) or err>.01:raise RuntimeError('Grip tracking failed during IK')
    from scipy.ndimage import gaussian_filter1d
    print('pivot',deg,'max error mm',err,'step',np.max(abs(np.diff(change,axis=0))),'peak',np.max(abs(change)))
    change=gaussian_filter1d(change,.7,axis=0)
    arr[:,29:]+=change
    np.savez(work/f'pivot{deg}.npz',dq=arr,t=t)
if __name__=='__main__':build_path(int(sys.argv[1]))
