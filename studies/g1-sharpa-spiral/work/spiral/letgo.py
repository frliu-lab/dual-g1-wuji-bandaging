from coupled import *
from fabric import basis
def smooth(v):
    v=np.clip(v,0,1)
    return v*v*(3-2*v)
def rest(X,A,t):
    # narrow receiving cradle under the bare roll
    rx=unit(front-A*(front@A))
    B=np.column_stack([rx,A,np.cross(rx,A)])
    p=X-B[:,2]*(np.sqrt(.0295**2-.006**2)+.0012*(1-smooth((t-8.4)/.22)))-A*(.112*(1-smooth((t-8.04)/.36)))
    d.mocap_pos[2]=p;d.mocap_quat[2]=np.roll(Rotation.from_matrix(B).as_quat(),1)
    return p,B
def qp(J,b,C,f,q,limit=.04):
    mat=sp.csc_matrix(np.vstack([np.eye(len(q)),-np.eye(len(q)),*C]))
    rhs=np.r_[np.minimum(hi-q,limit),np.minimum(q-lo,limit),f]
    H=sp.csc_matrix(np.triu(J.T@J+np.eye(len(q))*.00002))
    sol=clarabel.DefaultSolver(H,-J.T@b,mat,rhs,[clarabel.NonnegativeConeT(len(rhs))],settings).solve()
    if sol.status not in (clarabel.SolverStatus.Solved,clarabel.SolverStatus.AlmostSolved):raise ValueError(str(sol.status))
    return np.array(sol.x)
def avoid(distance=.001):
    C=[];f=[];got=set()
    for c in sorted(d.contact,key=lambda x:x.dist):
        if c.dist>.004 or not check(c):continue
        pair=tuple(c.geom)
        if pair in got:continue
        got.add(pair)
        a,b=m.geom_bodyid[c.geom]
        C.append(-c.frame[:3]@(pointjac(b,c.pos)-pointjac(a,c.pos)))
        f.append(c.dist-distance)
    return C,f
def adjust(qs,z):
    for _ in range(5):
        interp=CubicSpline(T,qs)
        sets=[([],[]) for _ in range(2)]
        for j in range(2060,2081,2):
            k=j/20
            physical(interp(k),z['x'][j],z['axis'][j])
            C,f=avoid(.00036)
            for i in range(2):
                for c,lim in zip(C,f):
                    if lim>.002:continue
                    sets[i][0].append(c);sets[i][1].append(lim)
        for idx,(C,f) in enumerate(sets):
            J=np.diag(np.r_[np.ones(7)*.5,np.ones(22)*.2,np.ones(24)*100,np.ones(5)*.8])
            dq=qp(J,np.zeros(58),C,f,qs[103+idx])
            qs[103+idx]+=dq*.7
    return qs
def release(q,X,A):
    rest(X,A,8.7)
    physical(q,X,A)
    initial=tips().copy()
    rel=initial[1]-X
    outward=unit(rel-(rel@A)[:,None]*A)
    path=[q.copy()]
    for n in range(1,41):
        q0=path[-1].copy()
        t=n/25
        sep=smooth(t/.5)
        lower=smooth((t-.32)/1.24)
        apart=smooth((t-.28)/1.22)
        dx=np.array([-.028,.085,-.093])*lower
        targets=initial.copy()
        targets[1]+=sep*outward*.014+dx
        targets[0]+=np.array([-.054,-.12,.022])*apart
        for _ in range(8):
            physical(q0,X,A)
            x=tips()
            J=np.vstack([pointjac(b,p) for b,p in zip(bodies.ravel(),x.reshape(6,3))])
            C,f=avoid(.00034)
            for h in caps[1]:
                p=d.geom_xpos[h]
                r=p-X;hgt=r@A
                if abs(hgt)>.072:continue
                N=unit(r-hgt*A)
                C.append(-N@pointjac(m.geom_bodyid[h],p))
                f.append(N@r-.0365-min(sep*.010,.004))
            reg=.008
            try:
                dq=qp(np.vstack([J,reg*np.eye(58),.014*np.eye(58)]),np.r_[(targets-x).ravel(),reg*(q-q0),.014*(path[-1]-q0)],C,f,q0)
            except ValueError:
                dq=qp(J,(targets-x).ravel(),*avoid(.00008),q0)
            q0+=dq*.78
        path.append(q0)
    return np.array(path)
if __name__=='__main__':
    z=dict(np.load(folder/'full.npz'))
    qs=adjust(np.load(folder/'clean.npz')['q'],z)
    np.savez(folder/'clear.npz',q=qs)
    q0=qs[-1]
    path=release(q0,z['x'][-1],z['axis'][-1])
    print('release speed',abs(np.diff(path,axis=0)).max()*25)
    physical(path[-1],z['x'][-1],z['axis'][-1])
    print(tips())
    np.savez(folder/'withdraw.npz',q=path)

