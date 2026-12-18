"""Retiming of two high-spin transits. Keep contact generation and Coulomb parameters intact."""
from dynamic_path import *
from tool_audit import clearance
dest=out/'servo'
dest.mkdir(exist_ok=True)
source=dict(np.load(work/'hand.npz'))
ts=np.arange(217)/25+10.6
def candidate(speed,zones):
    # Local time density over the original path, normalized per transit.
    from scipy.interpolate import PchipInterpolator
    u=ts.copy()
    for start,end,*peaks in zones:
        grid=np.linspace(start,end,2001)
        s=(grid-start)/(end-start)
        mask=smooth5(np.minimum(s,1-s)/.12)
        density=np.zeros(len(grid))
        for pos,width,amp in peaks:density+=amp*np.exp(-.5*((grid-pos)/width)**2)
        a=1+mask*(density*speed-1)
        minimum=(len(grid)-a.sum())/mask.sum()
        assert minimum>0
        a+=minimum*mask
        T=np.cumsum(a)
        mapgrid=start+(end-start)*(T-T[0])/(T[-1]-T[0])
        active=(ts>=start)&(ts<=end)
        u[active]=PchipInterpolator(mapgrid,grid)(ts[active])
    return CubicSpline(ts,source['q'])(u)
def run(q,dt=.0005,mass=.038,mu=.78,printinfo=True,push=0.):
    time=np.arange(10.60,19.16,dt)
    tk=np.linspace(10.6,19.16,2141)
    qs=CubicSpline(ts,q)(tk)
    pad=[];ori=[]
    for row in qs:
        d.qpos[qidx]=row
        mj.mj_kinematics(m,d)
        R=d.xmat[bodies[0]].reshape(3,3,3)
        ori.append(R)
        pad.append(d.xpos[bodies[0]]+np.einsum('ijk,ik->ij',R,m.geom_pos[padids[0]]))
    p=CubicSpline(tk,pad)(time)
    rot=CubicSpline(tk,ori)(time)
    vel=rot[1:]@rot[:-1].transpose(0,1,3,2)
    w=np.zeros_like(p)
    w[1:]=(vel[:,:,[2,0,1],[1,2,0]]-vel[:,:,[1,2,0],[2,0,1]])*(.5/dt)
    loads=np.zeros((len(time),4))
    loads[(time>14.879)&(time<15.0135),0]=.45
    loads[(time>13.62)&(time<13.78),3]=-push
    v=Cutter(dt,tp.C0,tp.B0,p[0],mass,mu).batch(p,w,loads)
    active=(time>=11.6)&(time<=18.22)
    ratio=v[:,16:19]/np.maximum(mu*v[:,13:16],1.e-8)
    if printinfo:
        stat=[np.round([time[sel][np.argmax(ratio[sel].max(1))],ratio[sel].max(),np.min(v[sel,13:16]),v[sel,19:22].sum()*dt],4) for sel in (active&(time<14),active&(time>16))]
        print('speed',abs(np.diff(qs,axis=0)).max()/.004,'gap',clearance(v).min().round(3),'timing',stat)
    return time,v,ratio
zones=[[11.62,13.75,(12.56,.115,1),(12.68,.06,.26)],[16.1,18.20,(17.30,.13,1),(17.18,.065,.35)]]


def smooth_joint(q0,weight=.005,reg=.22,wt=.04,iterations=5,limit=.13):
    # Block tridiagonal SQP. Preserve 9 Cartesian contact coordinates.
    import scipy.sparse as sp
    import clarabel
    import bare,manual_audit as aud
    M,D=bare.m,bare.d
    t,v,_=run(q0,printinfo=False)
    q=q0.copy()
    try:
        m=aud.model;d=aud.buf
        m.geom_margin[:]=.0017
        bare.m,bare.d=m,d
        for start,end in [(11.53,13.72),(16.12,18.29)]:
            ids=np.flatnonzero((ts>start)&(ts<end))
            nt=len(ids)
            Q=q[ids,:29]
            target=[]
            for i in ids:
                physical(q0[i],reels[-1]+shift,axis)
                target.append(tips()[0].copy())
            H=sp.eye(nt*29,format='csc')
            mat=np.eye(nt+6)
            diff=sp.kron(sp.vstack([reg*sp.eye(nt+6),np.diff(mat,n=1,axis=0)*wt,np.diff(mat,n=2,axis=0),np.diff(mat,n=3,axis=0)*1.2]),sp.eye(29),format='csc')
            diffq=diff[:,3*29:-3*29]
            base=q0[ids[0]-3:ids[-1]+4,:29].copy()
            for it in range(iterations):
                Js=[];errors=[];constraints=[];slacks=[];rows=[];cols=[];values=[]
                for k,i in enumerate(ids):
                    aud.settools(m,d,v[np.argmin(abs(t-ts[i]))])
                    pose=q[i].copy()
                    pose[25]-=.129*(np.exp(-((ts[i]-11.56)/.54)**4)+np.exp(-((ts[i]-18.27)/.54)**4))
                    physical(pose,reels[-1]+shift,axis)
                    gaps=set()
                    for c in sorted(d.contact,key=lambda c:c.dist):
                        if c.dist>.0025 or tuple(c.geom) in gaps:continue
                        gaps.add(tuple(c.geom))
                        g,h=c.geom
                        n1,n2=sorted([label(g),label(h)])
                        if n1.startswith('grip') and n2.endswith(('cap','elastomer')) and n2.startswith(('right_thumb','right_index','right_middle')):continue
                        a,b=m.geom_bodyid[c.geom]
                        A=(c.frame[:3]@(pointjac(b,c.pos)-pointjac(a,c.pos)))[:29]
                        idx=np.flatnonzero(abs(A)>1.e-9)
                        if len(idx)==0:continue
                        rows.extend([len(slacks)]*len(idx));cols.extend(29*k+idx);values.extend(-A[idx])
                        slacks.append(c.dist-min(.00084,max(.00022,c.dist+.0003)))
                    p=tips()[0].copy()
                    Js.append(np.vstack([pointjac(b,pj)[:,:29] for b,pj in zip(bodies[0],p)]))
                    errors.append((p-target[k]).ravel())
                J=sp.block_diag(Js,format='csc')
                cons=sp.csc_matrix((values,(rows,cols)),shape=(len(slacks),nt*29))
                mat=sp.vstack([H,-H,cons],format='csc')
                rhs=np.r_[np.minimum(hi[:29]-Q,limit).ravel(),np.minimum(Q-lo[:29],limit).ravel(),slacks]
                W=weight*max(.04,1-it/(iterations-1)*1.17)
                K=sp.triu(J.T@J+(W**2)*(diffq.T@diffq),format='csc')
                current=q[ids[0]-3:ids[-1]+4,:29].copy()
                pref=diff@current.ravel()
                pref[:base.size]-=reg*base.ravel()
                grad=J.T@np.array(errors).ravel()+W**2*(diffq.T@pref)
                sol=clarabel.DefaultSolver(K,grad,mat,rhs,[clarabel.NonnegativeConeT(len(rhs))],settings).solve()
                if sol.status not in (clarabel.SolverStatus.Solved,clarabel.SolverStatus.AlmostSolved):
                    raise ValueError(str(sol.status))
                dq=np.array(sol.x).reshape(-1,29)
                Q+=dq
                q[ids,:29]=Q
    finally:
        m.geom_margin[:]=0.
        bare.m,bare.d=M,D
    return q
if __name__=='__main__':
    # The global acceleration/jerk regularizer preserves the Cartesian targets.
    # These are nominal paths, test the actual contacts with the servo simulation.
    q=smooth_joint(candidate(1.7,zones),weight=.008,reg=.055,wt=.14,iterations=6)
    np.savez(dest/'seat_best.npz',q=q,reach=source['reach'])
    for dt in (.0005,.00025):
        t,v,r=run(q,dt,push=.1)
        carry=(t>11.56)&(t<18.27)
        print('carry max friction ratio',r[carry].max(),'minimum normal N',v[carry,13:16].min())
        assert r[carry].max()<.75 and v[carry,19:22].max()==0

