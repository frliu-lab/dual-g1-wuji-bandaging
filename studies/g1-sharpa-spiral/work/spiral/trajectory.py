from refine import *
import time
I=sp.eye(200)
D=sp.diags([-1.,1.],[0,1],shape=(199,200)).tocsr()
DD=D[1:]-D[:-1]
reg=sp.kron(2.5*I+30*D.T@D+1250*DD.T@DD,sp.eye(58),format='csc')
settings.max_iter=25
settings.tol_gap_rel=2e-4
def improve(qs,initial,it,pinch=0,dense=False):
    As=[];hs=[];Js=[];es=[]
    for k,q in enumerate(qs):
        pos,goals=reference(k)
        update(q,pos)
        cons=[];lim=[];rows=[];target=[]
        got=set()
        for c in sorted(d.contact,key=lambda c:c.dist):
            if not collision(c) or c.dist>.0035:continue
            pair=tuple(c.geom)
            if pair in got:continue
            got.add(pair)
            a,b=m.geom_bodyid[c.geom]
            n=c.frame[:3]
            J=n@(jac(b,c.pos)-jac(a,c.pos))
            if np.linalg.norm(J)<1e-6:continue
            cons.append(-J*1000)
            lim.append(c.dist*1000-((.18 if pinch else .09) if roll in pair else .36))
        for i,(goal,w,posture) in enumerate(goals):
            for j,g in enumerate(tip[i]):
                if w<.6:continue
                pts=np.zeros(6)
                dist=mj.mj_geomDistance(m,d,g,roll,.35,pts)
                if not 1e-9<abs(dist)<.35:continue
                J=((pts[:3]-pts[3:])/dist)@jac(m.geom_bodyid[g],pts[:3])
                wt=((1+pinch) if j<2 else .14)*w**4
                rows.append(J*1000*wt)
                target.append((.24+45*(1-w)-dist*1000)*wt)
            if pinch and w>.65:
                # Express opposition in the plane perpendicular to the spool axis.
                pair=tip[i][:2]
                pp=[d.geom_xpos[g] for g in pair]
                jacs=[jac(m.geom_bodyid[g],p) for p,g in zip(pp,pair)]
                for direction in [front,up]:
                    wt=pinch*.033*w**5
                    rows.append(wt*1000*direction@sum(jacs))
                    target.append(wt*1000*direction@(2*pos-sum(pp)))
                for p,J in zip(pp,jacs):
                    wt=pinch*.043*w**4
                    rows.append(wt*1000*axis@J)
                    target.append(wt*1000*(axis@(pos-p)+(.029 if i else -.029)))
        As.append(sp.csc_matrix(np.array(cons).reshape(-1,58)))
        hs.extend(lim)
        Js.append(sp.csc_matrix(rows))
        es.extend(target)
    A=sp.block_diag(As,format='csc')
    obj=sp.block_diag(Js,format='csc')
    r=qs.ravel()
    step_lim=.065 if it<6 else .035
    M=sp.eye(r.size)
    # shared slack for each frame
    slack=sp.csc_matrix((np.full(A.shape[0],-1.),(np.arange(A.shape[0]),np.repeat(np.arange(200),[a.shape[0] for a in As]))),shape=(A.shape[0],200))
    margin=.002 if dense else 0.
    if dense:
        from scipy.interpolate import CubicSpline
        grid=np.arange(.5,199,1.)
        if dense==2:
            grid=np.unique(np.r_[grid,8:15:.125,24:31:.125,64:74:.25,107:116:.125,122:131:.125,160:170:.25])
            grid=grid[grid%1>0]
        P=CubicSpline(np.arange(200),np.eye(200))(grid)
        P[abs(P)<.015]=0.
        mids=[];midx=[]
        for k,(q,theta) in enumerate(zip(CubicSpline(np.arange(200),qs)(grid),CubicSpline(np.arange(200),phase)(grid))):
            pos=center+axis*(.035-.031*(theta-phase[0])/(2*np.pi))+orbit*radial(theta)
            update(q,pos)
            got=set()
            for c in sorted(d.contact,key=lambda c:c.dist):
                if not collision(c) or c.dist>.00085:continue
                pair=tuple(c.geom)
                if pair in got:continue
                got.add(pair)
                a,b=m.geom_bodyid[c.geom]
                n=c.frame[:3]
                J=n@(jac(b,c.pos)-jac(a,c.pos))
                if np.linalg.norm(J)<1e-6:continue
                mids.append(-J*1000);midx.append(k)
                hs.append(c.dist*1000-(.13 if roll in pair else .30))
        middle=sp.kron(sp.csc_matrix(P),sp.eye(58),format='csr')
        midJ=sp.csr_matrix((np.array(mids).flatten(),(np.repeat(np.arange(len(mids)),58),(np.array(midx)[:,None]*58+np.arange(58)).flatten())),shape=(len(mids),len(grid)*58))
        midJ.eliminate_zeros()
        A=sp.vstack([A,midJ@middle])
        slack=sp.vstack([slack,sp.csc_matrix((np.full(len(mids),-1.),(np.arange(len(mids)),grid[midx].astype(int))),shape=(len(mids),200))])
    B=sp.bmat([[M,None],[-M,None],[A,slack],[None,-sp.eye(200)]],format='csc')
    h=np.r_[np.minimum(hi-qs-margin,step_lim).ravel(),np.minimum(qs-lo-margin,step_lim).ravel(),hs,np.zeros(200)]
    H=sp.block_diag((reg+obj.T@obj+(180 if dense==2 else 9)*M,sp.eye(200)*2000),format='csc')
    b=np.r_[reg@r-2.5*initial.ravel()-obj.T@es,np.zeros(200)]
    opt=clarabel.DefaultSolver(sp.triu(H,format='csc'),b,B,h,[clarabel.NonnegativeConeT(len(h))],settings)
    res=opt.solve()
    print(res.status,round(res.solve_time,2),flush=True)
    return np.clip(qs+(.27 if dense==2 else .55 if dense else .82)*np.array(res.x[:r.size]).reshape(qs.shape),lo,hi)
if __name__=='__main__':
    data=dict(np.load(out/'final.npz'))
    qs=data['q']
    init=gaussian_filter1d(qs,2,axis=0)
    for it in range(16):
        qs=improve(qs,init,it)
        report(qs)
        print('accel',np.round(np.percentile(abs(np.diff(qs,n=2,axis=0)).max(axis=1)*625,[90,100]),1),flush=True)
        np.savez(out/'trajectory.npz',**dict(data,q=qs))

