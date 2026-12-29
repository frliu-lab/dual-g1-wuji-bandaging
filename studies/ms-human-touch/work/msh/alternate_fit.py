"""Find a muscle-feasible static receiving posture at the full payload."""
from lift_plan import CENTER, TRAVEL, GEOMS, RADIUS, arm, palm, stock, np, mj, least_squares, design, BASE
from muscle import smooth
DIR=BASE.parent/'alternate'
DIR.mkdir(parents=True,exist_ok=True)
from scipy.optimize import nnls
from lift_plan import MASS
from grip_pose import axis_dist
def optimize(seed,max_iter=90,fric=.48,verbose=False,scale=1.,reach=-.017):
    m,d=stock()
    mj.mj_resetDataKeyframe(m,d,0)
    d.qpos[42]=2.
    d.qpos[:42]=np.r_[seed['right_path'][-1],seed['receiver'][1]]
    sel=np.r_[10,11,13:37,38:42]
    # omit driven wrist pair
    sel=sel[~np.isin(sel,[18,19])]
    lo,hi=m.jnt_range[sel].T
    u0=d.qpos[sel].copy()
    ids=np.array([m.geom(g).id for g in GEOMS])
    gids=ids[2::3]
    pairs=[(i,j) for k in (3,6,9) for i in ids[k:k+3] for j in ids[k+3:k+6] if i!=ids[k] or j!=ids[k+3]]
    jac=np.zeros((3,m.nv))
    alloc=np.zeros((m.nu,m.nv))
    params=[(m.actuator_lengthrange[i],m.actuator_acc0[i],m.actuator_gainprm[i,:9]) for i in range(43,81)]
    ctr=CENTER+[0.,0.,TRAVEL]
    def setq(u):
        d.qpos[sel]=u
        v=d.qpos[m.eq_obj2id[:14]]
        d.qpos[m.eq_obj1id[:14]]=m.eq_data[:14,1]*v+m.eq_data[:14,2]*v*v
        mj.mj_forward(m,d)
    def residual(x,report=False):
        u=x[:-15]
        forces=x[-15:].reshape(5,3)
        setq(u)
        mid=d.geom_xpos[ids]-ctr
        seg=d.geom_xmat[ids].reshape(-1,3,3)[:,:,2]*m.geom_size[ids,1,None]
        cross=seg*[1,0,1]
        p=mid+seg*np.clip(-np.sum(mid*cross,axis=1)/np.maximum(1.e-12,np.sum(cross**2,axis=1)),-1.,1.)[:,None]
        radial=p*[1,0,1]
        rho=np.linalg.norm(radial,axis=1)
        inward=-radial[2::3]/rho[2::3,None]
        gap=(rho-m.geom_size[ids,0]-RADIUS).reshape(5,3)
        pts=p[2::3]+inward*m.geom_size[gids,0,None]
        normal=np.sum(forces*inward,axis=1)
        tang=np.linalg.norm(forces-normal[:,None]*inward,axis=1)
        balance=forces.sum(axis=0)-[0.,0.,MASS*9.81]
        torque=np.cross(pts,forces).sum(0)
        ds=np.array([mj.mj_geomDistance(m,d,a,b,.005,None) for a,b in pairs])
        mj.mju_sparse2dense(alloc,d.actuator_moment,d.moment_rownnz,d.moment_rowadr,d.moment_colind)
        R=alloc[43:81,20:42].T
        gain=np.array([mj.mju_muscleGain(d.actuator_length[i],0.,*params[i-43]) for i in range(43,81)])
        C=R*gain
        b=d.qfrc_bias[20:42]-R@d.actuator_force[43:81]
        for g,point,force in zip(gids,pts,forces):
            mj.mj_jac(m,d,jac,None,point+ctr,m.geom_bodyid[g])
            b+=force@jac[:,20:42]
        C[12]+=2.72*C[17];b[12]+=2.72*b[17];C[17]=0.;b[17]=0.
        A=np.vstack([C,.0015*np.eye(38)])
        target=np.r_[b,np.zeros(38)]
        fixed=set()
        for k in range(39):
            aa=nnls(A,target)[0]
            if aa.max()<=.75:break
            j=aa.argmax()
            fixed.add(j)
            target-=.75*A[:,j]
            A[:,j]=0.
        aa[list(fixed)]=.75
        err=C@aa-b
        if report:
            if verbose:print('xyz mm',(pts*1000).round(2),'q',u.round(3),'gap',(gap*1000).round(3),'normal',normal.round(2),
                  'tangent',tang.round(2),'f',forces.round(2),'res',round(np.linalg.norm(err)*1000,3),'maxact',aa.max())
            return pts,aa
        return np.r_[gap[:,2]*55000.,np.minimum(gap[:,:2]-.002,0.).ravel()*7000.,
            np.minimum(ds-.0022,0.)*3500., np.maximum((mid[:,1]+abs(seg[:,1]))+.010,0.)*3200.,
            np.maximum(-.092-pts[:,1],0.)*3000.,np.minimum(pts[:,2]+.009,0.)*1800.,
            (pts[:,2]-[-.004,-.004,-.003,.002,.005])*125., (pts[:,1]-[reach,-.013,-.035,-.058,-.082])*np.array([240.,125.,60.,60.,60.]),
            np.maximum(tang-fric*normal,0.)*38.,np.minimum(normal-scale*np.array([2.45,.85,.55,.42,.38]),0.)*28.,
            (normal-scale*np.array([2.9,1.3,.68,.52,.45]))*1.05,forces[:,1]*1.2,
            balance*180.,torque*4500.,err*950.,aa*.29,(u-u0)*np.r_[np.full(7,6.),np.full(21,2.3)]]
    f0=np.array([[2.47,.35,.53],[-1.37,-.31,.39],[-.62,-.06,.15],[-.31,.02,.04],[-.17,0.,-.03]])
    z0=np.r_[u0,f0.ravel()]
    res=least_squares(residual,z0,bounds=(np.r_[lo+.008,[-5.]*15],np.r_[hi-.008,[5.]*15]),
                       ftol=1.e-5,max_nfev=max_iter,x_scale='jac')
    if verbose:print('cost',res.cost,'calls',res.nfev,flush=True)
    pts,aa=residual(res.x,True)
    P,B=palm(d)
    return dict(q=d.qpos[:42].copy(),contacts=pts,act=aa,f=res.x[-15:].reshape(5,3),basis=B,offset=B.T@(ctr-P))


def assemble(seed,x):
    p=seed.copy()
    m,d=stock()
    # Preserve the fit while solving the same palm frame along the vertical path.
    B=x['basis']
    offset=x['offset']
    path=[x['q'][:20]]
    for h in p['levels'][-2::-1]:
        q,e=arm(m,d,CENTER+[0,0,h],B,offset,path[-1])
        if np.linalg.norm(e)>.2:raise ValueError(('path',h,e))
        path.append(q)
    p['right_path']=np.array(path[::-1])
    ref=x['q'][20:].copy()
    d.qpos[:42]=x['q']
    ids=np.array([m.geom(g).id for g in GEOMS])
    var=np.delete(np.arange(20,42),17)
    ctr=CENTER+[0,0,TRAVEL]
    guide=d.qpos[var].copy()
    lo,hi=m.jnt_range[var].T
    def open_cost(u):
        d.qpos[var]=u;d.qpos[37]=2.72*d.qpos[32]
        mj.mj_fwdPosition(m,d)
        gaps=(axis_dist(m,d,ids,ctr,np.array([0.,1.,0.]))-RADIUS).reshape(5,3)*1000.
        return np.r_[3.*(gaps[:,2]-[5.,7.,7.,7.,7.]),np.minimum(gaps[:,:2]-5.,0.).ravel(),
           14.*(u-guide),np.maximum(1000*d.geom_xpos[ids,1]+10.,0.)*.5]
    sol=least_squares(open_cost,np.clip(guide,lo+.005,hi-.005),bounds=(lo+.005,hi-.005),max_nfev=40)
    open_cost(sol.x)
    p['receiver']=np.array([d.qpos[20:42],ref])
    p['full_force']=x['f']
    p['full_act']=x['act']
    return p


def build(angle=(.49,.16,.08),side=.052,offset=(0.,-.091,-.048),**kw):
    seed=design(angle,np.array(offset),side)
    seed.update(receiver=seed['ref'],right_path=seed['arm_q'])
    x=optimize(seed,**kw)
    p=assemble(seed,x)
    m,d=stock()
    path=[p['right_path'][-1]]
    for u in np.linspace(0.,1.,41)[1:]:
        q,e=arm(m,d,CENTER+[0.,-.125*smooth((u-.36)/.64),TRAVEL+.078*smooth(u/.83)],x['basis'],x['offset'],path[-1])
        if np.linalg.norm(e)>.2:raise ValueError(('exit',u,e))
        path.append(q)
    p.update(ref=p['receiver'],arm_q=p['right_path'],withdraw=np.array(path),contacts=x['contacts'])
    return p
