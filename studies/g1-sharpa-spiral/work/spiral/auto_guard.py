"""Action-specific constraints for visible free motion and loaded carry."""
import numpy as np
from scipy.ndimage import minimum_filter1d,gaussian_filter1d,distance_transform_edt
from auto_plan import GRID,TICKS,smooth


def smooth_residual(d,penalty):
    """Fit inside each signed trust region. Penalize spline jerk, including endpoints."""
    from scipy.optimize import minimize
    from scipy.interpolate import CubicSpline
    q=np.arange(-3,203)
    spline=CubicSpline(q,np.pad(np.eye(200),((3,3),(0,0))),bc_type='clamped')
    jerk=spline(q[:-1]+.5,3)
    reg=np.eye(200)+penalty*(jerk.T@jerk)
    def loss(x):
        y=x.reshape(d.shape)
        grad=reg@y-d
        return .5*np.sum(y*(grad-d)),grad.ravel()
    bounds=np.column_stack([np.minimum(d,0).ravel(),np.maximum(d,0).ravel()])
    res=minimize(loss,d.ravel(),jac=True,method='L-BFGS-B',bounds=bounds,
                 options=dict(ftol=1.e-10,gtol=1.e-6,maxiter=1800))
    if not res.success:raise ValueError(res.message)
    return res.x.reshape(d.shape)


def contacted(force):
    f=force.reshape(-1,2,3)
    carrying=(f.min(-1)>.8)&(f.max(-1)[:,::-1]<1.e-6)
    margin=np.stack([distance_transform_edt(v) for v in carrying.T],1)[TICKS]/500.
    return smooth((margin-.14)/.2)*smooth(GRID[:,None]/.34)*smooth((GRID[-1]-GRID[:,None])/.34)


def null_motion(ref,hand,weight):
    """Respect positions of all tripod pads at the 25 Hz knots."""
    import mujoco as mj
    from auto_sharpa import _chain,_linearize
    result=np.zeros_like(ref)
    for h,side in enumerate(('right','left')):
        m,pads,_=_chain(side)
        d=mj.MjData(m)
        trip=[4,8,12]
        base=ref[:,h,7:]
        trial=base.copy()
        trial[:,5:13]+=weight[:,h,None]*hand[:,h,5:13]
        p0=_linearize(m,d,pads,base)[0][:,trip]
        for _ in range(5):
            p,j,_=_linearize(m,d,pads,trial)
            step=(np.linalg.pinv(j[:,trip].reshape(-1,9,22),rcond=1.e-5)@
                  (p0-p[:,trip]).reshape(-1,9,1)).reshape(-1,22)
            trial+=step
        p1=_linearize(m,d,pads,trial)[0][:,trip]
        if abs(p1-p0).max()>1.e-7:
            raise ValueError('failed carry constraint')
        result[:,h,7:]=trial-base
    return result.reshape(len(GRID),58)


def safe_scale(qbody,raw,dx):
    """Backtrack toward a feasible grasp, then take a smooth temporal lower envelope.
    The exact geometry tests on the resulting dynamic logs remain mandatory.
    """
    import mujoco as mj
    from nip_sim import m,d,qidx,physical,check,arm,roll,padids
    import hand_shell
    vertices=hand_shell.parts(m)
    ids=[g for g in range(m.ngeom) if m.geom_group[g]==1 and m.geom_type[g]==mj.mjtGeom.mjGEOM_MESH]
    ids=[g for g in ids if '_' in m.body(m.geom_bodyid[g]).name and m.body(m.geom_bodyid[g]).name.split('_')[1] in
         ('hand','pinky','thumb','middle','index','ring') and
         m.body(m.geom_bodyid[g]).name.split('_')[0] in ('left','right')]
    assert len(ids)==len(vertices)==56
    tags={g:m.body(m.geom_bodyid[g]).name.split('_')[:2] for g in ids}
    a,b=np.array([(g,r) for g in ids for r in ids if r<g and tags[g]!=tags[r] and
                 (tags[g][0]!=tags[r][0] or 'hand' not in (tags[g][1],tags[r][1]))]).T
    rr=m.geom_rbound[a]+m.geom_rbound[b]+.0017
    x,axis=(raw[k][TICKS] for k in ('x','axis'))
    m.geom_size[arm,0]=.049
    def evaluate(t,factor):
        p=qbody[t].copy()
        p[qidx]+=factor*dx[t]
        d.qpos[:]=p
        physical(p[qidx],x[t],axis[t])
        bad=any(c.dist<0 and check(c) for c in d.contact)
        if bad and factor>0:return None
        margin=np.full(len(a),.0016)
        close=np.linalg.norm(d.geom_xpos[a]-d.geom_xpos[b],axis=1)<rr
        for i in np.flatnonzero(close):
            margin[i]=mj.mj_geomDistance(m,d,a[i],b[i],.0016,None)
        free=np.linalg.norm(dx[t].reshape(2,29),axis=1)>1.e-7
        g=.003
        for link,body,target,pt,n,gap in hand_shell.closest(m,d,x[t],axis[t],margin=g):
            if free[int(link.startswith('left'))]:g=min(g,gap)
        for j in np.flatnonzero(free):
            for tip in padids[j]:
                g=min(g,mj.mj_geomDistance(m,d,tip,roll,.003,None))
        return margin,g
    scales=np.zeros(len(dx))
    for t in range(len(dx)):
        if abs(dx[t]).max()<1.e-8:
            scales[t]=1
            continue
        base,clear=evaluate(t,0.)
        for scale in [1.,.82,.65,.49,.36,.26,.17,.09,.04]:
            got=evaluate(t,scale)
            if got is not None and got[1]>=min(.002,.8*clear) and np.all(
                    got[0]>=np.minimum(.00125,base-.00002)):
                scales[t]=scale
                break
    factor=gaussian_filter1d(minimum_filter1d(scales,7),2.)
    return np.minimum(factor,scales)
