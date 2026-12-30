"""Predictive contact correction for the existing arm torque servos.

Only the two arm/wrist chains are controlled here. Each trial torque is
evaluated on the same constraint system with an identical warm start. No
state step occurs during this search. The ordinary MuJoCo step is authoritative.
"""
import numpy as np
import mujoco as mj
from scipy.optimize import minimize

sel=np.r_[10:12,13:20,52:54,55:62]

def eval_load(m,d,idx,J,H,c):
    mj.mj_fwdAcceleration(m,d)
    mj.mj_fwdConstraint(m,d)
    f=d.efc_force[idx]
    acc=J@d.qacc-d.efc_aref[idx]-J@H.T@f
    return np.r_[f/c,acc*c]

def cones(y,fac):
    v=y[:6]
    tang=np.linalg.norm(v[1:])
    a=y[6:]
    return v[0]*fac-tang, a[0]-np.linalg.norm(a[1:])

def project(obj,m,d,roll,fac,size,nloop,release=False):
    """Maintain a loaded contact or finish separating without reloading it."""
    mj.mj_forward(m,d)
    for i,c in enumerate(d.contact):
        if roll in c.geom and obj.targets[0,4] in c.geom and c.efc_address>=0:break
    else:return
    rows=slice(c.efc_address,c.efc_address+6)
    jac=np.zeros((d.nefc,m.nv))
    mj.mju_sparse2dense(jac,d.efc_J,d.efc_J_rownnz,d.efc_J_rowadr,d.efc_J_colind)
    J=jac[rows]; H=np.zeros_like(J)
    mj.mj_solveM(m,d,H,J)
    B=J@H.T
    scale=np.r_[1.,c.friction]
    f=d.efc_force[rows]
    v=f/scale
    init=np.linalg.norm(v[1:])/max(.0001,v[0])
    if init<fac and not (release and obj.separating):return
    if release and v[0]<1e-9:return
    tau=d.qfrc_applied[sel].copy()
    warm=d.qacc_warmstart.copy()
    D=np.tile([.55,.4,.55,.8,.48,.18,.12,.12,.12],2)*size
    def evaluate(x):
        d.qfrc_applied[sel]=tau+x*D
        d.qacc_warmstart[:]=warm
        return eval_load(m,d,rows,J,H,scale)
    zero=np.zeros(len(sel))
    # Linearize the six-dimensional sticking wrench, or the free
    # contact acceleration when the donor finger needs to separate.
    def stabilize(exit):
        x=zero.copy()
        y=evaluate(x)
        def free(y):
            if exit:return y[6:]
            return np.linalg.solve(B+np.diag(d.efc_R[rows]),-y[6:]/scale)/scale
        def loss(u,fac):return np.linalg.norm(u[1:])-fac*u[0]
        qual=lambda yy: -loss(free(yy),fac)
        for j in range(nloop):
            if (exit and cones(y,1.)[1]>.003) or (not exit and cones(y,.998)[0]>1e-7 and qual(y)>=-1.e-4):break
            sense=free(y)
            eps=3.e-5
            G=np.array([(free(evaluate(x+dx))-sense)/eps for dx in eps*np.eye(len(x))]).T
            A=G[1:]
            u=sense[1:]
            base=sense[0]
            grad=G[0]
            fc=fac*.98 if not exit else .96
            def con(dx):
                r=u+A@dx
                norm=np.linalg.norm(r)+1.e-12
                return fc*(base+grad@dx)-norm-(.05 if exit else 0.),fc*grad-(r@A)/norm
            # Minimum normalized arm torque satisfying the local cone.
            delta=minimize(lambda dx:.5*(dx@dx),zero,method='SLSQP',jac=lambda dx:dx,
                 constraints=dict(type='ineq',fun=lambda dx:con(dx)[0],jac=lambda dx:con(dx)[1]),
                 options=dict(maxiter=24,ftol=1.e-9)).x
            if not np.isfinite(delta).all():break
            if np.max(abs(x+delta))>1.5:
                delta=(x+delta)*1.5/np.max(abs(x+delta))-x
            best=qual(y)
            bestx=x
            for l in [1.,.75,.5,.25,.125]:
                prop=x+l*delta
                yy=evaluate(prop)
                val=qual(yy)
                if val>best:
                    bestx=prop;best=val
                    if best>0:break
            if np.array_equal(bestx,x):break
            x=bestx;y=evaluate(x)
        return x,evaluate(x)
    if not release:
        stabilize(False)
        d.qacc_warmstart[:]=warm
        return
    if obj.separating:
        xx,y=stabilize(True)
        if cones(y,1.)[1]<.001:
            xx,y=stabilize(False)
    else:
        xx,y=stabilize(False)
    if cones(y,.999)[0]<1.e-6 and cones(y,1.)[1]<0.:
        prev=xx,y
        xx,y=stabilize(True)
        if cones(y,1.)[1]<.0001:
            xx,y=prev
            evaluate(xx)
    if y[0]<1.e-9:obj.separating=True
    d.qacc_warmstart[:]=warm
