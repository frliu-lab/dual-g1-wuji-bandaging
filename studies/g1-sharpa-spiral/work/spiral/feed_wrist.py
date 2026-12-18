"""Static wrist clearance fit for feed/touch1 with loaded tripod constraints.

The output is an additive reference. Bodies other than the right arm and
fingers remain fixed to the logged motion. No simulated state is overwritten.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy import sparse as sp
from scipy.interpolate import CubicSpline
import clarabel

import bare

folder=bare.out/'feed'
m,d=bare.m,bare.d
# Preserve CMC abduction as fitted and the two ulnar finger references.
cols=np.r_[0:8,9:20]
dofs=bare.v[cols]
buf=np.empty((3,m.nv))
pads=bare.padids[0]
links=bare.bodies[0]
wrists={m.geom('right_wrist_pitch_link').id,m.geom('right_wrist_yaw_link').id}


def fk(z,i,delta=None):
    d.qpos[:]=z['body_q'][i]
    q=z['q'][i].copy()
    if delta is not None:
        q[cols]+=delta
    bare.physical(q,z['x'][i],z['axis'][i])


def jac(b,p):
    mj.mj_jac(m,d,buf,None,p,b)
    return buf[:,dofs]*1.e3


def contacts():
    seen=set()
    for c in sorted(d.contact,key=lambda x:x.dist):
        if not bare.check(c) or c.dist>.0035:continue
        x,y=c.geom
        if (x,y) in seen:continue
        a,b=m.geom_bodyid[[x,y]]
        if not (61<=a<=90 or 61<=b<=90):continue
        seen.add((x,y))
        isw=bare.arm in (x,y) and bool(wrists.intersection((x,y)))
        yield x,y,a,b,c,isw


def fit(z,k0,k1):
    steps=np.arange(k0,k1+1)*20
    n=len(steps)
    nc=len(cols)
    N=n*nc
    original=z['q'][steps][:,cols]
    current=np.zeros_like(original)
    low=np.maximum(bare.lo[cols]+.004-original,-.12)
    high=np.minimum(bare.hi[cols]-.004-original,.12)
    high[:,7]=np.minimum(high[:,7],1.66-original[:,7])
    low[:3]=low[-3:]=high[:3]=high[-3:]=0.
    targets=np.empty((n,3,3))
    for k,i in enumerate(steps):
        fk(z,i)
        targets[k]=d.geom_xpos[pads]
    D1=sp.diags([-1.,1.],[0,1],shape=(n-1,n))
    D2=sp.diags([1.,-2.,1.],[0,1,2],shape=(n-2,n))
    H=sp.kron(sp.eye(n)+30*(D1.T@D1)+4500*(D2.T@D2),sp.diags(np.r_[np.ones(7),np.full(12,2.)]),format='csc')
    def matrix(J,ks):
        return sp.csr_matrix((np.ravel(J),np.ravel(np.array(ks)[:,None]*nc+np.arange(nc)),np.arange(len(ks)+1)*nc),shape=(len(ks),N)).tocsc()
    opts=clarabel.DefaultSettings()
    opts.max_threads=1
    opts.verbose=False
    opts.max_iter=80
    opts.tol_gap_rel=1.e-7
    opts.tol_feas=1.e-8
    for it in range(11):
        C=[];K=[];h=[];E=[];ek=[];err=[]
        w=[];other=[]
        for k,i in enumerate(steps):
            fk(z,i,current[k])
            for a,p,g in zip(links,d.geom_xpos[pads],targets[k]):
                E.extend(jac(a,p));ek.extend([k]*3);err.extend((g-p)*1000)
            for x,y,a,b,c,isw in contacts():
                J=c.frame[:3]@(jac(b,c.pos)-jac(a,c.pos))
                gap=c.dist*1000
                if abs(J).max()<1.e-7:continue
                (w if isw else other).append((round(gap,4),i*.002,bare.label(x),bare.label(y)))
                margin=1.80 if isw else .50
                C.append(-J);K.append(k);h.append(gap-margin)
        print(k0,it,'gap',min(w),min(other),'center error',round(float(np.max(abs(np.array(err)))),6),flush=True)
        if it==10:break
        A=matrix(C,K)
        B=matrix(E,ek)
        I=sp.eye(N);S=sp.eye(len(h))
        # Enforce the tripod differential exactly. Resolve second-order
        # residuals in the next iteration. Only collision gaps have slack.
        G=sp.bmat([[B,None],[I,None],[-I,None],[A,-S]],format='csc')
        P=sp.block_diag([H,2000*S],format='csc')
        rhs=np.r_[err,(high-current).ravel(),(current-low).ravel(),h]
        obj=np.r_[H@current.ravel(),np.zeros(len(h))]
        cones=[clarabel.ZeroConeT(len(err)),clarabel.NonnegativeConeT(len(rhs)-len(err))]
        sol=clarabel.DefaultSolver(sp.triu(P,format='csc'),obj,G,rhs,cones,opts).solve()
        if str(sol.status) not in ('Solved','AlmostSolved'):raise RuntimeError(str(sol.status))
        current+=(1. if it==0 else .53)*np.array(sol.x[:N]).reshape(n,nc)
    return current


def validate(z,delta):
    spline=CubicSpline(np.arange(801)*.04,delta,bc_type='clamped')
    t=np.arange(len(z['q']))*.002
    du=spline(t)
    q=z['q']+du
    print('max dq velocity acceleration',abs(du).max(),abs(spline(t,1)).max(),abs(spline(t,2)).max())
    margin=min((q-bare.lo).min(),(bare.hi-q).min())
    errors=[];w=[];other=[]
    for i in np.r_[3400:4400,5480:6500]:
        fk(z,i)
        target=d.geom_xpos[pads].copy()
        fk(z,i,du[i,cols])
        errors.append((np.linalg.norm(target-d.geom_xpos[pads],axis=1).max()*1000,i*.002))
        for x,y,a,b,c,isw in contacts():
            (w if isw else other).append((c.dist*1000,i*.002,bare.label(x),bare.label(y)))
    print('at 500 Hz wrist',min(w),'other',min(other),'pad',max(errors),'joint margin',margin)
    for name in ('right_wrist_pitch_link','right_wrist_yaw_link'):
        print(name,[min([r for r in w if name in r and lo<=r[1]<hi],default=None) for lo,hi in [(6.,9.),(10.,13.)]])
    return min(w)[0]>1.25 and min(other)[0]>=0 and max(errors)[0]<.04 and margin>0


def run():
    m.geom_size[bare.arm,0]=.049
    m.geom_margin[:]=.0025
    with np.load(folder/'touch1.npz') as f:
        z={k:f[k] for k in ('q','body_q','x','axis','fn')}
    assert np.array_equal(z['q'],z['body_q'][:,bare.qidx])
    delta=np.zeros((801,58))
    for lo,hi in ((173,216),(278,321)):
        delta[np.ix_(np.arange(lo,hi+1),cols)]=fit(z,lo,hi)
    if not validate(z,delta):
        raise RuntimeError('Static check failed')
    path=folder/'wrist.npz'
    with path.open('xb') as f:
        np.savez_compressed(f,t=np.arange(801)*.04,dq=delta)


if __name__=='__main__':
    run()
