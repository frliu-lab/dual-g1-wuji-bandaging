"""Offline bounded wrist/finger smoothing. The input rollout is read-only.
An additive clamped spline is fit to the measured joint acceleration and
velocity. During grasp the three distal pad centers are soft equality targets.
A new rollout must independently test forces, shear, and material contact.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from scipy import sparse as sp
from scipy.interpolate import CubicSpline
from nip_right import prepare, root, load, fk, T, bare, m, d, sample, clarabel

def refit(z,left,start,end,release=None,engage=None,strength=1.,steps=5,freeze=False,index=False):
    # Limiting the support also keeps adjacent sections of the rollout intact.
    ids=np.arange(29)+(29 if left else 0)
    if index:ids=ids[12:16]
    prefix='left_' if left else 'right_'
    gs=bare.padids[int(left)]
    n0=int(round(start*25));n1=int(round(end*25))
    K=np.arange(n0,n1+1)
    B=sample(np.eye(len(T))[:,K])
    s=CubicSpline(T,B,bc_type='clamped')
    j=np.arange((n0-2)*20,(n1+2)*20+1,5)
    L=len(j);N=len(K)*len(ids)
    q=z['q'][j][:,ids]
    Hz=100.
    W=s(j/500);W[abs(W)<1e-10]=0
    I=sp.eye(len(ids),format='csr')
    def op(A):return sp.kron(A,I,format='csr')
    X=op(W)
    H=op(np.diff(W,axis=0)*Hz)
    D=op(np.diff(W,n=2,axis=0)*Hz**2)
    vel=np.diff(q,axis=0)*Hz
    acc=np.diff(vel,axis=0)*Hz
    limits=np.r_[np.full(4,.013),np.full(3,.048),np.full(22,.060)]*strength
    if index:limits=limits[12:16]
    V=np.sqrt(1.+3.*(np.abs(vel)/3.0)**4)/2.6
    A=np.sqrt(1.+(np.abs(acc)/34.)**2)/21.
    goals=H.multiply(V.ravel()[:,None]).tocsr()
    accel=D.multiply(A.ravel()[:,None]).tocsr()
    def quadr(a):return a.T@a
    twoder=s(j/500,2)
    twoder[abs(twoder)<1.e-8]=0.
    M2=op(twoder)
    jerk=op(np.diff(W,n=3,axis=0)*Hz**3/900.)
    P=quadr(jerk)+.22*quadr(M2/25.)+quadr(X@sp.diags(np.tile(1./limits,len(K))))+quadr(goals)+quadr(accel)
    f=goals.T@(vel*V).ravel()+accel.T@(acc*A).ravel()
    # Clamped knots also respect stops between control instants.
    low=np.minimum(0.,bare.lo[ids]+.001-q)
    high=np.maximum(0.,bare.hi[ids]-.001-q)
    J=sp.eye(N)
    bound=np.tile(2.6*limits,len(K))
    if freeze and not index:
        bound.reshape(len(K),len(ids))[:,7:9]=1e-10
    E=sp.vstack((X,-X,J,-J),format='csc')
    e=np.r_[high.ravel(),-low.ravel(),bound,bound]
    opts=clarabel.DefaultSettings()
    opts.verbose=False;opts.max_threads=1;opts.tol_gap_rel=1.e-6
    v=np.zeros((len(K),len(ids)))
    def mat(rows,k):
        if not len(rows):return sp.csr_matrix((0,N))
        ii=np.arange(len(ids))[None,:]+np.asarray(k)[:,None]*len(ids)
        return sp.csr_matrix((np.ravel(rows),ii.ravel(),np.arange(len(rows)+1)*len(ids)),shape=(len(rows),L*len(ids)))@X
    def jac(b,p):return bare.pointjac(b,p)[:,ids]*1000.
    targets=[]
    for t in j:
        fk(z,t,0.)
        targets.append(d.geom_xpos[gs].copy())
    for it in range(steps):
        xs=[];dr=[];ii=[];obs=[];b=[];jj=[]
        for r,(t,u) in enumerate(zip(j,W@v)):
            fk(z,t,0.)
            d.qpos[bare.qidx[ids]]+=u
            bare.mj.mj_fwdPosition(m,d)
            sec=t/500.
            weight=.18
            if release is not None:
                weight=max(weight,95.*np.clip((release+.05-sec)/.05,0.,1.)**2)
            if index:weight=max(1.,160.*np.clip((release+.065-sec)/.05,0.,1.)**2)
            if engage is not None:
                weight=max(weight,60.*np.clip((sec-engage+.05)/.05,0.,1.)**2)
            for g,x in zip(gs,targets[r]):
                p=d.geom_xpos[g]
                G=jac(m.geom_bodyid[g],p)
                xs.extend(weight*G);ii.extend([r]*3)
                dr.extend(weight*((x-p)*1e3+G@u))
            for c in d.contact:
                g,h=c.geom
                if any(bare.label(a).endswith('_cap') for a in (g,h)) and any(bare.label(a).startswith('grip') for a in (g,h)):continue
                if not bare.check(c) or not (bare.label(g).startswith(prefix) or bare.label(h).startswith(prefix)):continue
                G=c.frame[:3]@(jac(m.geom_bodyid[h],c.pos)-jac(m.geom_bodyid[g],c.pos))
                if np.max(abs(G))<1.e-6:continue
                gap=c.dist*1.e3
                base=gap-G@u
                clear=min(.50,max(.24,.9*base))
                obs.append(-G);jj.append(r);b.append(base-clear)
        M=mat(xs,ii);C=mat(obs,jj)
        R=sp.eye(len(b))
        S=sp.block_diag((P+quadr(M),6000.*R),format='csc')
        G=sp.bmat([[E,None],[C,-R]],format='csc')
        h=np.r_[e,b]
        o=clarabel.DefaultSolver(sp.triu(S,format='csc'),np.r_[f-M.T@dr,np.zeros(len(b))],G,h,[clarabel.NonnegativeConeT(len(h))],opts).solve()
        if str(o.status) not in ('Solved','AlmostSolved'):raise RuntimeError(o.status)
        proposed=np.asarray(o.x[:N]).reshape(v.shape)
        v+=(proposed-v)*(1. if it==0 else .86)
    corr=np.zeros((len(T),58));corr[:,ids]=B@v
    x=q+W@v
    print(start,'dq',round(abs(corr).max(),4),'speed',round(abs(vel).max(),2),round(abs(np.diff(x,axis=0)*Hz).max(),2),'accel',round(abs(acc).max(),2),round(abs(np.diff(x,n=2,axis=0)*Hz**2).max(),2),flush=True)
    return corr

def main(freeze=False):
    prepare()
    z=load('mesh4v1')
    corr=np.zeros((801,58))
    for args in [(1,6.12,7.12,6.52),(1,10.12,11.12,10.52),
                 (0,14.32,15.60),(0,16.76,17.48,None,17.04),
                 (0,24.20,24.84),(0,26.04,26.60)]:
        corr+=refit(z,*args,freeze=freeze)
    np.savez_compressed(root/('silk_peak_safe.npz' if freeze else 'silk_peak.npz'),t=T,dq=corr)

if __name__=='__main__':
    import sys
    main('--freeze' in sys.argv)

def index_only(dest='silk_index',late=0.):
    prepare()
    z=load('mesh4v1')
    corr=np.load(root/'silk_peak_safe.npz')['dq'].copy()
    corr[:300,:]=0.
    for start in (6.,10.):
        corr+=refit(z,True,start+.24+late,start+.88,start+.53,strength=1.2,index=True,steps=7)
    np.savez_compressed(root/(dest+'.npz'),t=T,dq=corr)

