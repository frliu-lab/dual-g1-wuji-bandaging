"""Shape the right-hand approach and withdrawal with an anchored contact interval."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
from nip_right import T,root,load,prepare,m,d,bare,settools,sp,clarabel,np,CubicSpline
from feed_pose import window
import sys

ids=np.array([7,9,11,20,21,22,23,25,26,27,28])
D=len(ids)
def fk(z,j,q):
    d.qpos[:]=z['body_q'][j]
    settools(m,d,z['tool'][j])
    bare.physical(q,z['x'][j],z['axis'][j])

def problems():
    for c in d.contact:
        if not bare.check(c):continue
        a,b=c.geom
        names=tuple(bare.label(h) for h in (a,b))
        if not any(x.startswith(('right_pinky','right_ring','right_thumb')) for x in names):continue
        J=bare.pointjac(m.geom_bodyid[b],c.pos)-bare.pointjac(m.geom_bodyid[a],c.pos)
        grad=c.frame[:3]@J[:,ids]*1e3
        if np.linalg.norm(grad)>1.e-6:
            yield names,c.dist*1e3,grad

def fit(z,pink=51,thumb=34,clearance=3.8,smooth=1.,spread=0.,gain=1.):
    K=np.arange(607,768)
    n=len(K)
    t=T[K]
    base=z['q'][20*K][:,ids]
    approach=window(t,24.55,25.38,26.32,26.62)
    release=window(t,28.32,28.82,29.68,30.30)
    move=window(t,25.,25.9,26.48,26.87)
    out=base.copy()
    out[:,0]-=np.deg2rad(7*approach+11*release)
    out[:,1]+=np.minimum(0,np.deg2rad(thumb)-base[:,1])*approach+np.minimum(0,np.deg2rad(27.)-base[:,1])*release
    out[:,2]+=np.minimum(0,np.deg2rad(16)-base[:,2])*(release+.5*approach)
    out[:,3]+=move*np.minimum(0,np.deg2rad(pink-15.)-base[:,3])
    out[:,7]+=move*np.minimum(0,np.deg2rad(pink)-base[:,7])
    out[:,8]+=np.deg2rad(spread)*move
    out[:,9]+=move*np.deg2rad(4)
    out[:,10]+=move*np.deg2rad(3)
    out=base+gain*(out-base)
    # Penalize acceleration and changes of acceleration in the actual motion.
    diff=lambda n0:sp.kron(np.diff(np.eye(n),n0,axis=0),sp.eye(D),format='csc')
    v,a,jk=[diff(k) for k in (1,2,3)]
    R=(v.T@v*2.2+a.T@a*92+jk.T@jk*148)*smooth
    W=sp.diags(np.tile([1.,1.,1.,1.,3.,4.,3.,1.,3.,2.,2.],n))
    H=sp.csc_matrix(R+W)
    f=R@base.ravel()-W@(out-base).ravel()
    lower=np.minimum(0,bare.lo[ids]+.004-base)
    upper=np.maximum(0,bare.hi[ids]-.004-base)
    lower[:,:3]=np.maximum(lower[:,:3],-.7)
    upper[:,:3]=np.minimum(upper[:,:3],.05)
    # No new command at the load-bearing endpoint.
    lock=(t>=26.56)&(t<=28.36)
    lower[lock,:3]=upper[lock,:3]=0.
    for sl in [slice(0,6),slice(-8,None)]:lower[sl]=upper[sl]=0.
    e=np.r_[upper.ravel(),-lower.ravel()]
    I=sp.eye(n*D)
    E=sp.vstack((I,-I))
    js=np.arange(K[0]*20,K[-1]*20+1,5)
    basis=CubicSpline(T,np.eye(801)[:,K],bc_type='clamped')(js*.002)
    basis[abs(basis)<1e-9]=0
    X=sp.kron(basis,sp.eye(D),format='csr')
    opts=clarabel.DefaultSettings()
    opts.verbose=False;opts.max_threads=1;opts.tol_feas=1e-8
    u=np.zeros_like(base)
    for iteration in range(8):
        G=[];r=[];b=[];worst=(10.,0,'')
        for i,(j,x) in enumerate(zip(js,basis@u)):
            q=z['q'][j].copy();q[ids]+=x
            fk(z,j,q)
            for pair,dist,grad in problems():
                worst=min(worst,(dist,j/500,pair))
                if 'forearm' in pair:
                    margin=clearance if 25.1<j/500<26.58 and any('pinky' in name for name in pair) else min(2.,max(.3,.92*(dist-grad@x)))
                else:margin=min(1.5,max(.50,.87*(dist-grad@x)))
                if dist-grad@x < margin and dist>0:margin=min(margin, dist- grad@x if iteration==0 else max(.30,margin))
                G.append(-grad);r.append(i);b.append(dist-grad@x-margin)
        ii=np.array(r)[:,None]*D+np.arange(D)
        B=sp.csr_matrix((np.ravel(G),ii.ravel(),np.arange(len(G)+1)*D),shape=(len(G),len(js)*D))@X
        J=sp.eye(len(r))
        A=sp.bmat([[E,None],[B,-J]],format='csc')
        sol=clarabel.DefaultSolver(sp.triu(sp.block_diag([H,J*100],format='csc'),format='csc'),np.r_[f,np.zeros(len(r))],A,np.r_[e,b],[clarabel.NonnegativeConeT(len(e)+len(r))],opts).solve()
        if str(sol.status) not in ('Solved','AlmostSolved'):raise RuntimeError(sol.status)
        candidate=np.array(sol.x[:n*D]).reshape(n,D)
        print(iteration,round(worst[0],3),worst[1:],round(np.max(abs(candidate-u)),4),flush=True)
        u+=(1. if iteration==0 else .74)*(candidate-u)
        u[lower==upper]=0.
    dq=np.zeros((801,58))
    dq[K[:,None],ids]=u
    return dq

def screen(z,dq):
    delta=CubicSpline(T,dq,bc_type='clamped')(np.arange(len(z['q']))*.002)
    q=z['q']+delta
    worst={}
    for i in np.flatnonzero(np.max(abs(delta),axis=1)>1.e-7):
        fk(z,i,q[i])
        for p,g,_ in problems():
            worst[p]=min(worst.get(p,(10.,0)),(float(g),int(i)))
    print(sorted((round(g,3),i/500,p) for p,(g,i) in worst.items())[:6])
    for label,x in [('old',z['q']),('new',q)]:
        x=x[12200:15501:20]
        print(label,'angle',np.round(np.rad2deg(x[:,[9,25]].max(0)),1),
             'peak',np.round(abs(np.diff(x[:,ids],axis=0)).max(0)*25,2),'acc',round(np.abs(np.diff(x[:,ids],n=2,axis=0)).max()*625,2))
if __name__=='__main__':
    import json
    prepare()
    m.geom_size[bare.arm,0]=.046
    m.geom_margin[:]=.0025
    z=load('mesh4v1')
    dq=fit(z,**(json.loads(sys.argv[2]) if len(sys.argv)>2 else {}))
    np.savez_compressed(root/(sys.argv[1]+'.npz'),t=T,dq=dq)
    screen(z,dq)
