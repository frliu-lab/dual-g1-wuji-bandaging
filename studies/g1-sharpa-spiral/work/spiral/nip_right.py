"""Offline anchored tripod corrections at the right thumb base.

No simulation states are modified. Run without flags on land2 to generate
nip_right. Then run --arc on arc2 to generate nip_right2, which includes
the first correction. Use --refined arc2 arc3 to independently check the
two edited intervals against saved, frozen refined meshes.
"""
import os,sys,json
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from scipy.interpolate import CubicSpline
from scipy import sparse as sp
import clarabel, bare
from hand_tool import closest
from feed_pose import sample,window
from wbc_collision import model as m,buf as d,settools
from pathlib import Path
root=Path(__file__).resolve().parents[2]/"outputs/video_retarget/feed"
T=np.arange(801)/25
idx=np.r_[0:7,9:20]
N=len(idx)
pads=bare.padids[0]
mc=m.geom('right_thumb_MC').id
def load(key):
    with np.load(root/(key+'.npz')) as f:
        return {k:f[k] for k in ('q','body_q','tool','x','axis','fn','web','rows','logkey')}
def fk(z,j,u):
    d.qpos[:]=z['body_q'][j]
    settools(m,d,z['tool'][j])
    q=z['q'][j].copy()
    q[idx]+=u
    bare.physical(q,z['x'][j],z['axis'][j])
def jac(b,p):return bare.pointjac(b,p)[:,idx]*1000.
def gaps():
    for c in d.contact:
        if not bare.check(c):continue
        g,h=c.geom
        if not any(bare.label(a).startswith('right_') for a in [g,h]):continue
        G=c.frame[:3]@(jac(m.geom_bodyid[h],c.pos)-jac(m.geom_bodyid[g],c.pos))
        if np.max(abs(G))>1.e-7:
            yield (bare.label(g),bare.label(h)),c.dist*1.e3,G
def cloth(z,j,grid):
    return closest(m,d,z['web'][j//5],z['rows'][j//5],int(z['logkey'][j,2]),'right',grid)
def fit(z,height=4.,direction=(.74,-.61,.46),steps=8,extra=0.,offset=0,quick=False):
    K=np.arange(186,206)+offset
    n=len(K)
    basis=sample(np.eye(801)[:,K])
    js=np.arange((K[0]-2)*20,(K[-1]+2)*20+1,5)
    w=CubicSpline(T,basis,bc_type='clamped')(js/500)
    w[np.abs(w)<1e-10]=0
    X=sp.kron(w,sp.eye(N),format='csr')
    delta=np.diff(np.pad(np.eye(n),((2,2),(0,0))),axis=0)
    dd=np.diff(delta,axis=0)
    H=sp.kron(np.eye(n)+6*delta.T@delta+105*dd.T@dd,np.diag(np.r_[np.ones(4)*30,np.ones(3)*6,np.ones(N-7)]),format='csc')
    v=np.zeros((n,N))
    limits=np.r_[np.full(4,.05),np.full(3,.12),np.full(N-7,.18)]
    q=z['q'][js][:,idx]
    low=np.minimum(0.,bare.lo[idx]+.001-q)
    high=np.maximum(0.,bare.hi[idx]-.001-q)
    I=sp.eye(n*N)
    E=sp.vstack([I,-I,X,-X],format='csr')
    e=np.r_[np.tile(limits,n*2),high.ravel(),-low.ravel()]
    opts=clarabel.DefaultSettings()
    opts.verbose=False;opts.max_threads=1
    opts.tol_gap_rel=1.e-6
    opts.tol_feas=1.e-8
    def mat(rows,k):
        ii=np.arange(N)[None,:]+np.asarray(k)[:,None]*N
        return sp.csr_matrix((np.ravel(rows),ii.ravel(),np.arange(len(rows)+1)*N),shape=(len(rows),len(js)*N))@X
    targets=[]
    h=window(js*.002-offset*.04,7.48,7.74,7.89,8.13)
    direction=np.array(direction)/np.linalg.norm(direction)
    for i,j in enumerate(js):
        fk(z,j,0.)
        targets.append((d.geom_xpos[pads].copy(),d.geom_xpos[mc].copy()+h[i]*height*.001*direction))
    for it in range(steps):
        rows=[];r=[];rhs=[];G=[];k=[];b=[];errors=[];cg={}
        for i,(j,u) in enumerate(zip(js,w@v)):
            fk(z,j,u)
            orig,aim=targets[i]
            for g,x in zip(pads,orig):
                p=d.geom_xpos[g];J=jac(m.geom_bodyid[g],p)
                dx=(x-p)*1000.
                errors.append(np.linalg.norm(dx))
                rows.extend(22.*J);r.extend([i]*3);rhs.extend(22.*(dx+J@u))
            p=d.geom_xpos[mc];J=jac(m.geom_bodyid[mc],p)
            wt=.20 if quick else .125
            rows.extend(wt*J);r.extend([i]*3);rhs.extend(wt*((aim-p)*1.e3+J@u))
            for pair,gap,grad in gaps():
                clear=min(.38,max(.07,.84*(gap-grad@u)))
                G.append(-grad);k.append(i);b.append(gap-grad@u-clear)
            if it and not quick and 763<=j//5-offset*4<=800:
                for tag,body,_,p,norm,gap in cloth(z,j,7):
                    gap*=1000
                    cg[tag]=min(cg.get(tag,100.),gap)
                    if gap>.7:continue
                    if gap<-.3 and 'thumb_MC' in tag and norm@direction<.35:norm=direction
                    grad=norm@jac(body,p)
                    margin=.45+extra if tag.startswith('right_thumb') else .10
                    G.append(-grad);k.append(i);b.append(gap-grad@u-margin)
        A=mat(rows,r);B=mat(G,k)
        R=sp.eye(len(k))
        P=sp.block_diag([H+A.T@A,4000.*R],format='csc')
        C=sp.bmat([[E,None],[B,-R]],format='csc')
        cc=np.r_[e,b]
        sol=clarabel.DefaultSolver(sp.triu(P,format='csc'),np.r_[-A.T@rhs,np.zeros(len(k))],C,cc,[clarabel.NonnegativeConeT(len(cc))],opts).solve()
        print(it,sol.status,'pads',round(max(errors),5),{a:round(val,3) for a,val in cg.items()},flush=True)
        if str(sol.status) not in ("Solved","AlmostSolved"):raise RuntimeError(sol.status)
        new=np.asarray(sol.x[:n*N]).reshape(n,N)
        alpha=1. if it==0 else .78
        v+=(new-v)*alpha
    result=np.zeros((801,58));result[:,idx]=basis@v
    return result
def check(z,q):
    spl=CubicSpline(T,q[:,idx],bc_type='clamped')
    t=np.arange(len(z["q"]))/500
    corr=spl(t)
    worst={};pads_mm=[];grid={}
    for j in np.flatnonzero(np.max(abs(corr),axis=1)>1.e-9):
        fk(z,j,0.)
        base=d.geom_xpos[pads].copy()
        fk(z,j,corr[j])
        pads_mm.append((float(np.linalg.norm(d.geom_xpos[pads]-base,axis=1).max()*1e3),j*.002))
        for pair,dist,_ in gaps():
            worst[pair]=min((dist,j*.002),worst.get(pair,(5.,0.)))
        if j%5==0:
            for tag,_,_,_,_,gap in cloth(z,j,16):
                grid[tag]=min((gap*1000,j*.002),grid.get(tag,(2.,0.)))
    joints=z['q'][:,idx]+corr
    return dict(joint_min_rad=min((joints-bare.lo[idx]).min(),(bare.hi[idx]-joints).min()),pad_mm=max(pads_mm),rigid_mm=sorted((gap,parts) for parts,gap in worst.items())[:6],cloth_mm=grid,
                peak_rad=abs(corr).max(),peak_speed=abs(spl(t,1)).max(),peak_acceleration=abs(spl(t,2)).max())
def prepare():
    bare.m,bare.d=m,d
    m.geom_margin[:]=.0018
    m.geom_size[bare.arm,0]=.049
def mesh_check(z,q):
    """Frozen replay only. Check all logged triangles in the affected interval."""
    import hand_self
    from igl.copyleft import cgal
    from hand_tool import parts,cells
    _,cache=parts(m,'right')
    start,stop=3640,4200
    corr=CubicSpline(T,q[:,idx],bc_type='clamped')(np.arange(len(z['q']))/500)
    assert np.max(np.abs(np.r_[corr[:start],corr[stop:]]))<1e-8
    states=z['body_q'][start:stop+1].copy()
    states[:,bare.qidx[idx]]+=corr[start:stop+1]
    cross=[]
    count=0
    for j in range(start,stop,5):
        fk(z,j,corr[j])
        if not np.allclose(d.qpos,states[j-start],rtol=0.,atol=1e-7):
            raise RuntimeError('Hand states inconsistent with body_q')
        V=z['web'][j//5,:int(z['rows'][j//5])+1].reshape(-1,3).astype(float)
        F,_=cells(int(z['rows'][j//5]),int(z['logkey'][j,2]))
        for g,(v,f,_,lo,hi) in cache.items():
            X=(V-d.geom_xpos[g])@d.geom_xmat[g].reshape(3,3)
            if np.any((X.max(0)<lo)|(X.min(0)>hi)):continue
            outside=np.hstack((X<lo,X>hi))
            ff=F[~np.all(outside[F],axis=1).any(1)].astype(np.int64)
            if len(ff):
                count+=1
                if len(cgal.intersect_other(v,f,X,ff,True,True)[0]):
                    cross.append((j*.002,m.geom(g).name))
    hand=hand_self.audit({'body_q':states},stride=1,m=m)
    return dict(start=start*.002,stop_exclusive=stop*.002,
                right_cloth_hits_100hz=cross,narrow_phase_calls=count,
                hand_500hz_frames_relative_to_start=hand)

def assess(tag):
    q=np.load(root/(tag+'.npz'))['dq']
    results={}
    for name in ['land2','land2Half']:
        z=load(name)
        info=mesh_check(z,q)
        results[name]=dict(frozen=True,metrics=check(z,q),**info)
        print(name,info,flush=True)
    (root/(tag+'_check.json')).write_text(json.dumps(results,indent=2))
def arcfit(tag='nip_right2',a=5.8,b=4.9,key='arc2',prior='nip_right'):
    z=load(key)
    old=np.load(root/(prior+'.npz'))['dq']
    first=fit(z,height=a,direction=(.78,-.65,.42),steps=4,quick=True)
    second=fit(z,height=b,direction=(.78,-.65,.34),steps=4,offset=104,quick=True)
    new=first+second
    np.savez_compressed(root/(tag+'.npz'),t=T,dq=old+new)
    print('saved',tag,flush=True)
    metrics=check(z,new)
    metrics['coarse_cloth_mm']=metrics.pop('cloth_mm')
    data=dict(source=key,prior=prior,offline=True,dh_mm=[a,b],metrics=metrics)
    (root/(tag+'.json')).write_text(json.dumps(data,indent=2))
    print(data,flush=True)

def refined_check(key,tag='nip_right2',prior='nip_right'):
    """Rebuild refined triangles and test all affected 100 Hz hand poses."""
    import nip_exact, nip_surface
    delta=np.load(root/(tag+'.npz'))['dq']-np.load(root/(prior+'.npz'))['dq']
    with np.load(root/(key+'.npz')) as src:
        z={k:src[k] for k in ('web','rows','body_q','x','axis','refine','logkey','fit')}
    if prior not in str(z['fit']).split('+'):
        raise ValueError('Rollout did not include the expected prior correction')
    corr=CubicSpline(T,delta,bc_type='clamped')(np.arange(len(z['web']))/100)
    frames=np.flatnonzero(np.max(abs(corr),axis=1)>1e-10)
    links=nip_exact.Links('right')
    for k in frames:
        V,F=nip_surface.surface(z,k)
        nip_exact.d.qpos[:]=z['body_q'][5*k]
        nip_exact.d.qpos[bare.qidx]+=corr[k]
        nip_exact.mj.mj_fwdPosition(nip_exact.m,nip_exact.d)
        links.check(int(k),V,np.asarray(F,np.int64),V.min(0),V.max(0))
    if not len(frames) or not links.narrow:
        raise ValueError('No refined contact candidates visited')
    return dict(source=key,prior=prior,substitute=tag,offline=True,samples=int(len(frames)),
        hz=100,narrow_calls=links.narrow,refine=int(z['refine']),
        crossings={k:h for k,h in links.events.items() if h})

def main():
    prepare()
    if sys.argv[1:2]==['--refined']:
        for name in sys.argv[2:]:
            print(json.dumps(refined_check(name)),flush=True)
        return
    if sys.argv[1:2]==['--arc']:
        return arcfit()
    if sys.argv[1:2]==['--check']:
        return assess('nip_right'+(sys.argv[2] if len(sys.argv)>2 else ''))
    tag='nip_right'+(sys.argv[1] if len(sys.argv)>1 else '')
    if not tag.replace('_','').isalnum():raise ValueError(tag)
    z=load('land2')
    args=json.loads(sys.argv[2]) if len(sys.argv)>2 else {}
    delta=fit(z,**args)
    np.savez_compressed(root/(tag+'.npz'),t=T,dq=delta)
    with np.load(root/'sweep2_ref.npz') as ref:
        assert np.allclose(T,ref['t'])
        np.savez_compressed(root/(tag+'_g.npz'),t=T,dq=delta+ref['dq'])
    report=check(z,delta)
    print(report,flush=True)
    (root/(tag+'.json')).write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()

