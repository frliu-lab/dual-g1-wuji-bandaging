from press_key import *
from full_fabric import basis
work=out/'manual'
work.mkdir(exist_ok=True)
table=.730
upZ=np.array([0.,0.,1.])
initial=np.load(dest/'intro.npz')['q'][0]
final=ref[-1]
home=np.array([.32,.177,table+.059])
def smooth5(x):
    x=np.clip(x,0,1)
    return x**3*(10-15*x+6*x*x)
def linepath(t,times,points):
    return CubicSpline(times,points,bc_type='clamped')(np.clip(t,times[0],times[-1]))
def stepik(q,goal,left,prior,rollx,rdir,its=6,reg=.001):
    sel=slice(29,58) if left else slice(0,29)
    f=int(left)
    p0=q.copy()
    for _ in range(its):
        physical(q,rollx,rdir)
        x=tips()[f]
        J=np.vstack([pointjac(b,p) for b,p in zip(bodies[f],x)])
        C,h=avoid(.0018 if left and rdir[2]>.98 else .00042)
        active=[i for i,c in enumerate(C) if np.linalg.norm(c[sel])>1.e-6]
        C=[C[i] for i in active];h=[h[i] for i in active]
        e=(goal-x).ravel()
        mat=np.diag(np.r_[np.ones(7),np.ones(22)*1.1]*reg)
        W=np.diag(np.r_[np.ones(7),np.ones(22)]*.001)
        blk=np.zeros((58,58));blk[:29,sel]=mat;blk[29:,sel]=W
        try:
            dq=qp(np.vstack([J,blk]),np.r_[e,mat@(prior-q)[sel],W@(p0-q)[sel]],C,h,q,.12)
        except ValueError:
            dq=qp(np.vstack([J,blk]),np.r_[e,mat@(prior-q)[sel],W@(p0-q)[sel]],[],[],q,.07)
        q[sel]+=.90*dq[sel]
    physical(q,rollx,rdir)
    return np.linalg.norm(tips()[f]-goal,axis=1).max()*1000
shift=.049*Fend[2]+.003*Fend[0]
def rollpath(last=False,spin=0.,loc=home,seed=None):
    q=(final if last else initial).copy()
    start=reels[-1] if last else lead(-pre)
    physical(q,start,axis)
    offsets=tips()[1].copy()-start
    if seed is not None:q=seed.copy()
    off=(offsets@axis)[:,None]*axis
    norms=unit(offsets-off)
    qs=[];err=[];bad=[];gaps=[];poses=[]
    for i in range(86):
        u=smooth5(i/52)
        X=(1-u)*start+u*loc+upZ*.030*np.sin(u*np.pi)
        if last:X+=shift*(1-u)**2
        R=Rotation.from_rotvec([np.arccos(axis[2])*u,0.,0.]).as_matrix()@Rotation.from_rotvec(axis*spin*u).as_matrix()
        A=R@axis
        pad=(offsets+.016*norms*smooth5((i-54)/12))@R.T+X
        pad+=np.array([0.,0.,.112])*smooth5((i-66)/19)
        prior=(final if last else initial).copy()
        prior[33]+=u*1.32
        e=stepik(q,pad,True,prior,X,A)
        err.append(e)
        for c in d.contact:
            if check(c) and c.dist<0:bad.append((round(-1000*c.dist,2),i,*[label(g) for g in c.geom]))
        qs.append(q.copy())
        poses.append(np.r_[X,A])
        gaps.extend((d.geom_xpos[g,2]-m.geom_rbound[g]-table,i,label(g)) for g in range(m.ngeom) if m.geom_contype[g] and label(g).startswith('left_') and d.geom_xpos[g,0]>.18)
    print(last,spin,loc,'fit',np.round([max(err[:53]),max(err),np.argmax(err)],3),'bad',len(bad),max(bad,default=0),'gap',min(gaps,default=0),'speed',round(abs(np.diff(qs,axis=0)).max()*25,3),flush=True)
    return np.array(qs),np.array(poses)
def prepare():
    q=initial.copy()
    changed=[]
    for j,base in enumerate(np.load(dest/'intro.npz')['q']):
        t=j*.04-2
        q=base.copy()
        X=lead(t)
        physical(q,X,axis)
        dx=.00115*upZ*smooth5((t+1.92)/.64)*(1-smooth5((t+1.08)/.48))
        stepik(q,tips()[1].copy()+dx,True,base,X+dx,axis)
        changed.append(q)
    first,c0=rollpath()

    q=final.copy()
    physical(q,reels[-1],axis)
    p=tips()[1].copy()
    bridge=[]
    for i in range(26):
        dx=shift*smooth5(i/25)
        stepik(q,p+dx,True,final,reels[-1]+dx,axis,10)
        bridge.append(q.copy())
    last,c1=rollpath(True,.6,seed=q)
    print('join',abs(bridge[-1]-last[0]).max())
    # Keep the same nominal gripper pose when starting the return.
    np.savez(work/'left.npz',changed=changed,pickup=first[::-1],put=last,bridge=bridge,x0=c0[::-1],x1=c1)
if __name__=='__main__':prepare()

