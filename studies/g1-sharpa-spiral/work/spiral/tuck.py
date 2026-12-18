from thumb_press import *
def fit():
    m.geom_size[arm,0]=.046
    m.geom_margin[:]=.003
    seed=np.load(work/'press0.npz')['q']
    seq=seed.copy()
    for it in range(4):
        old=seq.copy()
        for k in range(19,112):
            q=seq[k].copy()
            physical(seed[k],home,upZ)
            goal=tips()[0,0].copy()
            q[29:]=np.load(work/'left.npz')['put'][-1,29:]
            for _ in range(4):
                physical(q,home,upZ)
                C=[];f=[];pairs=set()
                for c in sorted(d.contact,key=lambda c:c.dist):
                    if not check(c) or c.dist>.004 or tuple(c.geom) in pairs:continue
                    pairs.add(tuple(c.geom))
                    a,b=m.geom_bodyid[c.geom]
                    A=c.frame[:3]@(pointjac(b,c.pos)-pointjac(a,c.pos))
                    A[29:]=0.
                    if np.linalg.norm(A)<1e-8:continue
                    gap=.0007
                    if arm in c.geom:
                        gap=.00016 if caps[0][0] in c.geom or padids[0,0] in c.geom else .00195
                    C.append(-A);f.append(c.dist-gap)
                J=pointjac(bodies[0,0],tips()[0,0])
                pref=.16*seed[k]+.42*(old[k-1]+old[k+1])
                W=np.eye(58)*.002
                try:dq=qp(np.vstack([J,W]),np.r_[goal-tips()[0,0],W@(pref-q)],C,f,q,.112)
                except ValueError:
                    dq=qp(np.vstack([J,W]),np.r_[goal-tips()[0,0],W@(pref-q)],C,[a+.00028 for a in f],q,.20)
                q+=.9*dq
            seq[k,:29]=q[:29]
    arr=CubicSpline(np.arange(121),seq)(np.arange(0,120,.04))
    m.geom_margin[:]=0.
    bad=[];err=[]
    for k,q in enumerate(arr):
        q[29:]=seq[0,29:]
        physical(q,home,upZ)
        for c in d.contact:
            if check(c) and c.dist<0:bad.append((-c.dist,k,*[label(g) for g in c.geom]))
    print('clear',max(bad,default=0),'speed',abs(np.diff(arr,axis=0)).max()*625)
    np.savez(work/'smooth.npz',q=seq)
if __name__=='__main__':fit()

