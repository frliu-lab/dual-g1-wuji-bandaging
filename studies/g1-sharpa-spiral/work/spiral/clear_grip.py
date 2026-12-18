from manual_audit import *
def improve():
    model.geom_margin[:]=.0017
    bare.m,bare.d=model,buf
    seq=dict(np.load(work/'route.npz'))
    path=seq['q'].copy()
    new=path.copy()
    rec={}
    pick=np.load(work/'left.npz')['bridge'][-1]
    for sweep in range(3):
        for k in range(1,len(path)-1):
            q=new[k].copy()
            x=(k-24)/25
            C,R,a,w,h=route(x)
            target=C+pads(a,w)@R.T+upZ*h
            settools(model,buf,np.r_[C,R.ravel(),a,1])
            pref=.78*path[k]+.11*(new[k-1]+new[k+1])
            for j in range(6):
                physical(q,reels[-1]+shift,axis)
                cons=[];f=[]
                for c in buf.contact:
                    if c.dist>=.002:continue
                    g,h=c.geom
                    if g==roll or h==roll: continue
                    a,b=model.geom_bodyid[c.geom]
                    A=c.frame[:3]@(pointjac(b,c.pos)-pointjac(a,c.pos))
                    A[29:]=0
                    if np.linalg.norm(A)<1e-7:continue
                    n1,n2=sorted([label(g),label(h)])
                    if n1.startswith("grip") and n2.endswith(("cap","elastomer")):continue
                    cons.append(-A)
                    f.append(c.dist-.00035)
                if not f and j==0 and sweep==0:break
                P=tips()[0]
                J=np.vstack([pointjac(b,p) for b,p in zip(bodies[0],P)])
                W=np.eye(58)*(.0006 if sweep==0 else .00015)
                try:
                    dq=qp(np.vstack([J,W]),np.r_[(target-P).ravel(),W@(pref-q)],cons,f,q,.075)
                except ValueError:
                    rec[k]=j;break
                q[:29]+=.91*dq[:29]
                if np.linalg.norm(dq)<1e-5:break
            new[k]=q
        print('failed',len(rec),'step',np.abs(np.diff(new,axis=0)).max()*25,'delta',abs(new-path).max(),flush=True)
    np.savez(work/'safer.npz',q=new,reach=seq['reach'])
if __name__=='__main__':improve()

