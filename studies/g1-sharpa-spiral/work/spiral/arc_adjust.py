from dynamic_path import *
def adjust():
    m.geom_size[arm,0]=.046
    m.geom_margin[:]=.002
    ref=np.load(work/'arc.npz')['q']
    seq=ref.copy()
    for sweep in range(6):
        last=seq.copy()
        errors=[]
        for i in range(31,99):
            w=smooth5((i-32)/14)*smooth5((96-i)/12)
            physical(ref[i],home,upZ)
            x=tips()[0,0].copy()
            off=x-center;off-=axis*(axis@off)
            aim=x-w*.00077*unit(off)
            q=last[i].copy()
            for j in range(4):
                physical(q,home,upZ)
                C=[];f=[];seen=set()
                for c in sorted(d.contact,key=lambda c:c.dist):
                    if not check(c) or tuple(c.geom) in seen:continue
                    seen.add(tuple(c.geom))
                    a,b=m.geom_bodyid[c.geom]
                    J=c.frame[:3]@(pointjac(b,c.pos)-pointjac(a,c.pos))
                    J[29:]=0.
                    if np.linalg.norm(J)<1e-8:continue
                    C.append(-J)
                    gap=.00055 if arm not in c.geom else (.00020 if 'thumb' in label(c.geom1)+label(c.geom2) else .002)
                    f.append(c.dist-gap)
                J=pointjac(bodies[0,0],tips()[0,0])
                pref=.08*ref[i]+.46*(last[i-1]+last[i+1])
                W=np.eye(58)*(.001 if sweep<3 else .004)
                dq=qp(np.vstack([J,W]),np.r_[aim-tips()[0,0],W@(pref-q)],C,f,q,.065)
                q[:29]+=.93*dq[:29]
            seq[i]=q
            errors.append(np.linalg.norm(aim-tips()[0,0])*1000)
        print(sweep,max(errors),np.argmax(errors)+31,abs(np.diff(seq[30:99],axis=0)).max()*25)
    np.savez(work/'press.npz',q=seq)
if __name__=='__main__':adjust()

