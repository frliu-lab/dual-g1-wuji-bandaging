from shear_contact import *
def press(n=0):
    q0=np.load(work/'route.npz')['q'][-1]
    q=q0.copy()
    prior=q.copy()
    q[29:]=np.load(work/'left.npz')['put'][-1,29:]
    prior[29:]=q[29:]
    seq=[];errors=[];bad=[];lows=[]
    physical(q,home,upZ)
    P=tips()[0,n].copy()
    x0=(P-center)@Fend.T
    m.geom_size[arm,0]=.046
    for k in range(121):
        theta=.336+.055*(smooth5((k-47)/34)-.5)
        y=-.048+.080*smooth5((k-47)/34)
        r=.05585+.032*(1-smooth5((k-35)/12)+smooth5((k-81)/13))
        target=np.array([r*np.cos(theta),y,r*np.sin(theta)])
        u=smooth5(k/35)
        target=(1-u)*x0+u*target
        target+=(np.array([.028,0,.034])*np.sin(u*np.pi))
        if k>94:target+=np.array([.043,-.141,.057])*smooth5((k-94)/26)
        pos=panel(target)
        for _ in range(12):
            physical(q,home,upZ)
            x=tips()[0,n]
            J=pointjac(bodies[0,n],x)
            C,h=avoid(.00017)
            W=np.diag(np.r_[np.ones(7)*.002,np.ones(22)*.004,np.ones(29)*.1])
            JJ=np.vstack([J,W])
            e=np.r_[pos-x,W@(prior-q)]
            try:dq=qp(JJ,e,C,h,q,.06)
            except ValueError:dq=qp(JJ,e,[],[],q,.06)
            q[:29]+=.8*dq[:29]
        seq.append(q.copy())
        errors.append(np.linalg.norm(x-pos)*1000)
        for c in d.contact:
            if c.dist<0 and check(c):bad.append((-c.dist*1000,k,*[label(g) for g in c.geom]))
    m.geom_size[arm,0]=.049
    print('pad',n,'err',max(errors),np.argmax(errors),'bad',max(bad,default=None),'speed',abs(np.diff(seq,axis=0)).max()*25)
    np.savez(work/f'press{n}.npz',q=seq)
if __name__=='__main__':
    for i in range(3):press(i)

