from dynamic_path import *
def fit(name='arc',tilt=.81):
    m.geom_size[arm,0]=.046
    m.geom_margin[:]=.002
    seed=np.load(old/'smooth.npz')['q']
    last=np.load(old/'left.npz')['put'][-1,29:]
    seed[:,29:]=last
    seq=seed.copy()
    gg=np.repeat([g for g in range(m.ngeom) if m.geom_contype[g] and label(g).startswith('right_') and 'thumb' not in label(g) and m.geom_type[g]==7],3)
    k0=np.tile([-.56,0.,.56],len(gg)//3)
    rad=m.geom_size[gg,:2].mean(1)
    goals=[]
    for k,q in enumerate(seed):
        physical(q,home,upZ)
        goal=tips()[0,0].copy()
        theta=.485+(tilt-.485)*smooth5((k-39)/21)+.044*smooth5((k-60)/21)
        y=-.048+.08*smooth5((k-52)/30)
        r=.05630+.034*(1.-smooth5((k-35)/14)+smooth5((k-82)/13))
        w=smooth5((k-12)/22)*smooth5((116-k)/21)
        goals.append((1-w)*goal+w*panel([r*np.cos(theta),y,r*np.sin(theta)]))
    for it in range(9):
        prev=seq.copy()
        errors=[];bumps=[]
        for k in range(9,118):
            q=seq[k].copy()
            pref=.09*seed[k]+.455*(prev[k-1]+prev[k+1])
            if not it:
                q[:29]=seq[k-1,:29]
            for _ in range(8 if not it else 3):
                physical(q,home,upZ)
                C=[];f=[];pairs=set()
                for c in sorted(d.contact,key=lambda c:c.dist):
                    if not check(c) or tuple(c.geom) in pairs:continue
                    pairs.add(tuple(c.geom))
                    a,b=m.geom_bodyid[c.geom]
                    A=c.frame[:3]@(pointjac(b,c.pos)-pointjac(a,c.pos))
                    A[29:]=0.
                    if np.linalg.norm(A)<1e-8:continue
                    gap=.0006 if arm not in c.geom else (.00021 if label(c.geom1)=='right_thumb_DP' or label(c.geom2)=='right_thumb_DP' or caps[0][0] in c.geom or padids[0,0] in c.geom else .002)
                    C.append(-A);f.append(c.dist-gap)
                J=pointjac(bodies[0,0],tips()[0,0])
                W=np.eye(58)*(.004 if it==0 else .008)
                mats=[J,W];rhs=[goals[k]-tips()[0,0],W@(pref-q)]
                pts=d.geom_xpos[gg]+d.geom_xmat[gg].reshape(-1,3,3)[:,:,2]*(m.geom_size[gg,2]*k0)[:,None]
                frame=(pts-center)@Fend.T
                theta=np.clip(np.arctan2(frame[:,2],frame[:,0]),.19,.82)
                h=frame[:,0]*np.cos(theta)+frame[:,2]*np.sin(theta)
                gap=h-rad-.076
                for idx in np.flatnonzero((gap<0)&(frame[:,1]>-.092)&(frame[:,1]<.065)&(h>.015)&(abs(frame[:,2])<.11)):
                    A=(Fend[0]*np.cos(theta[idx])+Fend[2]*np.sin(theta[idx]))@pointjac(m.geom_bodyid[gg[idx]],pts[idx])
                    mats.append(.25*A);rhs.append([-.25*gap[idx]])
                try:dq=qp(np.vstack(mats),np.concatenate(rhs),C,f,q,.095)
                except ValueError:dq=qp(np.vstack(mats),np.concatenate(rhs),C,[x+.00042 for x in f],q,.18)
                q+=.9*dq
            seq[k,:29]=q[:29]
            errors.append(np.linalg.norm(goals[k]-tips()[0,0]))
        print(it,max(errors)*1e3,np.argmax(errors)+9,'speed',abs(np.diff(seq,axis=0)).max()*25)
    np.savez(work/(name+'.npz'),q=seq)
if __name__=='__main__':fit()

