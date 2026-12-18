from solve import *
import clarabel
import scipy.sparse as sp
settings=clarabel.DefaultSettings()
settings.verbose=False
settings.max_iter=30
settings.tol_gap_rel=1e-5
settings.tol_feas=1e-7
settings.max_threads=1
m.geom_margin[:]=.0022
def step(k,q,prior,scale=1):
    pos,goals=reference(k)
    update(q,pos)
    cons=[]; lim=[]; rows=[]; target=[]
    got=set()
    for c in sorted(d.contact,key=lambda c:c.dist):
        if not collision(c) or c.dist>.0039:continue
        pair=tuple(c.geom)
        if pair in got:continue
        got.add(pair)
        a,b=m.geom_bodyid[c.geom]
        n=c.frame[:3]
        J=n@(jac(b,c.pos)-jac(a,c.pos))
        if np.linalg.norm(J)<1e-6: continue
        cons.append(np.r_[-J*1000,-1])
        lim.append(c.dist*1000-(.09 if roll in pair else .35))
    for i,(goal,w,posture) in enumerate(goals):
        for j,g in enumerate(tip[i]):
            if w<.35: continue
            pts=np.zeros(6)
            dist=mj.mj_geomDistance(m,d,g,roll,.35,pts)
            if not 1e-9<abs(dist)<.35:continue
            direction=(pts[:3]-pts[3:])/dist
            J=direction@jac(m.geom_bodyid[g],pts[:3])
            wt=(1 if j<2 else .16)*w**3
            rows.append(np.r_[J*1000*wt,0])
            target.append((.24+45*(1-w)-dist*1000)*wt)
    weights=np.r_[np.tile([17]*7+[8]*22,2)*scale,50.]
    H=np.diag(weights**2)
    b=H@np.r_[q-prior,0]
    if rows:
        A=np.array(rows)
        H+=A.T@A
        b-=A.T@target
    H+=np.diag([4]*58+[0])
    B=np.vstack([np.eye(59),-np.eye(59),*cons])
    h=np.r_[np.minimum(hi-q,.18),100,np.minimum(q-lo,.18),0,lim]
    opt=clarabel.DefaultSolver(sp.csc_matrix(np.triu(H)),b,sp.csc_matrix(B),h,[clarabel.NonnegativeConeT(len(h))],settings)
    res=opt.solve()
    return np.clip(q+np.array(res.x[:58])*.88,lo,hi)
def report(qs):
    worst=[];gaps=[]
    for k,q in enumerate(qs):
        pos,goals=reference(k)
        update(q,pos)
        worst.append(max(contacts(),key=lambda t:t[2],default=('-','-',0)))
        gaps.append(min(max(mj.mj_geomDistance(m,d,g,roll,.4,None)*1000 for g in tip[i][:2]) for i in range(2) if goals[i][1]>.999))
    print('collision',sum(c[2]>0 for c in worst),np.argmax([c[2] for c in worst]),max(worst,key=lambda c:c[2]),'gaps',np.round(np.percentile(gaps,[50,95,100]),2),np.argmax(gaps),'speed',round(np.abs(np.diff(qs,axis=0)).max()*25,2),flush=True)
def refine():
    data=dict(np.load(out/'solution.npz'))
    qs=data['q']
    data['grip']=np.array([s[0] for s in tracks])
    for i,j in [(62,96),(155,190)]:
        qs[i:j,:29]=PchipInterpolator([i-3,i,j,j+4],qs[[i-3,i,j,j+4],:29],axis=0)(np.arange(i,j))
    init=gaussian_filter1d(qs,3,axis=0)
    qs=gaussian_filter1d(qs,2,axis=0)
    for it in range(20):
        s=3 if it<9 else (2 if it<16 else 1.3)
        guide=gaussian_filter1d(qs,s,axis=0)
        prior=.96*guide+.04*init if it<19 else guide
        qs=np.array([step(k,q,prior[k],.25 if it>17 else 1.) for k,q in enumerate(qs)])
        if it in [0,4,9,15,19]:
            report(qs)
            np.savez(out/'final.npz',**dict(data,q=qs))
if __name__=='__main__':refine()

