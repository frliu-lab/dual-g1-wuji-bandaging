"""Tripod grasp fitting for a bare bandage roll."""
from solve import *
import scipy.sparse as sp
from scipy.interpolate import CubicSpline
import clarabel,sys
folder=out/'cloth'
folder.mkdir(exist_ok=True)
m=build('bare')
d=mj.MjData(m)
m.geom_margin[:]=.0024
roll=m.geom('roll').id
span=m.geom('span').id

arm=m.geom('forearm').id
tip=[[m.geom(s+'_'+f+'_elastomer').id for f in ('thumb','index','middle')] for s in sides]
caps=[[m.geom(s+'_'+f+'_cap').id for f in ('thumb','index','middle')] for s in sides]
padids=np.array(tip)
for i,g in enumerate(padids.flat):
    assert m.geom(g).name.endswith('elastomer')
bodies=m.geom_bodyid[padids]
baseq=np.load(out/'G1_Sharpa.npz')['q']
T=np.arange(200)
coord=.029-.023*(phase-phase[0])/(2*np.pi)
phase=PchipInterpolator([0,15,25,40,51,59,67,74,88,100,115,127,140,152,160,168,178,190,199],
np.deg2rad([-130,-52,-15,34,89,115,129,145,196,237,300,349,395,453,477,491,524,573,615]))(T)
clockwarp=PchipInterpolator([0,39,51,58,66,77,96,140,152,159,167,178,192,199],
                          [0,39,51,55.8,58.8,73,96,140,152,156.8,159.8,174,192,199])(T)
phase=CubicSpline(T,phase)(clockwarp)
coord=.029-.023*(phase-phase[0])/(2*np.pi)
radius_track=.115+.023*np.exp(-((np.cos(phase)+.49)/.52)**2)*np.maximum(np.sin(phase),0)
reels=center+coord[:,None]*axis+radius_track[:,None]*np.stack([radial(a) for a in phase])
windows=[[(12,66),(110,167)],[(0,21),(58,121),(159,199)]]
def ramp(k,i):
    return min(max(a-k,k-b) for a,b in windows[i])
def weight(k,i):
    return np.clip((8-ramp(k,i))/8,0,1)**2
def pose(q,pos):
    d.mocap_quat[0]=m.body_quat[m.geom_bodyid[roll]]
    d.qpos[qidx]=q
    d.mocap_pos[0]=pos
    rel=pos-center
    p=np.arctan2(front@rel,up@rel)-np.arccos(.068/np.linalg.norm(rel-axis*(axis@rel)))
    a=center+axis*(axis@rel)+radial(p)*.047
    b=pos-radial(p)*.021
    m.geom_size[span,1]=np.linalg.norm(b-a)/2
    d.mocap_pos[1]=(a+b)/2
    tangent=(b-a)/np.linalg.norm(b-a)
    d.mocap_quat[1]=np.roll(Rotation.from_matrix(np.column_stack([axis,tangent,np.cross(axis,tangent)])).as_quat(),1)
    mj.mj_fwdPosition(m,d)
def physical(q,pos,A):
    d.qpos[qidx]=q
    d.mocap_pos[0]=pos
    X=unitvec(front-A*(A@front))
    d.mocap_quat[0]=np.roll(Rotation.from_matrix(np.column_stack([X,np.cross(A,X),A])).as_quat(),1)
    rel=pos-center
    p=np.arctan2(front@rel,up@rel)-np.arccos(.068/np.linalg.norm(rel-axis*(axis@rel)))
    a=center+axis*(axis@rel)+radial(p)*.047
    b=pos-unitvec(radial(p)-A*(A@radial(p)))*.021
    tangent=unitvec(b-a)
    u=unitvec((axis+A)/2)
    u=unitvec(u-tangent*(u@tangent))
    m.geom_size[span,1]=np.linalg.norm(b-a)/2
    d.mocap_pos[1]=(a+b)/2
    d.mocap_quat[1]=np.roll(Rotation.from_matrix(np.column_stack([u,tangent,np.cross(u,tangent)])).as_quat(),1)
    mj.mj_fwdPosition(m,d)
def unitvec(x):return x/np.linalg.norm(x)
def pointjac(body,p):
    jp=np.empty((3,m.nv))
    mj.mj_jac(m,d,jp,None,p,body)
    return jp[:,v]
def label(g):
    return m.geom(g).name or m.body(m.geom_bodyid[g]).name
def ispad(g,h):
    for i in range(2):
        if (h==roll and g in caps[i]) or (g==roll and h in caps[i]):return True
    return False
def check(c):
    g,h=c.geom
    return (m.geom_bodyid[g] in active or m.geom_bodyid[h] in active) and not ispad(g,h)
signs=np.array([-1.,1.,1.])
axial=np.array([[-38.,-29.,-47.],[38.,47.,29.]])
# use the actual elastomer centres as spherical soft-finger proxies
def tips():return d.geom_xpos[padids]
fan=np.deg2rad(np.array([[180.,19.,-19.],[180.,-19.,19.]]))
def target(i,k,x):
    u=(x-reels[k])*1000
    w=(u*signs[:,None]).mean(axis=0)
    ang=np.arctan2(up@w,front@w)
    n=front*np.cos(ang)+up*np.sin(ang)
    t=-front*np.sin(ang)+up*np.cos(ang)
    spacing=36.5+min(36.,max(ramp(k,i),0)**1.6*.72)
    normals=np.cos(fan[i,:,None])*n+np.sin(fan[i,:,None])*t
    goal=spacing*normals+axial[i,:,None]*axis
    dt=-np.sin(fan[i,:,None])*n+np.cos(fan[i,:,None])*t
    return (goal-u).ravel(),dt.ravel(),ang
def report(qs):
    gaps=[];bad=[];worst=[];points=[]
    for k,q in enumerate(qs):
        pose(q,reels[k])
        x=tips()
        points.append(x)
        for i in range(2):
            if ramp(k,i)<=0:
                err,_,a=target(i,k,x[i])
                gaps.append((np.linalg.norm(err.reshape(3,3),axis=1).max(),k,i))
        for c in d.contact:
            if c.dist<0 and check(c):
                bad.append((-1000*c.dist,k,*[label(g) for g in c.geom]))
    print('fit',np.round(np.percentile([e[0] for e in gaps],[50,90,99,100]),3),max(gaps)[1:],'bad',len(set(x[1] for x in bad)),max(bad,default='ok'),'vel',round(abs(np.diff(qs,axis=0)).max()*25,2),flush=True)
    return np.array(points)
settings=clarabel.DefaultSettings()
settings.verbose=False;settings.max_iter=25;settings.tol_gap_rel=.0001;settings.max_threads=1
D=sp.diags([-1.,1.],[0,1],shape=(199,200)).tocsr()
DD=D[1:]-D[:-1]
reg=sp.kron(2.*sp.eye(200)+35*D.T@D+1500*DD.T@DD,sp.eye(58),format='csc')
def improve(qs,it,stage=0,history=None):
    As=[];hs=[];Js=[];es=[]
    for k,q in enumerate(qs):
        pose(q,reels[k])
        x=tips().copy()
        lin=[np.vstack([pointjac(b,pad) for b,pad in zip(bodies[i],x[i])])*1000 for i in range(2)]
        if history is not None:
            physical(q+history[0][k],history[1][k],history[2][k])
        cons=[];lim=[];rows=[];errors=[];got=set()
        for c in sorted(d.contact,key=lambda c:c.dist):
            if c.dist>.004 or not check(c):continue
            pair=tuple(c.geom)
            if pair in got:continue
            got.add(pair)
            a,b=m.geom_bodyid[c.geom]
            J=c.frame[:3]@(pointjac(b,c.pos)-pointjac(a,c.pos))
            if np.linalg.norm(J)<1e-7:continue
            cons.append(-J*1000)
            clearance=1.1 if set(pair).intersection([roll,span]) else .5
            if history is not None:
                clearance=1.5 if set(pair).intersection([roll,span]) else .85
                if roll in pair and (24<=k<=35 or 124<=k<=135) and any('left_' in label(g) for g in pair):clearance=3.8
                if arm in pair:clearance=2.1
                if span in pair and any(g in pair for g in (caps[0]+caps[1])):clearance=.78
            lim.append(c.dist*1000-clearance)
        for i in range(2):
            if history is not None and i==1:
                for start in (21,121):
                    l=k-start
                    if 2<=l<=15:
                        # leave laterally before passing behind the ribbon
                        amount=min(1.,(l-1)/5,(16-l)/5)
                        for digit in [1,2]:
                            jdir=axis@lin[i][3*digit:3*digit+3]
                            cons.append(-jdir)
                            lim.append((x[i,digit]-reels[k])@axis*1000-axial[i,digit]-amount*34+max(0,l-13)*12)
            for b,pad in zip(bodies[i],x[i]):
                rel=pad-reels[k]
                h=axis@rel
                line=rel-axis*h
                unit=line/np.linalg.norm(line)
                side=unit*(np.linalg.norm(line)-.027)
                dz=h
                if abs(dz)>.059:
                    side=unit*max(0,np.linalg.norm(line)-.027)+axis*(dz-np.clip(dz,-.059,.059))
                    dist=np.linalg.norm(side)
                    unit=side/max(1e-8,dist)
                else:dist=np.linalg.norm(line)-.027
                if dist<.018 and ramp(k,i)>0:
                    cons.append(-unit@pointjac(b,pad)*1000)
                    lim.append(dist*1000-9.5-min(2.,ramp(k,i)*.5))
            wt=weight(k,i)
            if wt==0:continue
            e,t,ang=target(i,k,x[i])
            J=np.vstack([pointjac(g,p) for g,p in zip(bodies[i],x[i])])*1000
            a=wt*(1. if stage==0 else 7. if ramp(k,i)<=0 else 1.)
            if history is not None and i==1 and (22<=k<39 or 122<=k<139):a*=.08
            proj=np.eye(9)-np.outer(t,t)/3
            rows.extend(proj@J*a);errors.extend(proj@e*a)
        As.append(sp.csc_matrix(np.array(cons).reshape(-1,58)))
        hs.extend(lim)
        Js.append(sp.csc_matrix(rows))
        es.extend(errors)
    A=sp.block_diag(As,format='csc')
    obj=sp.block_diag(Js,format='csc')
    r=qs.ravel()
    step_lim=.16 if it<6 else .075 if it<15 else .032
    M=sp.eye(r.size)
    slack=sp.csc_matrix((np.full(A.shape[0],-1.),(np.arange(A.shape[0]),np.repeat(np.arange(200),[a.shape[0] for a in As]))),shape=(A.shape[0],200))
    B=sp.bmat([[M,None],[-M,None],[A,slack],[None,-sp.eye(200)]],format='csc')
    h=np.r_[np.minimum(hi-qs-.006,step_lim).ravel(),np.minimum(qs-lo-.006,step_lim).ravel(),hs,np.zeros(200)]
    penalty=1 if it<5 else 10 if it<10 else 100 if it<15 else 1000
    H=sp.block_diag((reg+obj.T@obj+25*M,sp.eye(200)*penalty),format='csc')
    b=np.r_[reg@r-2.*baseq.ravel()-obj.T@es,np.zeros(200)]
    opt=clarabel.DefaultSolver(sp.triu(H,format='csc'),b,B,h,[clarabel.NonnegativeConeT(len(h))],settings)
    res=opt.solve()
    if res.status not in (clarabel.SolverStatus.Solved,clarabel.SolverStatus.AlmostSolved):print(res.status)
    return np.clip(qs+(.74 if it<18 else .5)*np.array(res.x[:r.size]).reshape(qs.shape),lo,hi)
if __name__=='__main__':
    qs=np.load(out/'tactile'/'precise.npz')['q']
    for it in range(22):
        qs=improve(qs,it+3,int(it>=7))
        if it%3==0:
            print(it,end=' ')
            points=report(qs)
            np.savez(folder/'hold.npz',q=qs,points=points)

