"""Offline additive collision avoidance for the left-hand release phases."""
import bare
from contextlib import contextmanager
import numpy as np
import clarabel
from scipy import sparse
from pathlib import Path
from feed_pose import sample, window
from scipy.interpolate import CubicSpline
from wbc_collision import model as m,buf as d,settools
root=Path(__file__).resolve().parents[2]/'outputs/video_retarget/feed'
T=np.arange(801)/25
sl=slice(29,53)
width=24


def state(z,j,v):
    d.qpos[:]=z['body_q'][j]
    settools(m,d,z['tool'][j])
    cmd=z['q'][j].copy()
    cmd[sl]+=v
    bare.physical(cmd,z['x'][j],z['axis'][j])


def contacts():
    for c in d.contact:
        g,h=c.geom
        pair=tuple(sorted(bare.label(x) for x in c.geom))
        if not any(a.startswith('left_') for a in pair) or not bare.check(c):
            continue
        gradient=c.frame[:3]@(bare.pointjac(m.geom_bodyid[h],c.pos)-bare.pointjac(m.geom_bodyid[g],c.pos))
        yield pair,c.dist*1000,gradient[sl]*1000


def linear(z,j,v):
    state(z,j,np.zeros(width))
    tip=d.geom_xpos[bare.padids[1]].copy()
    rel=tip-z['x'][j]
    axis=z['axis'][j]
    axial=rel@axis
    radial=np.linalg.norm(rel-axial[:,None]*axis,axis=1)
    near=(radial<.03653)&(abs(axial)<.060)
    state(z,j,v)
    delta=(d.geom_xpos[bare.padids[1]]-tip)*1000.
    return near,delta


def optimize(z,at):
    # Local cubic coefficients vanish outside the two handoffs. Minimize
    # joint excursion, velocity, curvature and Cartesian pad displacement
    # while iteratively linearizing gaps against the recorded moving roll.
    knots=np.arange(round(at*25)-7,round(at*25)+13)
    js=np.arange(knots[0]*20-38,knots[-1]*20+39,3)
    n=len(knots)
    basis=sample(np.eye(len(T))[:,knots])
    b=CubicSpline(T,basis,bc_type='clamped')(js/500)
    b[np.abs(b)<1e-10]=0.
    W=sparse.kron(b,sparse.eye(width),format='csr')
    first=np.diff(np.pad(np.eye(n),((2,2),(0,0))),axis=0)
    second=np.diff(first,axis=0)
    F=np.eye(n)+2.*first.T@first+12.*second.T@second
    cost=np.r_[np.full(4,6.),np.full(3,2.),np.ones(17)]
    H=sparse.kron(F,np.diag(cost**2),format='csc')
    limits=np.r_[np.full(4,.022),np.full(3,.055),np.full(17,.115)]
    q=z['q'][js,sl]
    low=np.minimum(0.,bare.lo[sl]+.0005-q)
    high=np.maximum(0.,bare.hi[sl]-.0005-q)
    I=sparse.eye(n*width)
    fixed=sparse.vstack([I,-I,W,-W])
    rhs=np.r_[np.tile(limits,n*2),high.ravel(),-low.ravel()]
    opt=clarabel.DefaultSettings()
    opt.verbose=False
    opt.tol_gap_abs=opt.tol_gap_rel=1.e-8
    y=np.zeros((n,width))
    for it in range(5):
        offsets=b@y
        grad=[];r=[];target=[]
        pad=[];pos=[];pt=[]
        for i,j in enumerate(js):
            v=offsets[i]
            near,delta=linear(z,j,v)
            for k,g in enumerate(bare.padids[1]):
                J=1000*bare.pointjac(m.geom_bodyid[g],d.geom_xpos[g])[:,sl]
                w=12. if near[k] else .004
                pad.extend(J*w)
                pos.extend([i]*3)
                pt.extend((J@v-delta[k])*w)
            for pair,gap,G in contacts():
                if gap > 1.8 or np.linalg.norm(G)<1.e-8:continue
                if ('forearm' in pair and any(x.startswith(('left_index','left_middle')) for x in pair)) or ('roll' in pair and 'left_ring_MP' in pair):
                    margin=.27 if 'left_index_MP' in pair else .53
                else:
                    margin=min(.48,.92*max(.01,gap-G@v))
                grad.append(-G);r.append(i);target.append(gap-G@v-margin)
        def mat(rows,ix):
            ii=np.arange(width)[None,:]+np.array(ix)[:,None]*width
            M=sparse.csr_matrix((np.ravel(rows),ii.ravel(),np.arange(len(rows)+1)*width),shape=(len(rows),len(js)*width))
            return M@W
        A=mat(pad,pos)
        G=mat(grad,r)
        P=sparse.triu(H+A.T@A,format='csc')
        C=sparse.vstack([fixed,G],format='csc')
        p=np.r_[rhs,target]
        answer=clarabel.DefaultSolver(P,-A.T@np.array(pt),C,p,[clarabel.NonnegativeConeT(len(p))],opt).solve()
        if str(answer.status) not in ('Solved','AlmostSolved'):
            raise ValueError(answer.status)
        new=np.array(answer.x).reshape(n,width)
        if abs(new-y).max()<.00004:
            y=new
            break
        y=new
    return basis@y


@contextmanager
def geometry():
    old=bare.m,bare.d
    margin=m.geom_margin.copy()
    size=m.geom_size.copy()
    bare.m,bare.d=m,d
    m.geom_margin[:]=.0015
    try:
        yield
    finally:
        bare.m,bare.d=old
        m.geom_margin[:]=margin
        m.geom_size[:]=size


@geometry()
def run(z):
    result=np.zeros((len(T),58))
    result[:,sl]=optimize(z,6.48)+optimize(z,10.48)
    return result


def cloth_tuck():
    """Optional, additive sideways sweep in the first unloaded transition.

    This correction addresses the frozen cloth in touch1. The default
    away.npz deliberately contains only the arm and reel clearance fit.
    """
    delta=np.zeros((len(T),58))
    ease=window(T,6.54,6.60,6.66,6.88)
    delta[:,[41,42,45,46]]=sample(ease[:,None]*np.array([-.01,-.145,-.016,-.145]))
    return delta


@geometry()
def check(z,dq):
    out=CubicSpline(T,dq[:,sl],bc_type='clamped')(np.arange(len(z['q']))*.002)
    q=z['q'][:,sl]+out
    print('joint',np.minimum(q-bare.lo[sl],bare.hi[sl]-q).min(), 'peak',np.round(abs(out).max(0),4),flush=True)
    assert np.all(q >= bare.lo[sl]) and np.all(q <= bare.hi[sl])
    for start in (6.,10.):
        tip=[[],[],[]]
        gaps={}
        for j in range(int(start*500),int(start*500)+550):
            near,deltas=linear(z,j,out[j])
            for k in np.flatnonzero(near):
                tip[k].append((np.linalg.norm(deltas[k]).item(),j/500))
            for pair,dist,_ in contacts():
                if dist<gaps.get(pair,(.31,))[0]:gaps[pair]=(round(dist,4),j/500)
        print(start,[max(k,default=None) for k in tip],gaps,flush=True)
        if any(dist<=0. for dist,_ in gaps.values()) or any(max(k)[0]>.04 for k in tip):
            raise ValueError('Near-roll displacement or rigid gap failed')


if __name__=='__main__':
    z=dict(np.load(root/'touch1.npz'))
    dq=run(z)
    check(z,dq)
    np.savez_compressed(root/'away.npz',t=T,dq=dq)

