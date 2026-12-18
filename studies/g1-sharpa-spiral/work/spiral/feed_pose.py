"""Offline finger timing refinement for pick7. This script never runs dynamics.

The saved dq is an additive correction to pick7_ref.dq and has the same
clamped-spline knot times. The validation reuses the actual recorded floating
base and nominal contact trajectories. A fresh rollout remains necessary.
"""
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2] / 'outputs/video_retarget'
DEX = ROOT / 'dex'
DEST = ROOT / 'feed'
RIGHT = slice(7,29)
LEFT = slice(36,58)


def ramp(t):
    u = np.clip(t,0,1)
    return u**3*(10 - 15*u + 6*u*u)


def window(t,a,b,c,d):
    return ramp((t-a)/(b-a))*ramp((d-t)/(d-c))


def motion(z):
    from dex_audit import motion
    return motion(z)


def goal(t, left):
    # The four fingers release in a staggered sequence. The longer waits
    # include a small preparatory curl before the other hand acts.
    dt = np.array([0.,.035,.05,.09,.12,
                   .0,.0,.045,.083, .03,.03,.075,.115,
                   .06,.06,.105,.145, .09,.09,.09,.135,.175])
    u = t[:, None] - dt
    pattern = np.deg2rad([3.,.3,2.3,.0,.8,
                          2.6,0.,4.2,2.2, 3.,0.,5.0,2.8,
                          3.4,0.,5.7,3.1, .15,3.8,0.,6.1,3.2])
    if not left:
        ease = (.87*window(u,.00,.88,1.02,2.25)
                -.52*window(u,2.83,3.95,4.02,4.87)
                +.66*window(u,29.38,30.79,30.84,31.91))
        y = pattern*ease
        # Clear the patient-facing edge of the resting ulnar fingers.
        y[:,:] *= np.where(t[:,None] < 6.,
                           np.r_[np.ones(13),np.full(4,.6),np.zeros(5)][None,:], 1.)
    else:
        y = pattern*(1.*window(u,25.73,27.54,27.55,30.2)
                     -.57*window(u,28.15,30.42,30.44,32.))
        # Ease the non-grasping fingers away while the opposite hand picks
        # up the scissors. Return progressively as cutting begins.
        effort = (window(u,15.16,16.76,16.78,18.50) + .72*window(u,18.36,19.78,19.82,21.12))
        y[:,13:] -= (pattern*effort)[:,13:]*.72
    return y


def objective(t, q, left):
    sl = LEFT if left else RIGHT
    # B-spline coefficient masks include two extra knots of support, so
    # even the cubic derivatives vanish inside protected contact windows.
    intervals = ([(.0,1.00),(6.75,7.6),(10.73,11.60),(24.28,32.)] if left else
                 [(.0,5.76),(8.42,9.72),(12.48,16.95),(24.09,25.91),(28.48,32.)])
    extra = ([(1.86,2.88),(14.84,21.20)] if left else [])
    mask = np.zeros((len(t),22),bool)
    for a,b in intervals:
        mask[(t>a+.06)&(t<b-.06),:] = True
    for a,b in extra:
        mask[(t>a+.06)&(t<b-.06),13:] = True
    if not left:
        mask[t>28.48,:2] = False
    # Cubic B-spline samples at the original 25 Hz knots. Neighboring control
    # points contribute 1/6 of their value and the central point contributes 2/3.
    n = len(t)
    B = sparse.diags([1.,4.,1.],[-1,0,1],shape=(n,n),format='csc')/6.
    D1 = sparse.diags([-1.,1.],[0,1],shape=(n-1,n))
    D2 = sparse.diags([1.,-2.,1.],[0,1,2],shape=(n-2,n))
    D3 = sparse.diags([-1.,3.,-3.,1.],[0,1,2,3],shape=(n-3,n))
    R = .16*(D1.T@D1) + 3.2*(D2.T@D2) + 7.*(D3.T@D3)
    Q = q[:,sl]
    A = B.T @ (sparse.eye(n)+R) @ B
    rhs = B.T @ (goal(t,left)-R@Q)
    return B,A,rhs,mask


def build(z,t):
    coeff = np.zeros_like(z['q'][::20])
    for left,sl in [(False,RIGHT),(True,LEFT)]:
        coeff[:,sl] = fit(z,t,left)
    return coeff


def sample(c):
    return (4*c + np.roll(c,-1,axis=0) + np.roll(c,1,axis=0))/6


def predicted(z,t,dq):
    from bare import qidx
    corrected = dict(z)
    interp = CubicSpline(t,dq,bc_type='clamped')
    tmp = interp(np.arange(16001)*.002)
    corrected['body_q'] = z['body_q'].copy()
    corrected['body_q'][:,qidx] += tmp
    corrected['q'] = z['q'] + tmp
    return corrected


def check_rigid(z,stride=20):
    import bare
    from wbc_collision import model as m,buf as d,settools
    old = bare.m,bare.d
    bare.m,bare.d = m,d
    saved=m.geom_margin.copy()
    radius=m.geom_size[bare.arm,0]
    m.geom_margin[:] = .0006
    issues = {}
    try:
        for j in range(0,len(z['q']),stride):
            d.qpos[:] = z['body_q'][j]
            m.geom_size[bare.arm,0] = .046 if j/500>24.8 else .049
            settools(m,d,z['tool'][j])
            bare.physical(z['q'][j],z['x'][j],z['axis'][j])
            for c in d.contact:
                if c.dist >= .0003 or not bare.check(c):
                    continue
                a,b = sorted(bare.label(g) for g in c.geom)
                if a.startswith('grip') and b.endswith(('_cap','_elastomer')):
                    continue
                desc = (a,b)
                if desc not in issues or c.dist*1000<issues[desc][0]:
                    issues[desc] = (float(c.dist*1000),j/500)
    finally:
        bare.m,bare.d = old
        m.geom_margin[:]=saved
        m.geom_size[bare.arm,0]=radius
    return issues

def fit(z,t,left):
    import bare, clarabel
    from wbc_collision import model as m,buf as d,settools
    from scipy.ndimage import minimum_filter1d, maximum_filter1d
    sl = LEFT if left else RIGHT
    q=z['q'][::20]
    B,A,rhs,mask = objective(t,q,left)
    # Joint margin constraints on B-spline control points. For every point
    # in the support, a convex combination of legal offsets remains legal.
    pad=.0008
    LO=np.maximum(-.145,np.minimum(0.,bare.lo[sl]+pad-minimum_filter1d(z['q'][:,sl],81,axis=0)[::20]))
    HI=np.minimum(.145,np.maximum(0.,bare.hi[sl]-pad-maximum_filter1d(z['q'][:,sl],81,axis=0)[::20]))
    mask &= (HI-LO)>.00002
    active=np.flatnonzero(mask.ravel())
    H=sparse.kron(A,sparse.eye(22),format='csc')[active][:,active]
    # Resolve threading between 25 Hz knots in previously close approaches.
    spans=[(.25,.67),(1.84,2.92),(10.68,11.68)] if left else [(5.40,5.80),(8.30,9.8),(26.15,26.82),(28.10,28.7)]
    js=np.unique(np.r_[np.arange(0,len(z['q']),20),
                   np.concatenate([np.arange(round(a*500),round(b*500),3) for a,b in spans])])
    u=js/20
    ii=np.floor(u).astype(int)
    f=u-ii
    base=np.stack([(1-f)**3, 4-6*f*f+3*f**3, 1+3*f+3*f*f-3*f**3,f**3],axis=1)/6.
    C=sparse.csr_matrix((base.ravel(), np.clip(ii[:,None]+np.arange(-1,3),0,len(t)-1).ravel(),np.arange(len(js)+1)*4),shape=(len(js),len(t)))
    J=sparse.kron(C,sparse.eye(22),format='csr')[:,active]
    N=len(active)
    I=sparse.eye(N,format='csc')
    fixed=sparse.vstack([I,-I],format='csc')
    bounds=np.r_[HI[mask],-LO[mask]]
    P=sparse.triu(H,format='csc')
    options=clarabel.DefaultSettings()
    options.verbose=False
    options.tol_gap_abs=options.tol_gap_rel=1.e-7
    options.tol_feas=1.e-8
    active_knots=np.flatnonzero((C@mask.astype(float)).any(1))
    old=bare.m,bare.d
    bare.m,bare.d=m,d
    saved=m.geom_margin.copy()
    radius=m.geom_size[bare.arm,0]
    m.geom_margin[:]=.002
    coeff=np.zeros_like(mask,dtype=float)
    side='left_' if left else 'right_'
    try:
        for iteration in range(4):
            dq=C@coeff
            rows=[];nums=[];mm=[]
            for i in active_knots:
                j=js[i]
                d.qpos[:]=z['body_q'][j]
                m.geom_size[bare.arm,0]=.046 if j/500>24.8 else .049
                settools(m,d,z['tool'][j])
                command=z['q'][j].copy();command[sl]+=dq[i]
                bare.physical(command,z['x'][j],z['axis'][j])
                for c in d.contact:
                    if not bare.check(c) or c.dist>.003:continue
                    g,h=c.geom
                    a,b=sorted(bare.label(x) for x in c.geom)
                    if not (a.startswith(side) or b.startswith(side)):continue
                    if a.startswith('grip') and b.endswith(('_cap','_elastomer')):continue
                    weights=c.frame[:3]@(bare.pointjac(m.geom_bodyid[h],c.pos)-bare.pointjac(m.geom_bodyid[g],c.pos))[:,sl]
                    if np.linalg.norm(weights)<1.e-7:continue
                    target=.00045 if a.startswith(side) and b.startswith(side) else .00061
                    # Maintain existing clearance where the original pose is tighter.
                    target=min(target,max(.00004,.995*(c.dist-weights@dq[i])))
                    rows.append(-weights);nums.append(i);mm.append(c.dist-target-weights@dq[i])
            ind=np.arange(22)[None,:]+np.array(nums)[:,None]*22
            M=sparse.csr_matrix((np.ravel(rows),ind.ravel(),np.arange(len(rows)+1)*22),shape=(len(rows),len(js)*22))
            MJ=M@J
            keep=np.flatnonzero(MJ.multiply(MJ).sum(axis=1).A1>1.e-12)
            M=MJ[keep]*100.
            b=np.r_[bounds,100.*np.array(mm)[keep]]
            G=sparse.vstack([fixed,M],format='csc')
            result=clarabel.DefaultSolver(P,-rhs.ravel()[active],G,b,[clarabel.NonnegativeConeT(len(b))],options).solve()
            if str(result.status) not in ('Solved','AlmostSolved'):
                raise RuntimeError(str(result.status))
            delta=abs(coeff[mask]-result.x).max()
            coeff[mask]=result.x
            if delta<.0005:break
        return coeff
    finally:
        bare.m,bare.d=old
        m.geom_margin[:]=saved

        m.geom_size[bare.arm,0]=radius


def validate(z,t,dq):
    from bare import lo,hi
    y = predicted(z,t,dq)
    if not np.isfinite(dq).all() or np.any(dq[:,np.r_[0:7,29:36]]):
        raise ValueError('Nonfinite correction or nonzero arm command')
    if np.any(y['q'] < lo) or np.any(y['q'] > hi):
        raise ValueError('Joint limits exceeded')
    for i in range(2):
        active = z['fn'][:,3*i:3*i+3].max(1)>0.
        if i==0:
            active |= (z['dynamics'][:,13:16].max(1)>0.) | (z['logkey'][:,1]>0.)
        fingers = slice(7+29*i,20+29*i)
        if np.max(abs(y['q'][active,fingers] - z['q'][active,fingers])) > 1.e-12:
            raise ValueError('Loaded finger motion changed')
    near = check_rigid(y,stride=1)
    if any(gap<0 for gap,_ in near.values()):
        raise ValueError(f'Unexpected collision {near}')
    print('Predicted motion at 25 Hz',motion(y))
    print('Closest pairs in mm at 500 Hz',near)
    return y


def main():
    with np.load(DEX/'pick7_ref.npz') as ref:
        t = ref['t']
        if ref['dq'].shape!=(801,58) or not np.allclose(t,np.arange(801)/25):
            raise ValueError('This fit requires the 32 s pick7 reference at 25 Hz')
    with np.load(DEX/'pick7.npz') as data:
        z = dict(data)
    dq = sample(build(z,t))
    validate(z,t,dq)
    DEST.mkdir(exist_ok=True)
    np.savez_compressed(DEST/'gesture.npz',t=t,dq=dq)


if __name__=='__main__':
    main()

