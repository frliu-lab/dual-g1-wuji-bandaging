"""Delay free-digit flexion relative to the recorded grip and fit clearances.

Run silk_free.py to generate the additive 25 Hz reference. Run again with
--check to validate the fitted offsets on both stored 500 Hz state logs.
This is offline geometry only. No forces, hand pose or contact state are set
by the correction at rollout time.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys
import json
import numpy as np
import clarabel
from scipy import sparse
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d,minimum_filter1d,maximum_filter1d
from feed_away import geometry,root,m,d,bare,settools,T
from feed_pose import window,sample

# Free MCP, PIP, DIP flexion. Do not alter abduction, thumb, index,
# middle, palm cup, wrist or arm trajectories.
IDX=np.r_[20,22,23,25,27,28,49,51,52,54,56,57]
SIDES=('right','left')
FIELDS=('q','body_q','x','axis','tool','fn','dynamics','logkey','tension')
NAME='mesh4v1'

def load(key):
    with np.load(root/(key+'.npz')) as f:
        return {k:f[k] for k in FIELDS}


def runs(x):
    pairs=np.flatnonzero(np.diff(np.r_[False,x>.25,False])).reshape(-1,2)
    return [(a/500,b/500) for a,b in pairs if b-a>100]


def objective(z):
    q=z['q'][::20,IDX]
    delay=np.array([.015,.033,.058,.082,.112,.141])
    cmd=np.zeros_like(q)
    for side in range(2):
        sl=slice(6*side,6*side+6)
        flex=q[:,sl]
        # Shift only the slow component. Spare clearance during the fastest
        # transitions and let each distal joint trail the proximal joint.
        smooth=gaussian_filter1d(flex,3.1,axis=0)
        u=T[:,None]-delay
        shifted=np.column_stack([np.interp(u[:,i],T,smooth[:,i]) for i in range(6)])
        change=.72*(shifted-smooth)
        roll=runs(z['fn'][:,side*3:side*3+3].max(1))
        tool=runs(z['dynamics'][:,13:16].max(1)) if not side else []
        for a,b in roll+tool:
            # Extend for acquisition, close into the grip, and extend again
            # during unloading. Use recorded contact onsets and releases.
            prepare=window(u,a-.83,a-.34,a-.16,a+.24)
            settle=window(u,a-.19,a+.34,a+.55,a+1.33)
            release=window(u,b-.50,b+.11,b+.25,b+.87)
            curl=np.deg2rad([2.1,3.4,2.,3.,4.6,2.7])
            change+=curl*(-prepare+.79*settle-.83*release)
        if not side:
            # Use the recorded blade angle to anticipate the closing movement.
            a=z['dynamics'][:,12]
            demand=gaussian_filter1d(np.maximum(a[0]-a,0),95)
            if demand.max()>0:
                demand/=demand.max()
                close=np.interp(u+np.array([.070,.055,.045,-.068,-.090,-.095]),np.arange(len(a))/500,demand)
                change+=close*np.deg2rad([2.1,3.2,1.8,2.,3.3,1.9])
                # Ring follows the middle finger in anticipation of cutting.
                # Little finger settles as the tool closes.
                focus=np.argmax(demand>.5)/500
                change+=window(u,focus-1.79,focus-1.03,focus-.80,focus-.19)*np.deg2rad([.7,1.1,.6,-.7,-1.1,-.6])
        else:
            # Relax the free digits as the right hand takes the scissors.
            delay_free=u+np.array([.10,.10,.10,-.09,-.09,-.09])
            effort=window(delay_free,15.36,17.46,18.32,20.36)
            settle=window(delay_free,20.4,21.24,21.59,22.76)
            change+=(-effort+.55*settle)*np.deg2rad([1.7,2.8,1.8,2.9,4.2,2.2])
        cmd[:,sl]=change
    # Preserve tight threading, scissor-handle approach, dressing press.
    protect=([(5.98,6.53),(7.68,8.2),(9.68,10.55),(11.72,12.3),
              (17.58,18.25),(22.9,23.64),(25.5,29.32)],
             [(0.,.53),(5.94,6.56),(7.5,8.38),(9.88,10.57),(11.55,12.78)])
    mask=np.ones_like(cmd,dtype=bool)
    for side,spans in enumerate(protect):
        sl=slice(side*6,side*6+6)
        for a,b in spans:
            mask[(T>=a-.08)&(T<=b+.08),sl]=False
            cmd[:,sl]*=1.-window(T,a-.44,a-.09,b+.09,b+.44)[:,None]
    mask[[0,1,2,-3,-2,-1]]=False
    B=sparse.diags([1.,4.,1.],[-1,0,1],shape=(len(T),len(T)),format='csc')/6
    n=len(T)
    D2=sparse.diags([1.,-2.,1.],[0,1,2],shape=(n-2,n))
    D3=sparse.diags([-1.,3.,-3.,1.],[0,1,2,3],shape=(n-3,n))
    R=9.*(D2.T@D2)+24.*(D3.T@D3)
    H=B.T@(sparse.eye(n)+R)@B
    rhs=B.T@(cmd-.55*R@q)
    return H,rhs,mask


def pose(z,j,v):
    d.qpos[:]=z['body_q'][j]
    settools(m,d,z['tool'][j])
    m.geom_size[bare.arm,0]=.046 if j>12400 else .049
    command=z['q'][j].copy()
    command[IDX]+=v
    bare.physical(command,z['x'][j],z['axis'][j])


def near():
    for c in d.contact:
        if not bare.check(c):continue
        g,h=c.geom
        a,b=sorted((bare.label(g),bare.label(h)))
        if not any(k in a or k in b for k in ('_ring','_pinky')):continue
        yield (a,b),c


@geometry()
def solve(z):
    m.geom_margin[:]=.00165
    A,rhs,mask=objective(z)
    N=len(IDX)
    js=np.unique(np.r_[np.arange(0,16001,15),np.arange(11800,12800,5),np.arange(250,600,5),np.arange(1800,2050,3)])
    t=js/20
    k=t.astype(int)
    w=t-k
    s=np.stack([(1-w)**3,4-6*w*w+3*w**3,1+3*w+3*w*w-3*w**3,w**3],1)/6
    C=sparse.csr_matrix((s.ravel(),np.clip(k[:,None]+np.arange(-1,3),0,800).ravel(),
                         4*np.arange(len(k)+1)),shape=(len(k),len(T)))
    active=np.flatnonzero(mask.ravel())
    J=sparse.kron(C,sparse.eye(N),format='csr')[:,active]
    P=sparse.triu(sparse.kron(A,sparse.eye(N),format='csc')[active][:,active],format='csc')
    I=sparse.eye(len(active))
    limits=np.deg2rad(np.tile([4.,5.,3.,5.,6.,3.8],2))
    lo=np.maximum(-limits,np.minimum(0.,bare.lo[IDX]+.002-minimum_filter1d(z['q'][:,IDX],81,axis=0)[::20]))
    hi=np.minimum(limits,np.maximum(0.,bare.hi[IDX]-.002-maximum_filter1d(z['q'][:,IDX],81,axis=0)[::20]))
    opt=clarabel.DefaultSettings()
    opt.verbose=False
    opt.max_threads=1
    coeff=np.zeros_like(rhs)
    use=np.flatnonzero((C@mask.astype(float)).any(1))
    for it in range(4):
        q=C@coeff
        rows=[];at=[];bound=[]
        for i in use:
            pose(z,js[i],q[i])
            for pair,c in near():
                if c.dist>.0029:continue
                g,h=c.geom
                grad=c.frame[:3]@(bare.pointjac(m.geom_bodyid[h],c.pos)-bare.pointjac(m.geom_bodyid[g],c.pos))[:,IDX]
                if np.linalg.norm(grad)<1.e-8:continue
                initial=c.dist-grad@q[i]
                clearance=min(.0008,max(.0001,.98*initial))
                rows.append(-grad*1e3);at.append(i);bound.append((initial-clearance)*1e3)
        ii=np.arange(N)+np.array(at)[:,None]*N
        G=sparse.csr_matrix((np.ravel(rows),ii.ravel(),np.arange(len(rows)+1)*N),shape=(len(rows),len(js)*N))@J
        keep=np.flatnonzero(G.multiply(G).sum(axis=1).A1>1.e-11)
        E=sparse.vstack([I,-I,G[keep]],format='csc')
        b=np.r_[hi[mask],-lo[mask],np.asarray(bound)[keep]]
        answer=clarabel.DefaultSolver(P,-rhs[mask],E,b,[clarabel.NonnegativeConeT(len(b))],opt).solve()
        if str(answer.status) not in ('Solved','AlmostSolved'):raise ValueError(answer.status)
        change=np.max(abs(coeff[mask]-answer.x))
        coeff[mask]=answer.x
        print(it,change,flush=True)
        if change<1.e-4:break
    out=np.zeros((801,58))
    out[:,IDX]=sample(coeff)
    return out


def timing(q):
    """Diagnose alignment of ring and pinky motion at video frame rate."""
    summary={}
    for i,side in enumerate(SIDES):
        a=q[::20,IDX[6*i:6*i+6]]
        velocity=np.diff(a,axis=0)*25
        grip_velocity=np.diff(a[18*25:22*25],axis=0)*25
        summary[side]=dict(
            peak_velocity_rad_s=float(abs(velocity).max()),
            rms_acceleration_rad_s2=float(np.sqrt(np.mean((np.diff(velocity,axis=0)*25)**2))),
            speed_correlation_18_22_s=float(np.corrcoef(
                grip_velocity[:,:3].mean(1),grip_velocity[:,3:].mean(1))[0,1]))
    return summary


@geometry()
def check(z,dq,stride=5):
    m.geom_margin[:]=.0009
    u=CubicSpline(T,dq,bc_type='clamped')(np.arange(len(z['q']))/500)
    q=z['q']+u
    if np.any(u[:,np.setdiff1d(np.arange(58),IDX)]):raise ValueError('Unexpected digit')
    diff=np.minimum(q-bare.lo,bare.hi-q).min()
    if diff<=0:raise ValueError('Joint limits exceeded')
    gaps={}
    for j in range(0,len(q),stride):
        pose(z,j,u[j,IDX])
        for pair,c in near():
            label=' '.join(pair)
            gaps[label]=min(gaps.get(label,(10,0)),(c.dist*1e3,j/500))
    print('gaps',sorted(gaps.items(),key=lambda kv:kv[1])[:7],flush=True)
    return dict(min_joint_rad=diff,rigid_gaps_mm=gaps,hz=500/stride,
                baseline=timing(z['q']),predicted=timing(q))


def main():
    base=load(NAME)
    if '--check' in sys.argv:
        dq=np.load(root/'silk_free.npz')['dq']
        stride=1
    else:
        dq=solve(base)
        stride=5
        print('peak_deg',np.rad2deg(abs(dq[:,IDX]).max(0)).round(2),flush=True)
        np.savez_compressed(root/'silk_free.npz',t=T,dq=dq)
    report={}
    for key,z in [(NAME,base),(NAME+'Half',load(NAME+'Half'))]:
        report[key]=check(z,dq,stride)
    (root/'silk_free.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':main()

