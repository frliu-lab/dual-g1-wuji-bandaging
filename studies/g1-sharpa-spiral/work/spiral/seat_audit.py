"""Audit Sharpa joint geometry on the original standalone XMLs, without WBC.

Use seat_audit.py from the study root. The default compares dex/pick7 with
a posture-only diagnostic and a historical large penetration. Output records
remain independent from the dex acceptance checks.

--fit optimizes an additive arm and finger reference for the recorded trial.
To reproduce the local clearances use --fit --name seat3 or, to reuse an
existing seat.npz and its verified mesh report, --refine --name seat3.
--check-fit --name seat3 tests the combined static reference at the video sample times.
No option executes WBC, implies a physical grasp, or changes the gates.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import igl
from igl.copyleft import cgal
from hand_self import Palm, _mesh

BASE = Path(__file__).resolve().parent
OUT = BASE.parents[1]/'outputs/video_retarget'
KEYS = ('thumb_CMC_VL', 'thumb_MC', 'ring_PP', 'pinky_MC')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def graph(v, f):
    e = f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    return csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(v), len(v)))


class Stock:
    def __init__(self, side):
        self.side = side
        self.path = BASE/(side+'_sharpa_wave')/(side+'_sharpa_wave.xml')
        self.m = m = mj.MjModel.from_xml_path(str(self.path))
        assert m.nq == 22 and not np.any(m.qpos0)
        self.d = mj.MjData(m)
        self.ids = {}
        self.e = {}
        for g in np.flatnonzero(m.geom_group == 1):
            body = m.body(m.geom_bodyid[g]).name
            key = body[len(side)+1:]
            if 'elastomer' in m.mesh(m.geom_dataid[g]).name:
                key += '_pad'
            self.ids[key] = g
            self.e[key] = _mesh(m, g)
        self.h = self.ids['hand_C_MC']
        self.palm = Palm(*self.e['hand_C_MC'])
        xml = ET.parse(self.path)
        self.exclude = {p.get('body2')[len(side)+1:] for p in xml.findall('contact/exclude')
                        if p.get('body1') == side+'_hand_C_MC'}
        assert set(KEYS).issubset(self.exclude)
        names = [m.joint(k).name for k in [0, 1, 13, 14, 17]]
        assert names == [side+'_'+s for s in ('thumb_CMC_FE', 'thumb_CMC_AA',
                         'ring_MCP_FE', 'ring_MCP_AA', 'pinky_CMC')]
        self.pose(m.qpos0)
        self.radii = {}
        for key, hinge in [('thumb_MC', 'thumb_CMC_VL'), ('ring_PP', 'ring_MCP_VL')]:
            joint = self.m.geom_bodyid[self.ids[key]]
            assert self.m.body_parentid[joint] == self.m.geom_bodyid[self.ids[hinge]]
            p = self.world(hinge) - self.d.xpos[joint]
            self.radii[key] = float(np.linalg.norm(p, axis=1).max()*1000.)

    def pose(self, row):
        self.d.qpos[:] = row
        mj.mj_fwdPosition(self.m, self.d)

    def world(self, key):
        k = self.ids[key]
        return self.e[key][0] @ self.d.geom_xmat[k].reshape(3, 3).T + self.d.geom_xpos[k]

    def relative(self, key):
        return (self.world(key) - self.d.geom_xpos[self.h]) @ self.d.geom_xmat[self.h].reshape(3, 3)

    def radius(self, key):
        bi = self.m.geom_bodyid[self.ids[key]]
        return np.linalg.norm(self.world(key)-self.d.xpos[bi], axis=1)*1000.

    def intersections(self, key, x):
        # Return actual face pairs, not contacts of the convex collision geoms.
        return cgal.intersect_other(x, self.e[key][1], self.palm.v, self.palm.f,
                                    True, False)[0]

    def inside(self, x):
        p = self.palm
        ids = np.flatnonzero(np.all((x > p.lo) & (x < p.hi), axis=1))
        if not len(ids):
            return ids, np.empty(0)
        src = np.ascontiguousarray(1000.*x[ids], dtype=np.float32)
        votes = np.zeros(len(src), np.uint8)
        for u in p.directions:
            hit = p.scene.run(src, np.tile(u, (len(src), 1)))
            votes += (hit >= 0) & ((p.normals[hit] @ u) > 0)
        ids = ids[votes >= 2]
        if not len(ids):
            return ids, np.empty(0)
        dist = p.tree.squared_distance(p.v, p.f, x[ids])[0]
        return ids, 1000.*np.sqrt(dist)

    def measure(self, key, exact=False):
        x = self.relative(key)
        ids, depth = self.inside(x)
        radii = self.radius(key)[ids]
        r = self.radii.get(key, np.inf)
        result = dict(peak_mm=float(depth.max(initial=0.)),
                      radius_mm=float(radii.max(initial=0.)),
                      outside_parent_mm=float(depth[radii > r].max(initial=0.)))
        if exact:
            hit = self.intersections(key, x)
            result['triangle_pairs'] = len(hit)
            if len(ids):
                v = x[ids[depth.argmax()]]
                result['peak_winding'] = float(igl.winding_number(self.palm.v, self.palm.f, v))
        return result


def root_sweep(a):
    # The directed edge sum of the unmodified palm is zero. Two points
    # in one connected part of the hinge with different winding numbers
    # cannot be joined along that part without meeting the palm surface.
    p = a.palm
    mat = graph(p.v, p.f)
    assert not (mat-mat.T).nnz
    key = 'thumb_CMC_VL'
    _, labels = connected_components(graph(*a.e[key]), directed=False)
    values = np.linspace(*a.m.jnt_range[0], 97)
    q = a.m.qpos0.copy()
    lo, hi, peak, tri = [], [], [], []
    for alpha in values:
        q[0] = alpha
        a.pose(q)
        x = a.relative(key)
        ids, dist = a.inside(x)
        peak.append(float(dist.max(initial=0.)))
        i = ids[dist.argmax()]
        # Restrict the outside witness to the same connected submesh.
        same = np.flatnonzero(labels == labels[i])
        outside = same[~np.isin(same, ids)]
        margin = p.tree.squared_distance(p.v, p.f, x[outside])[0]
        j = outside[margin.argmax()]
        w = igl.winding_number(p.v, p.f, x[[i, j]])
        if abs(w[0]-1.) > 1.e-4 or abs(w[1]) > 1.e-4:
            raise ArithmeticError('Ambiguous winding witnesses in stock hinge')
        lo.append(float(peak[-1]))
        hi.append(float(np.sqrt(margin.max())*1000.))
        tri.append(len(a.intersections(key, x)))
    # Distance to any fixed closed triangle set is 1-Lipschitz. The maximum
    # possible travel to the nearest tested angle is bounded by the chord.
    max_radius = float(a.radius(key).max())
    chord = float(2.*max_radius*np.sin((values[1]-values[0])/4.))
    return dict(samples=len(values), range_rad=values[[0, -1]].tolist(),
                min_interior_witness_mm=min(lo), min_exterior_witness_mm=min(hi),
                peak_mm=max(peak), min_triangle_pairs=min(tri),
                max_radius_mm=max_radius, max_travel_to_nearest_angle_mm=chord,
                winding_continuity_margin_mm=min(min(lo), min(hi))-chord,
                intrinsic_stock_crossing=bool(min(tri) > 0 and min(min(lo), min(hi)) > chord))


def summarize(a, key, rows, test_all=False):
    records = []
    for row in rows:
        a.pose(row)
        records.append(a.measure(key, exact=test_all))
    depths = np.array([r['peak_mm'] for r in records])
    ext = np.array([r['outside_parent_mm'] for r in records])
    worst = int(depths.argmax())
    a.pose(rows[worst])
    info = dict(samples=len(records), peak_index=worst,
                peak=a.measure(key, exact=True),
                max_radius_mm=max(r['radius_mm'] for r in records),
                samples_embedded=int((depths > 1.e-4).sum()),
                samples_material_beyond_parent_radius=int((ext > 1.e-4).sum()),
                outer_peak_mm=float(ext.max()), parent_radius_mm=a.radii.get(key))
    if test_all:
        hits = np.array([r['triangle_pairs'] for r in records])
        info['samples_with_triangle_crossing'] = int(np.count_nonzero(hits))
        info['samples_crossing_despite_zero_sampled_depth'] = int(np.sum((hits>0)&(depths<=1.e-4)))
        info['sampled_clear'] = bool(not np.any(hits) and depths.max() <= 1.e-4)
    return info


def swept(side):
    a = Stock(side)
    neutral = {key: a.measure(key, True) for key in KEYS}
    # Independent excursion of one coordinate at a time. Other joints stay
    # at the native rest angle. The radius is defined by the preceding
    # hinge mesh, before reading any rollouts.
    tests = {}
    for key, idx in [('thumb_MC', 0), ('thumb_MC', 1), ('ring_PP', 14), ('pinky_MC', 17)]:
        rows = np.zeros((81, 22))
        rows[:, idx] = np.linspace(*a.m.jnt_range[idx], len(rows))
        r = summarize(a, key, rows, True)
        r.update(link=key, angles_rad=rows[[0, -1], idx].tolist())
        tests[a.m.joint(idx).name] = r
    return dict(stock_xml_sha256=digest(a.path), stock_palm_exclusions=sorted(a.exclude),
                neutral=neutral, hinge=root_sweep(a), sweeps=tests)


def fit_side(z, side, iters=10, stride=1, trace=True, init=None):
    """Solve at 80 or 40 ms per knot for one 7+22 joint chain.

    Coarse-to-fine SQP uses a time-coupled quadratic smoothing prior and
    linearized contact gaps. The other hand follows the recorded trajectory
    during this fit. The final combined trajectory is checked separately.
    """
    import bare
    from wbc_collision import model as m, buf as d, settools
    from scipy import sparse as sp
    import clarabel
    import time
    ix = np.arange(0,16001,20*stride)
    times=ix/500.
    var=np.arange(29*side,29*side+29)
    dofs=bare.v[var]
    nominal=z['q'][ix][:,var]
    q=nominal.copy()
    if init is not None:
        q+=init[::stride,var]
    # Keep room for differences between clamped splines at knots and the
    # high-rate baseline. These conservative bounds are for the optimizer.
    upper=np.minimum(bare.hi[var]-.012,nominal+np.r_[np.full(7,.72),np.full(22,1.35)])
    lower=np.maximum(bare.lo[var]+.012,nominal-np.r_[np.full(7,.72),np.full(22,1.35)])
    upper[:,7]=np.minimum(upper[:,7],1.66)
    lower[:,7]=np.maximum(lower[:,7],.30)
    upper[:,8]=-.217
    lower[:,8]=-.246
    lower[:,21]=np.maximum(lower[:,21],-.09)
    upper[:,24]=np.minimum(upper[:,24],.099)
    n=len(ix);mvar=n*29
    # These shaper windows bracket all contacts. Validation separately
    # constructs the loaded mask from measured logs at full temporal rate.
    grip=[(5.84,8.29),(9.8,12.36),(16.97,24.12)] if side==0 else [(1.31,6.66),(7.76,10.56),(11.79,24.30)]
    task=np.zeros((n,3),bool)
    for start,end in grip:task[(times>=start)&(times<=end)]=True
    if not side:task[(times>26.14)&(times<28.45),0]=True
    anchor=np.zeros((n,3,3))
    for k,i in enumerate(ix):
        d.qpos[:]=z['body_q'][i];mj.mj_fwdPosition(m,d)
        anchor[k]=d.geom_xpos[bare.padids[side]]
    D1=sp.diags([-1.,1.],[0,1],shape=(n-1,n))
    D2=sp.diags([1.,-2.,1.],[0,1,2],shape=(n-2,n))
    cost=np.r_[[9.,9.,4.,6.,4.,4.,4.],np.ones(13),np.ones(9)*.65]
    H=sp.kron(sp.eye(n)+2./stride**2*(D1.T@D1)+85./stride**4*(D2.T@D2),sp.diags(cost),format='csc')
    opt=clarabel.DefaultSettings();opt.verbose=False;opt.max_iter=65;opt.tol_gap_rel=2e-6;opt.tol_feas=1.e-6; opt.max_threads=1
    jacbuf=np.empty((3,m.nv))
    def jac(b,p):
        mj.mj_jac(m,d,jacbuf,None,p,b)
        return jacbuf[:,dofs]
    def mat(rows,ids):
        return sp.csr_matrix((np.ravel(rows), np.ravel(np.array(ids,dtype=int)[:,None]*29+np.arange(29)),np.arange(len(ids)+1)*29),shape=(len(ids),mvar)).tocsc()
    # Match the existing contact proxy model, retaining the bare roll and
    # the three right pad/grip contacts. Never suppress a mesh in the audit.
    b0,d0=bare.m,bare.d
    bare.m,bare.d=m,d
    margin0=m.geom_margin.copy()
    m.geom_margin[:]=.0018
    original=(m.geom_size.copy(),m.geom_pos.copy(),m.geom_quat.copy())
    try:
        q[:,8]=np.clip(q[:,8],lower[:,8],upper[:,8])
        for it in range(iters+1):
            start=time.perf_counter()
            C=[];g=[];ci=[];E=[];vals=[];ei=[]
            residual=[];gaps=[];pairs=[]
            gain=(1.8e3 if init is None and it<3 else 8.e3 if init is None and it<6 else 3.e4)
            for k,i in enumerate(ix):
                d.qpos[:]=z['body_q'][i]
                settools(m,d,z['tool'][i])
                m.geom_size[bare.arm,0]=.046 if times[k]>24.8 else .049
                full=z['q'][i].copy()
                if init is not None:full+=init[k*stride]
                full[var]=q[k]
                bare.physical(full,z['x'][i],z['axis'][i])
                for j,p in enumerate(d.geom_xpos[bare.padids[side]]):
                    a=jac(bare.bodies[side,j],p)
                    diff=anchor[k,j]-p
                    w=gain if task[k,j] else (36. if j==0 else 24.)
                    E.extend(w*a);ei.extend([k]*3);vals.extend(w*diff)
                    if task[k,j]:residual.append((np.linalg.norm(diff)*1e3,k,j))
                for c in d.contact:
                    if not bare.check(c) or c.dist>.0015:continue
                    x,y=c.geom
                    b,u=m.geom_bodyid[[x,y]]
                    if not (61-30*side<=b<=90-30*side or 61-30*side<=u<=90-30*side):continue
                    if (x in bare.caps[0] or y in bare.caps[0]) and (bare.label(x).startswith('grip') or bare.label(y).startswith('grip')):continue
                    a=c.frame[:3]@(jac(u,c.pos)-jac(b,c.pos))
                    if abs(a).max()<1e-8:continue
                    v=.00045 if b in bare.active and u in bare.active else .00065
                    C.append(-a);ci.append(k);g.append(c.dist-v)
                    gaps.append(c.dist*1000);pairs.append((k,bare.label(x),bare.label(y)))
            if trace:
                worst=max(residual)
                print(side,it,'pad',round(worst[0],4), round(times[worst[1]],3),worst[2],'over.1',sum(e>.1 for e,k,j in residual),'gap',round(min(gaps,default=0.),4),pairs[np.argmin(gaps)] if gaps else (),sum(d<0 for d in gaps),flush=True)
            if it==iters:break
            bef=time.perf_counter()
            T=mat(E,ei)
            P=H+T.T@T
            linear=H@(q-nominal).ravel()-T.T@np.array(vals)
            I=sp.eye(mvar);S=sp.eye(len(g))
            B=mat(C,ci)*100
            A=sp.bmat([[I,None],[-I,None],[B,-S]],format='csc')
            trust=.05 if init is not None else (.20 if it<4 else .1)
            h=np.r_[np.maximum(lower-q,np.minimum(upper-q,trust)).ravel(),-np.minimum(upper-q,np.maximum(lower-q,-trust)).ravel(),100*np.array(g)]
            P=sp.block_diag([P,S*(300. if init is None and it<3 else 4500. if init is None and it<6 else 7.e4)],format='csc')
            sol=clarabel.DefaultSolver(sp.triu(P,format='csc'),np.r_[linear,np.zeros(len(g))],A,h,[clarabel.NonnegativeConeT(len(h))],opt).solve()
            if str(sol.status) not in ('Solved','AlmostSolved'):raise RuntimeError(str(sol.status))
            post=time.perf_counter()
            if trace:print('duration',round(bef-start,2),round(post-bef,2),sol.iterations,flush=True)
            q+=np.array(sol.x[:mvar]).reshape(n,29)*(.86 if init is not None else (.8 if it<4 else .69))
    finally:
        m.geom_size[:],m.geom_pos[:],m.geom_quat[:]=original
        m.geom_margin[:]=margin0
        bare.m,bare.d=b0,d0
    return q-nominal, residual, gaps


def _solve_worker(args):
    side,path = args
    with np.load(path) as data:
        z = {k: data[k] for k in ('body_q','q','tool','x','axis')}
    from scipy.interpolate import CubicSpline
    coarse=fit_side(z, side, iters=9, stride=2)[0]
    warm=np.zeros((801,58))
    warm[:,side*29:side*29+29]=CubicSpline(np.arange(401)*.08,coarse,bc_type='clamped')(np.arange(801)*.04)
    return fit_side(z, side, iters=6, init=warm)[0]


def validation(dq, z, stride=1):
    """Superpose both references and check spline intervals at 500 Hz."""
    import bare
    from wbc_collision import model as m,buf as d,settools
    from scipy.interpolate import CubicSpline
    du = CubicSpline(np.arange(801)*.04,dq,bc_type='clamped')(np.arange(16001)*.002)
    nominal=z['q']
    if not np.array_equal(nominal,z['body_q'][:,bare.qidx]):
        raise ValueError("The recorded joint order differs from the reference")
    q=nominal+du
    offsets=np.zeros((len(q),6))
    angles=np.zeros((len(q),6))
    collisions={}
    b0,d0=bare.m,bare.d
    original=(m.geom_size.copy(),m.geom_pos.copy(),m.geom_quat.copy())
    bare.m,bare.d=m,d
    try:
        for j in range(0,len(q),stride):
            d.qpos[:]=z['body_q'][j]
            mj.mj_kinematics(m,d)
            bid=bare.bodies.ravel()
            R=d.xmat[bid].reshape(6,3,3).copy()
            X=d.xpos[bid]+np.einsum('ijk,ik->ij',R,m.geom_pos[bare.padids.ravel()])
            settools(m,d,z['tool'][j])
            m.geom_size[bare.arm,0]=.046 if j>12400 else .049
            bare.physical(q[j],z['x'][j],z['axis'][j])
            p=d.geom_xpos[bare.padids.ravel()]
            offsets[j]=np.linalg.norm(p-X,axis=1)*1000.
            rot=d.xmat[bid].reshape(6,3,3)
            angles[j]=np.degrees(np.arccos(np.clip((np.einsum('ijk,ijk->i',R,rot)-1.)*.5,-1.,1.)))
            for c in d.contact:
                if c.dist>=0 or not bare.check(c):continue
                x,y=c.geom
                if (x in bare.caps[0] or y in bare.caps[0]) and (bare.label(x).startswith('grip') or bare.label(y).startswith('grip')):continue
                pair=' '.join(sorted([bare.label(x),bare.label(y)]))
                collisions[pair]=max(collisions.get(pair,(0,0)),(-float(c.dist*1000),j/500))
    finally:
        m.geom_size[:],m.geom_pos[:],m.geom_quat[:]=original
        bare.m,bare.d=b0,d0
    loaded=z['fn']>.05
    loaded[:,:3]|=z['dynamics'][:,13:16]>.05
    loaded[:,0]|=z['logkey'][:,1]>.001
    mask=np.zeros(len(q),bool);mask[::stride]=True
    loaded &=mask[:,None]
    if not np.all(loaded.any(axis=0)):
        raise ValueError("Missing loaded-pad samples")
    def worst(v):
        i,k=np.unravel_index(np.argmax(np.where(loaded,v,-np.inf)),v.shape)
        return float(v[i,k]),float(i/500),int(k)
    return dict(interpolated_loaded_pad_mm=worst(offsets),loaded_pad_rotation_deg=worst(angles),
                knot_loaded_pad_mm=worst(offsets*(np.arange(len(q))%20==0)[:,None]),
                worst_step=float(np.max(abs(np.diff(q,axis=0)))*500),
                accel=float(np.max(abs(np.diff(q,axis=0,n=2)))*500**2),
                joint_margin_rad=float(np.minimum(q-bare.lo,bare.hi-q).min()),
                collisions=collisions)


def raise_clearance(z, dq):
    """Move the right palm away from the elbow before the scissors pickup.

    This local least-squares correction keeps the tool grasp untouched. A
    quintic envelope rejoins the unmodified reference before tool contact.
    """
    import bare
    m,d=bare.m,bare.d
    palm=m.body('right_hand_C_MC').id
    arm=bare.v[:7]
    x=np.empty((3,m.nv))
    r=np.empty_like(x)
    def ease(u):
        v=np.clip(u,0.,1.)
        return v**3*(10.-15.*v+6.*v**2)
    out=dq.copy()
    for k in range(393,424):
        i=k*20
        t=k*.04
        w=ease((t-15.72)/.48)*ease((16.96-t)/.49)
        d.qpos[:]=z['body_q'][i]
        d.qpos[bare.qidx]+=dq[k]
        mj.mj_kinematics(m,d)
        mj.mj_comPos(m,d)
        mj.mj_jacBody(m,d,x,r,palm)
        J=np.vstack((x[:,arm],r[:,arm]*.12))
        delta=np.r_[np.array([-.48,.14,-.87])*(.005*w),np.zeros(3)]
        out[k,:7]+=J.T@np.linalg.solve(J@J.T+.000025*np.eye(6),delta)
    return out


def exit_clearance(z, dq):
    """Move the right palm away from the elbow after the scissors return.

    This local least-squares correction keeps the tool grasp untouched. A
    quintic envelope rejoins the unmodified reference before the press.
    """
    import bare
    m,d=bare.m,bare.d
    palm=m.body('right_hand_C_MC').id
    arm=bare.v[:7]
    x=np.empty((3,m.nv))
    r=np.empty_like(x)
    def ease(u):
        v=np.clip(u,0.,1.)
        return v**3*(10.-15.*v+6.*v**2)
    out=dq.copy()
    for k in range(606,650):
        i=k*20
        t=k*.04
        w=ease((t-24.24)/.48)*ease((26.0-t)/.49)
        d.qpos[:]=z['body_q'][i]
        d.qpos[bare.qidx]+=dq[k]
        mj.mj_kinematics(m,d)
        mj.mj_comPos(m,d)
        mj.mj_jacBody(m,d,x,r,palm)
        J=np.vstack((x[:,arm],r[:,arm]*.12))
        delta=np.r_[np.array([-.58,.14,-.80])*(.004*w),np.zeros(3)]
        out[k,:7]+=J.T@np.linalg.solve(J@J.T+.000025*np.eye(6),delta)
    return out


def seat_grasp(z, dq):
    """Resolve pinky/elbow proximity while the three tool pads are loaded."""
    from scipy.optimize import lsq_linear
    import bare
    m,d=bare.m,bare.d
    ix=np.r_[0:8,9:20]
    cols=bare.v[ix]
    buf=np.empty((3,m.nv))
    def jac(b,p):
        mj.mj_jac(m,d,buf,None,p,b)
        return buf[:,cols]
    def ease(u):
        v=np.clip(u,0.,1.)
        return v**3*(10.-15.*v+6.*v**2)
    out=dq.copy()
    b=m.body('right_pinky_MC').id
    for k in list(range(431,449))+list(range(578,596)):
        i=k*20
        t=k*.04
        anchor=17.58 if t<20. else 23.46
        w=ease((.34-abs(t-anchor))/.27)
        d.qpos[:]=z['body_q'][i]
        d.qpos[bare.qidx]+=dq[k]
        start=d.qpos[bare.qidx[ix]]
        normal=np.array([-.70,.06,-.71])
        for it in range(4):
            mj.mj_kinematics(m,d)
            mj.mj_comPos(m,d)
            bids=bare.bodies[0]
            p=d.xpos[bids]+np.einsum('ijk,ik->ij',d.xmat[bids].reshape(3,3,3),m.geom_pos[bare.padids[0]])
            if it==0:
                goal=p.copy()
                dest=d.xpos[b]@normal+.00155*w
            J=np.vstack([jac(j,x) for j,x in zip(bids,p)]+[normal@jac(b,d.xpos[b])])
            diff=np.r_[(goal-p).ravel(),dest-d.xpos[b]@normal]
            q=d.qpos[bare.qidx[ix]]
            A=np.vstack([J,np.eye(len(ix))*.0008])
            rhs=np.r_[diff,.0008*(start-q)]
            x=lsq_linear(A,rhs,bounds=(bare.lo[ix]+.007-q,bare.hi[ix]-.007-q),tol=1.e-12).x
            d.qpos[bare.qidx[ix]]+=x
        out[k,ix]+=d.qpos[bare.qidx[ix]]-start
    return out


def fit(path, prefix):
    with ProcessPoolExecutor(2) as pool:
        dq=np.column_stack(list(pool.map(_solve_worker,[(0,path),(1,path)])))
    keys=('body_q','q','tool','x','axis','fn','dynamics','logkey')
    with np.load(path) as a:
        z={k:a[k] for k in keys}
    dq=raise_clearance(z,dq)
    if prefix == 'seat3':
        dq=seat_grasp(z,exit_clearance(z,dq))
    save_fit(path,prefix,z,dq)


def save_fit(path,prefix,z,dq):
    info=validation(dq,z)
    print('VALIDATE',info,flush=True)
    info['sha256']=digest(path)
    info['posture_only']=True
    info['frames_500Hz']=16001
    info['pad_index_order']=['right thumb','right index','right middle','left thumb','left index','left middle']
    info['pad_metric_order']=['peak_value','elapsed_s','pad_index']
    info['collision_scope']='Contact proxies on recorded object poses with commanded offsets'
    info['fit_ok']=bool(info['interpolated_loaded_pad_mm'][0]<.2 and info['joint_margin_rad']>=0 and not info['collisions'])
    (OUT/'feed'/(prefix+'_fit.json')).write_text(json.dumps(info,indent=2))
    if info['fit_ok']:
        np.savez_compressed(OUT/'feed'/(prefix+'.npz'),t=np.arange(801)*.04,dq=dq)


def refine(path, prefix):
    """Replay only the two local corrections from an existing seat reference."""
    if prefix != 'seat3':
        raise ValueError('Use --name seat3 for this refinement')
    folder = OUT/'feed'
    evidence = json.loads((folder/'seat_mesh.json').read_text())
    source = folder/'seat.npz'
    if digest(source)!=evidence['offset_sha256'] or digest(path)!=evidence['source_sha256']:
        raise ValueError('Parent evidence mismatched')
    keys=('body_q','q','tool','x','axis','fn','dynamics','logkey')
    with np.load(path) as trial, np.load(source) as ref:
        z={k:trial[k] for k in keys}
        dq=ref['dq']
    update=seat_grasp(z,exit_clearance(z,dq))
    save_fit(path,prefix,z,update)
    if not np.array_equal(np.load(folder/'seat3.npz')['dq'],update):
        raise RuntimeError('Verification failed')
    timing(path)


def timing(path):
    from scipy.interpolate import CubicSpline
    folder=OUT/'feed'
    first=folder/'seat.npz'
    second=folder/'seat3.npz'
    with np.load(first) as s, np.load(second) as s3, np.load(path) as trial:
        diff=s3['dq']-s['dq']
        assert diff.shape==(801,58)
        assert not np.any(diff[:,29:])
        knots=s['t']
        t=np.arange(16001)*.002
        fn=trial['fn'][:,:3]>.05
        tool=trial['dynamics'][:,13:16]>.05
        press=trial['logkey'][:,1]>.001
        loaded=(fn | tool).any(1) | press
        assert np.array_equal(knots,s3['t'])
    spline=CubicSpline(knots,diff,bc_type='clamped')
    records=[]
    for lo,hi in ((17.24,17.92),(23.12,23.80),(24.24,26.00)):
        selected=(t>=lo)&(t<=hi)
        q=t[selected]
        records.append(dict(interval_s=[lo,hi],right_loaded_samples=int(loaded[selected].sum()),
                            peak_change_rad=float(abs(spline(q)).max()),
                            peak_rate_change_rad_s=float(abs(spline(q,1)).max()),
                            peak_accel_change_rad_s2=float(abs(spline(q,2)).max())))
    report=dict(reference_only=True,previous=digest(first),reference=digest(second),
                original=digest(path),left_unchanged=True,records=records)
    (folder/'seat3_timing.json').write_text(json.dumps(report,indent=2))


def check_fit(path, prefix, workers=3):
    """Independent visual checks at 25 Hz on the proposed reference only."""
    import bare, hand_self, hand_shell
    from scipy.interpolate import CubicSpline
    folder = OUT/'feed'
    delta = folder/(prefix+'.npz')
    result = json.loads((folder/(prefix+'_fit.json')).read_text())
    if result['sha256'] != digest(path) or not result['fit_ok']:
        raise RuntimeError('No valid reference for this trial')
    with np.load(delta) as v, np.load(path) as z:
        trial = {k:z[k] for k in ('body_q','t','fn','x','axis')}
        trial['body_q'][:,bare.qidx] += CubicSpline(v['t'],v['dq'],bc_type='clamped')(np.arange(16001)*.002)
    checks = dict(source_sha256=digest(path),offset_sha256=digest(delta),
                  reference_only=True, static_loaded_mask_from_original=True)
    with ProcessPoolExecutor(workers) as pool:
        jobs = [(side, key, trial['body_q'][:-1:20,cols]) for side, cols in
                [('right',slice(58,80)),('left',slice(29,51))] for key in KEYS[1:]]
        samples = pool.map(_audit_fit_link,jobs)
        result = hand_self.audit(trial)
        checks['mesh'] = result
        print('visual', {tag: r['frames_intersecting'] for tag,r in result.items()
                         if tag in ('opposite','interdigit')},
              result['finger_palm']['by_mesh'],flush=True)
        report = hand_shell.audit(trial)
        checks['shell'] = report['minimum']
        checks['shell_clear'] = report['sampled_shell_clear']
        print('shell', checks['shell'],flush=True)
        checks['pairs'] = {side+'_'+key : record for (side,key,_),record in zip(jobs,samples)}
    checks['unresolved'] = [k for k,r in checks['pairs'].items() if not r['sampled_clear']]
    checks['stock_hinge_overlap'] = bool(result['root_hinge']['peak_mm']>1.e-4)
    print('unresolved', checks['unresolved'], 'stock hinge overlap', checks['stock_hinge_overlap'])
    (folder/(prefix+'_mesh.json')).write_text(json.dumps(checks,indent=2))


def _audit_fit_link(job):
    side,key,rows = job
    return summarize(Stock(side), key, rows, test_all=True)



def potential(rows):
    changed = rows.copy()
    changed[:, 1] = -.215
    changed[:, 14] = np.maximum(changed[:, 14], -.09)
    changed[:, 17] = np.minimum(changed[:, 17], .10)
    return changed


def trial(job):
    side, key, path = job
    a = Stock(side)
    r = side == 'right'
    with np.load(path, allow_pickle=False) as z:
        q = z['q'][:-1:20, 7:29] if r else z['q'][:-1:20, 36:58]
        assert len(q) == 800 and np.isfinite(q).all()
        body = z['body_q'][:-1:20, 58:80] if r else z['body_q'][:-1:20, 29:51]
        assert np.array_equal(q, body)
        fn = z['fn'][:-1:20, 0 if r else 3]
    candidate = potential(q)
    assert np.all(candidate >= a.m.jnt_range[:, 0]) and np.all(candidate <= a.m.jnt_range[:, 1])
    # This is a static diagnostic only. No forward rollout or contact model
    # is reused to claim the proposed limits are a feasible motor trajectory.
    current = summarize(a, key, q, test_all=(key != 'thumb_CMC_VL'))
    info = dict(source=current)
    if key != 'thumb_CMC_VL':
        test = summarize(a, key, candidate, test_all=True)
        info['posture_only'] = test
        digit = key.split('_')[0]
        pad = a.ids[digit+'_DP_pad']
        def positions(rows):
            result = []
            for row in rows:
                a.pose(row)
                result.append(a.d.geom_xpos[pad].copy())
            return np.array(result)
        delta = np.linalg.norm(positions(candidate)-positions(q), axis=1)*1000.
        info['max_pad_displacement_mm'] = float(delta.max())
        if key == 'thumb_MC':
            info['max_during_loaded_roll_mm'] = float(delta[fn > .8].max(initial=0.))
            info['CMC_FE_range_rad'] = [float(q[:, 0].min()), float(q[:, 0].max())]
            info['CMC_AA_range_rad'] = [float(q[:, 1].min()), float(q[:, 1].max())]
    return info


def negative_control():
    a = Stock('right')
    with np.load(OUT/'fullbody'/'main.npz', allow_pickle=False) as z:
        q = z['q'][665*20, 7:29]
    a.pose(q)
    h = a.measure('thumb_MC', True)
    assert h['outside_parent_mm'] > 4.
    assert h['triangle_pairs'] > 0
    return dict(trial='fullbody/main', frame=665, right_thumb_MC=h)


def reach_bound(side, path, low, high):
    """Lower bound on thumb pad error if only the fingers are adjusted.

    For fixed CMC abduction, the thumb MCP joint sweeps a circle around the
    CMC flexion axis. Projecting to axial position and radial distance gives
    the exact distance to that circle. Let the first joint rotate freely and
    replace the rest of the thumb by a ball of its maximum straight reach.
    These relaxations make the estimate conservative even for unrestricted
    thumb inverse kinematics at the original wrist pose.
    """
    a = Stock(side)
    m, d = a.m, a.d
    tip = a.ids['thumb_DP_pad']
    right = side == 'right'
    with np.load(path, allow_pickle=False) as z:
        rows = z['q'][:-1:20, 7:29] if right else z['q'][:-1:20, 36:58]
        force = z['fn'][:-1:20, 0 if right else 3]
        if right:
            force = np.maximum(force, z['dynamics'][:-1:20, 13])
    a.pose(m.qpos0)
    assert np.linalg.norm(d.xanchor[2]-d.xanchor[3]) < 1.e-8
    distal = np.linalg.norm(m.body_pos[m.geom_bodyid[tip]]) + np.linalg.norm(m.geom_pos[tip])
    origin, axis = d.xanchor[0].copy(), d.xaxis[0].copy()
    def circle(x):
        delta = x-origin
        return [delta@axis, np.linalg.norm(delta-(delta@axis)*axis)]
    arm_length = np.linalg.norm(d.xanchor[2]-d.xanchor[1])
    targets = []
    for q in rows:
        a.pose(q)
        targets.append(circle(d.geom_xpos[tip]))
    # Grid spacing contributes at most the following half-step chord to
    # the bound. The CMC flexion angle need not be discretized.
    beta = np.linspace(low, high, 101)
    circles = []
    pose = m.qpos0.copy()
    for angle in beta:
        pose[1] = angle
        a.pose(pose)
        circles.append(circle(d.xanchor[2]))
    dist = np.linalg.norm(np.array(targets)[:, None]-np.array(circles)[None], axis=2).min(1)
    chord = 2.*arm_length*np.sin((beta[1]-beta[0])/4.)
    bound = 1000.*np.maximum(dist-distal-chord, 0.)
    loaded = force > .5
    idx = int(np.argmax(loaded*bound))
    return dict(CMC_AA_range_rad=[low, high], distal_radius_mm=float(distal*1000.),
                sampling_error_allowance_mm=float(chord*1000.),
                worst_lower_bound_mm=float(bound.max()),
                loaded_peak_lower_bound_mm=float(bound[idx]),
                loaded_peak_frame=idx, normal_force_N=float(force[idx]),
                loaded_frames=int(loaded.sum()),
                loaded_frames_lower_bound_over_1mm=int(((bound > 1.) & loaded).sum()))


def reach_report(path, output):
    report = dict(trial=path.name, sha256=digest(path), wrist_fixed=True,
                  loaded='Thumb normal force over 0.5 N at roll or scissors',
                  interpretation='Positive bounds preclude exact pad tracking under '
                  'these angle limits alone. Zero does not establish feasibility.')
    for side in ('left', 'right'):
        report[side] = {
            'fixed_angle': reach_bound(side, path, -.215, -.215),
            'relaxed_interval': reach_bound(side, path, -.35, -.195),
            'full_range_control': reach_bound(side, path, -.3491, .3491)}
        assert report[side]['full_range_control']['worst_lower_bound_mm'] < 1.e-7
    output.write_text(json.dumps(report, indent=2))


def main():
    args = argparse.ArgumentParser()
    args.add_argument('file', nargs='?', type=Path, default=OUT/'dex'/'pick7.npz')
    args.add_argument('--workers', type=int, default=4)
    args.add_argument('--name', default='seat')
    args.add_argument('--fit', action='store_true')
    args.add_argument('--refine', action='store_true')
    args.add_argument('--check-fit', action='store_true')
    args.add_argument('--reach-only', action='store_true')
    args.add_argument('--reuse-baseline', action='store_true')
    ns = args.parse_args()
    if not ns.name.startswith('seat') or not ns.name.replace('_', '').isalnum():
        raise ValueError('Use a seat-prefixed output name')
    destination = OUT/'feed'
    destination.mkdir(exist_ok=True)
    if ns.refine:
        return refine(ns.file, ns.name)
    if ns.check_fit:
        return check_fit(ns.file, ns.name, ns.workers)
    if ns.fit:
        return fit(ns.file, ns.name)
    reach_report(ns.file, destination/(ns.name+'_reach.json'))
    if ns.reach_only:
        return
    source_digest = digest(ns.file)
    sides = ('right', 'left')
    path = destination/'seat_baseline.json'
    with ProcessPoolExecutor(ns.workers) as pool:
        if ns.reuse_baseline:
            baseline = json.loads(path.read_text())
            for side in sides:
                assert baseline[side]['stock_xml_sha256'] == digest(Stock(side).path)
        else:
            baseline = dict(zip(sides, pool.map(swept, sides)))
            baseline['positive_control'] = negative_control()
            path.write_text(json.dumps(baseline, indent=2))
        jobs = [(side, k, ns.file) for k in KEYS for side in sides]
        results = {s: {} for s in sides}
        for (side, key, _), info in zip(jobs, pool.map(trial, jobs)):
            results[side][key] = info
            print(side, key, 'source', info['source']['peak']['peak_mm'],
                  'limited', info.get('posture_only', {}).get('sampled_clear'),
                  'delta', info.get('max_pad_displacement_mm'), flush=True)
    assert digest(ns.file) == source_digest
    failures = [s+'_'+k for s in sides for k in KEYS
                if results[s][k]['source'].get('samples_with_triangle_crossing', 0) or
                results[s][k]['source']['peak']['peak_mm'] > 1.e-4]
    fixed_failures = [s+'_'+k for s in sides for k in KEYS if k != 'thumb_CMC_VL'
                      and not results[s][k]['posture_only']['sampled_clear']]
    for side in sides:
        assert baseline[side]['hinge']['intrinsic_stock_crossing']
    result = dict(trial=ns.file.name, sha256=source_digest, frames=800, fps=25,
        source=results, all_pairs_zero=not failures, failing_source_pairs=failures,
        diagnostic_limit_rad=dict(thumb_CMC_AA=-.215, ring_MCP_AA_min=-.09,
                                  pinky_CMC_max=.10),
        failing_limited_pairs_excluding_fixed_hinges=fixed_failures,
        fixed_hinge_crossing_remains=True,
        posture_only_has_no_task_validation=True,
        scope=['Only four link pairs against each palm are assessed.',
               'Radius is distance from the link joint to an embedded vertex.',
               'Parent radius bounds the preceding hinge mesh about that joint.',
               'An overlap inside this radius is still a measured crossing.',
               'The limit diagnostic does not preserve fingertip locations.',
               'Stock exclusions provide context only. Existing gates are unchanged.'])
    (destination/(ns.name+'.json')).write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

