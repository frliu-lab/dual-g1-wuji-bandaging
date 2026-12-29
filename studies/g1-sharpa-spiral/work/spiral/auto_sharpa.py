"""Automatic palm-local landmark retargeting to the actual Sharpa Wave chains.

Input order is right then left. Each hand has 21 MediaPipe-order metric
landmarks. Missing wrists or incomplete frames must carry confidence zero.
A joint-space trajectory is solved offline with bounded rates and differences.
No scene trajectory, reference robot action or video phase drives the fit.
"""
from functools import lru_cache
from pathlib import Path

import clarabel
import mujoco as mj
import numpy as np
from scipy import sparse

SIDES = ('right', 'left')
DIGITS = ('thumb', 'index', 'middle', 'ring', 'pinky')
TIPS = np.arange(4, 21, 4)
BASES = TIPS - 3
END = (BASES[:, None] + np.arange(1, 4)).ravel()
# The thumb MCP and all other finger MCP hinge pairs have coincident origins.
# The thumb CMC is the proximal of its two non-coincident axes.
ANCHORS = np.array([[0, 2, 4], [5, 7, 8], [9, 11, 12], [13, 15, 16], [18, 20, 21]])
STOPS = np.array([0, 0, 2, 4, 5, 5, 7, 8, 9, 9, 11, 12, 13, 13, 15, 16, 17, 18, 20, 21, 22])
STARTS = np.repeat([0, 5, 9, 13, 17], 4)
INFLUENCE = ((np.arange(22)[None, :] >= np.r_[0, STARTS][:, None]) &
             (np.arange(22)[None, :] < STOPS[:, None]))
SPEED = 3.5
ACCEL = 32.
LIMIT_MARGIN = .0005
REST = np.array([.65, 0., .25, 0., .4] + [.25, 0., .45, .3]*3 + [.045, .25, 0., .45, .3])
ROOT = Path(__file__).resolve().parent


def _unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or (norm < 1.e-8).any():
        raise ValueError("degenerate or missing landmarks")
    return x / norm


def _basis(x):
    # Exclude thumb CMC and cupping pinky from the calibration.
    forward = _unit(x[..., [5, 9, 13], :].mean(axis=-2) - x[..., 0, :])
    radial = _unit(x[..., 5, :] - x[..., 13, :])
    n = _unit(np.cross(radial, forward))
    return np.stack((n, np.cross(forward, n), forward), axis=-1)


@lru_cache(maxsize=2)
def _chain(side):
    if side not in SIDES:
        raise ValueError("Sharpa side must be right or left")
    stem = side + '_sharpa_wave'
    model = mj.MjModel.from_xml_path(str(ROOT / stem / (stem+'.xml')))
    names = [model.joint(i).name for i in range(model.njnt)]
    if (model.nq != 22 or model.nv != 22 or not np.all(model.jnt_limited)
            or not np.array_equal(model.jnt_qposadr, np.arange(22))
            or any(not names[j].startswith(side+'_'+digit+'_')
                   for digit, row in zip(DIGITS, ANCHORS) for j in row)):
        raise ValueError("unexpected Sharpa XML layout")
    pad = np.array([model.geom(f'{side}_{digit}_elastomer').id for digit in DIGITS])
    # This margin is only for finding near pairs in offline IK.
    model.geom_margin[:] = .0007
    return model, pad, names


def _points(d, pad):
    p = np.zeros((21, 3))
    p[TIPS] = d.geom_xpos[pad]
    p[(BASES[:, None]+np.arange(3))] = d.xanchor[ANCHORS]
    return p


def _jacobian(d, p):
    jac = np.cross(d.xaxis[None], p[:, None, :] - d.xanchor[None])
    return (jac * INFLUENCE[..., None]).transpose(0, 2, 1)


@lru_cache(maxsize=2)
def _template(side):
    m, pad, _ = _chain(side)
    d = mj.MjData(m)
    mj.mj_fwdPosition(m, d)
    return _points(d, pad)


def palm_rotation(xyz, side):
    """Robot-base to source column rotation, or source to robot row rotation."""
    x = np.asarray(xyz, dtype=float)
    if x.shape[-2:] != (21, 3):
        raise ValueError("expected MediaPipe order (...,21,3)")
    return _basis(x) @ _basis(_template(side)).T


def fk_hands(angles):
    """Return metric palm-local landmarks, with tips at pad centres, in input order."""
    q = np.asarray(angles, dtype=float)
    if q.shape[-2:] != (2, 22) or not np.isfinite(q).all():
        raise ValueError('expected finite (...,2,22) joint vectors')
    result = np.empty((*q.shape[:-1], 21, 3))
    for i, side in enumerate(SIDES):
        m, pad, _ = _chain(side)
        d = mj.MjData(m)
        for j, sample in enumerate(q.reshape(-1,2,22)[:,i]):
            d.qpos[:] = sample
            mj.mj_fwdPosition(m, d)
            result.reshape(-1,2,21,3)[j,i] = _points(d, pad)
    return result


def _targets(x, side):
    """Keep measured bone directions, adapt lengths to robot links, retain opposition."""
    ref = _template(side)
    points = (x - x[:, :1]) @ palm_rotation(x, side)
    lengths = np.linalg.norm(ref[END] - ref[END-1], axis=-1)
    segment = _unit(points[:, END]-points[:, END-1]) * lengths[None, :, None]
    scale = np.linalg.norm(ref[9]) / np.linalg.norm(points[:, 9], axis=-1)
    # Allow metacarpal cupping for pinky. Other finger roots are fixed.
    anchor = np.broadcast_to(ref[BASES], (len(x), 5, 3)).copy()
    delta = points[:, 17] * scale[:, None] - ref[17]
    anchor[:, -1] += np.clip(delta, -.007, .007)
    tips = anchor + segment.reshape(-1, 5, 3, 3).sum(axis=2)
    # Anatomical differences are largest at the thumb. Blend the relative
    # aperture of the measured thumb and index/middle pair into this target.
    aperture = points[:, TIPS[1:3]] - points[:, TIPS[:1]]
    opposition = .65 * (tips[:, 1:3]-tips[:, :1]) + .35 * aperture * scale[:, None, None]
    return segment, tips, opposition, lengths


def _differences(n, fps):
    unit = sparse.eye(n, format='csr')
    d1 = unit[1:] - unit[:-1]
    d2 = d1[1:] - d1[:-1]
    d3 = d2[1:] - d2[:-1]
    t = fps / 25.
    reg = (.12*t**2*(d1.T@d1) + 1.6*t**4*(d2.T@d2)
           + .75*t**6*(d3.T@d3))
    identity = sparse.eye(22, format='csr')
    limits = sparse.vstack([unit, d1, d2], format='csr')
    return sparse.kron(reg, identity, format='csc'), sparse.kron(limits, identity, format='csc')


def _near_pairs(m, d):
    """Linearize enabled self-contact gaps at the actual collision points."""
    seen = set()
    for c in sorted(d.contact, key=lambda item: item.dist):
        ids = tuple(c.geom)
        if ids in seen:
            continue
        seen.add(ids)
        a, b = m.geom_bodyid[c.geom]
        j0, j1 = np.empty((2,3,22))
        mj.mj_jac(m, d, j0, None, c.pos, a)
        mj.mj_jac(m, d, j1, None, c.pos, b)
        yield c.frame[:3] @ (j1-j0), c.dist


def _linearize(m, d, pads, q):
    p = np.empty((len(q),21,3))
    j = np.empty((*p.shape,22))
    gaps = []
    for k, sample in enumerate(q):
        d.qpos[:] = sample
        mj.mj_fwdPosition(m, d)
        p[k] = _points(d,pads)
        j[k] = _jacobian(d,p[k])
        gaps.extend((k,g,r) for g,r in _near_pairs(m,d))
    return p, j, gaps


def _solve(x, confidence, side, fps):
    m, pads, names = _chain(side)
    d = mj.MjData(m)
    n = len(x)
    lo, hi = m.jnt_range[:,0]+LIMIT_MARGIN, m.jnt_range[:,1]-LIMIT_MARGIN
    observed = confidence>0.
    # No objective is evaluated on missing frames. Temporal terms bridge
    # gaps in joint space, without constructing fake landmark measurements.
    filled = np.where(observed[:,None,None], x, _template(side))
    seg, tips, opp, lengths = _targets(filled, side)
    q = np.tile(REST,(n,1))
    D, A = _differences(n, fps)
    b = np.r_[np.tile(hi,n), np.full(max(0,n-1)*22,SPEED/fps), np.full(max(0,n-2)*22,ACCEL/fps**2)]
    bmin = np.r_[np.tile(lo,n), -b[n*22:]]
    bounds = sparse.vstack([A,-A],format='csc')
    base_rhs = np.r_[b,-bmin]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_iter = 60
    settings.direct_solve_method = 'qdldl'
    reg = np.full(22,.0008)
    reg[17] = .012
    for iteration in range(12):
        p, j, near = _linearize(m,d,pads,q)
        # Track segment directions, fingertip positions, thumb opposition,
        # and scaled little-finger base in the same robot palm frame.
        errors = [
            ((p[:,END]-p[:,END-1])-seg, j[:,END]-j[:,END-1], .54/lengths),
            (p[:,TIPS]-tips, j[:,TIPS], 17.),
            (p[:,TIPS[1:3]]-p[:,TIPS[:1]]-opp, j[:,TIPS[1:3]]-j[:,TIPS[:1]], 11.),
            (p[:,17:18]-(tips[:,4:5]-seg[:,-3:].sum(axis=1,keepdims=True)), j[:,17:18], 14.)
        ]
        H = np.zeros((n,22,22))
        g = np.zeros((n,22))
        for err,jac,weight in errors:
            w = np.asarray(weight).reshape(1,-1,1)
            r = (err*w).reshape(n,-1,1)
            J = (jac*w[...,None]).reshape(n,-1,22)
            # Bounded influence for inconsistent detections or occluded segments.
            JT = (J/np.sqrt(1.+(r/.38)**2)).transpose(0,2,1)
            H += JT@J
            g += (JT@r).squeeze(-1)
        H *= confidence[:,None,None]
        g *= confidence[:,None]
        H[:,np.arange(22),np.arange(22)] += reg + (.034 if iteration < 2 else .004)
        g += reg*(q-REST)
        # SQP in delta q with optional clearance slack. Slack is measured
        # in mm and penalized to keep close-contact updates well conditioned.
        blocks = sparse.bsr_matrix((H,np.arange(n),np.arange(n+1)),shape=(n*22,n*22))
        cost = blocks.tocsc()+D
        grad = g.ravel()+D@q.ravel()
        rhs = base_rhs-bounds@q.ravel()
        rhs[:n*22] = np.minimum(rhs[:n*22],.48)
        k = A.shape[0]
        rhs[k:k+n*22] = np.minimum(rhs[k:k+n*22],.48)
        mat = bounds
        if near:
            frames, gradients, distances = zip(*near)
            size = len(near)
            G = sparse.csr_matrix((-1000*np.array(gradients).ravel(),
                                  (np.repeat(np.arange(size),22),
                                   (22*np.array(frames)[:,None]+np.arange(22)).ravel())),
                                  shape=(size,n*22))
            mat = sparse.bmat([[bounds,None],[G,-sparse.eye(size)]],format='csc')
            cost = sparse.block_diag([cost, 10.*sparse.eye(size)],format='csc')
            grad = np.r_[grad,np.zeros(size)]
            rhs = np.r_[rhs,1000*np.array(distances)-.32]
        solver = clarabel.DefaultSolver(sparse.triu(cost,format='csc'),grad,mat,rhs,
                                        [clarabel.NonnegativeConeT(len(rhs))],settings)
        sol = solver.solve()
        if sol.status not in (clarabel.SolverStatus.Solved,clarabel.SolverStatus.AlmostSolved):
            raise RuntimeError(f'{side} hand trajectory QP: {sol.status}')
        step = np.asarray(sol.x[:n*22]).reshape(n,22)
        q += step*(.84 if iteration<4 else .65)
        if np.abs(step).max()<.0005:
            break
    p, _, gaps = _linearize(m,d,pads,q)
    pred = p[:,END]-p[:,END-1]
    angle = np.rad2deg(np.arccos(np.clip((_unit(pred)*_unit(seg)).sum(axis=-1),-1.,1.)))
    tip_error = np.linalg.norm(p[:,TIPS]-tips,axis=-1)*1000.
    velocity = np.diff(q,axis=0)*fps
    acceleration = np.diff(velocity,axis=0)*fps
    diagnostics = dict(side=side, names=names, observed_frames=int(observed.sum()),
                       ignored_frames=int((~observed).sum()), iterations=iteration+1,
                       target_tip_median_mm=float(np.median(tip_error[observed])),
                       target_tip_p95_mm=float(np.quantile(tip_error[observed],.95)),
                       segment_median_deg=float(np.median(angle[observed])),
                       segment_p95_deg=float(np.quantile(angle[observed],.95)),
                       joint_limit_margin_rad=float(np.minimum(q-m.jnt_range[:,0],m.jnt_range[:,1]-q).min()),
                       max_speed_rad_s=float(abs(velocity).max(initial=0.)),
                       max_accel_rad_s2=float(abs(acceleration).max(initial=0.)),
                       collision_frames=len({i for i,_,gap in gaps if gap < -1.e-8}),
                       max_penetration_mm=float(max([0.]+[-1000*gap for _,_,gap in gaps])))
    return q, diagnostics


def map_hands(xyz, confidence, *, fps=25.):
    """Fit (frames,2,21,3) metric landmarks to (frames,2,22) radians.

    Hand order is right,left. Confidence in [0,1] is a per-frame weight.
    Zero-confidence poses are ignored. This module only maps local articulation.
    All accuracy metrics refer to the model-normalized keypoint targets.
    """
    x = np.asarray(xyz,dtype=float)
    c = np.asarray(confidence,dtype=float)
    if x.ndim != 4 or x.shape[1:] != (2,21,3) or not len(x):
        raise ValueError('expected (frames,2,21,3) xyz')
    if c.shape != x.shape[:2] or not np.isfinite(c).all() or c.min()<0. or c.max()>1.:
        raise ValueError('expected (frames,2) confidence in [0,1]')
    if not (np.isfinite(fps) and fps>0.):
        raise ValueError('invalid fps')
    if not np.isfinite(x[c>0.]).all() or np.any((c>0.).sum(axis=0)==0):
        raise ValueError('both hands need finite observed frames')
    outputs = [_solve(x[:,i],c[:,i],side,fps) for i,side in enumerate(SIDES)]
    stats = dict(fps=float(fps),frames=len(x),source='local 21-point metric landmarks',
                 targets='bone-length adapted to Sharpa Wave, tip at elastomer centre',
                 clearance_scope='enabled MuJoCo self-contact pairs on output frames only',
                 hands=[item[1] for item in outputs])
    return np.stack([item[0] for item in outputs],axis=1), stats
