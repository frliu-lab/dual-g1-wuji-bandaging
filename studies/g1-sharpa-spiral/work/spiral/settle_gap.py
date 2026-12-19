"""Full CGAL surface checks and closest thumb/palm gap for handoff 3.

Use the saved 500 Hz states. No interpolation or inter-sample guarantee.
"""
import hashlib
import json
import sys

import numpy as np
from igl.copyleft import cgal
from scipy.optimize import minimize

from nip_release import folder, require
from scene import build
from settle_palm import Boxes, EPS, candidate_pairs, mesh, overlap, transforms

IX = np.arange(5075, 5431)  # Inclusive 10.150 to 10.860 s
GEOMS = ['left_thumb_MC_visual', 'left_hand_C_MC_visual']


def dot(a, b):
    return np.einsum('ij,ij->i', a, b)


def distances(X, Y):
    """Minimise over vertex/face, vertex/edge and interior edge/edge pairs.

    CGAL has already ruled out intersections. Parallel edges are covered
    by endpoint projections, including the collinear case.
    """
    sq = np.full(len(X), np.inf)
    for P, T in ((X, Y), (Y, X)):
        o = T[:, 0]
        u, v = T[:, 1]-o, T[:, 2]-o
        N = np.cross(u, v)
        nn = dot(N, N)
        for p in P.transpose(1, 0, 2):
            w = p-o
            a, b = dot(np.cross(w, v), N), dot(np.cross(u, w), N)
            ok = (a >= 0) & (b >= 0) & (a+b <= nn) & (nn > 0)
            sq[ok] = np.minimum(sq[ok], dot(w, N)[ok]**2/nn[ok])
            for i in range(3):
                w, edge = p-T[:, i], T[:, (i+1)%3]-T[:, i]
                length2 = dot(edge, edge)
                t = np.divide(dot(w, edge), length2, out=np.zeros_like(length2), where=length2>0)
                residual = w-np.clip(t, 0, 1)[:, None]*edge
                sq = np.minimum(sq, dot(residual, residual))
    for i in range(3):
        u = X[:, (i+1)%3]-X[:, i]
        for j in range(3):
            v, w = Y[:, (j+1)%3]-Y[:, j], Y[:, j]-X[:, i]
            N = np.cross(u, v)
            nn = dot(N, N)
            a, b = dot(np.cross(w, v), N), dot(np.cross(w, u), N)
            ok = (a >= 0) & (a <= nn) & (b >= 0) & (b <= nn) & (nn > 0)
            sq[ok] = np.minimum(sq[ok], dot(w, N)[ok]**2/nn[ok])
    return np.sqrt(sq)


def closest(a, b, R, t, radius):
    best = (radius, None, None, None)
    for start, end, ia, ib in candidate_pairs(a, b, R, t, clearance=radius):
        Y = b.v[b.f[ib]]
        for k in range(start, end):
            X = a.v[a.f[ia]] @ R[k]+t[k]
            use = overlap(X, Y, radius+EPS)
            if not use.any():
                continue
            ds = distances(X[use], Y[use])
            j = ds.argmin()
            if ds[j] < best[0]:
                best = (float(ds[j]), k, int(ia[use][j]), int(ib[use][j]))
    return best


def audit(m, q):
    ids = [m.geom(g).id for g in GEOMS]
    rot, x = transforms(m, q, ids)
    R = rot[:, 0].transpose(0, 2, 1) @ rot[:, 1]
    t = np.einsum('ni,nij->nj', x[:, 0]-x[:, 1], rot[:, 1])
    a, b = (Boxes(*mesh(m, g)) for g in ids)
    hits = []
    for k in range(len(q)):
        # Full arrays, independent of the distance query and its BVH.
        pairs = cgal.intersect_other(a.v@R[k]+t[k], a.f, b.v, b.f, True, False)[0]
        if len(pairs):
            hits.append([int(IX[k]), len(pairs), pairs[0].tolist()])
    report = dict(geoms=GEOMS, triangles=[len(a.f), len(b.f)], full_cgal=True,
                  frames_intersecting=len(hits), triangle_pairs=sum(row[1] for row in hits),
                  crossings=hits)
    if hits:
        frame, _, faces = hits[0]
        return dict(report, min_mm=0., frame=frame, faces=faces, time_s=frame/500)
    radius = .000080
    while True:
        distance, k, i, j = closest(a, b, R, t, radius)
        if k is not None:
            break
        radius *= 2
    # Independently optimise the two barycentric points on the winning pair.
    X = (a.v[a.f[i]]@R[k]+t[k])*1000
    Y = b.v[b.f[j]]*1000
    fit = minimize(lambda z: np.sum((X.T@z[:3]-Y.T@z[3:])**2), np.full(6, 1/3),
                   bounds=[(0., 1.)]*6, method='SLSQP', options=dict(ftol=1.e-14),
                   constraints=dict(type='eq', fun=lambda z: [z[:3].sum()-1, z[3:].sum()-1]))
    require(fit.success and abs(np.sqrt(fit.fun)-1000*distance)<1.e-6, 'closest faces')
    return dict(report, min_mm=1000*distance, frame=int(IX[k]), time_s=IX[k]/500,
                faces=[i, j], barycentric_mm=float(np.sqrt(fit.fun)), search_mm=1000*radius)


def run(name):
    require(name.replace('_', '').isalnum(), 'invalid case')
    path = folder/(name+'.npz')
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    m = build('bare')
    with np.load(path, allow_pickle=False) as z:
        np.testing.assert_allclose(z['t'], np.arange(16001)/500-5.6, atol=1.e-9, rtol=0)
        q, dt = z['body_q'], float(z['dt'])
    require(q.shape == (16001,m.nq) and np.isfinite(q).all(), 'complete body state')
    result = audit(m, q[IX])
    result.update(name=name, sha256=sha, dt_s=dt, hz=500, frames=len(IX),
                  window_s=[10.15,10.86], clear=result['frames_intersecting']==0 and result['min_mm']>0.)
    require(sha==hashlib.sha256(path.read_bytes()).hexdigest(), 'changed log')
    (folder/(name+'_gap.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(name, result['triangle_pairs'], 'pairs, minimum mm', result['min_mm'],
          'at', result['time_s'], flush=True)
    return result


def check(name, sha256):
    a = json.loads((folder/(name+'_gap.json')).read_text())
    require(a['name']==name and a['sha256']==sha256 and a['geoms']==GEOMS and
            a['hz']==500 and a['window_s']==[10.15,10.86] and a['frames']==len(IX)
            and a['triangles']==[11600,13786] and a['full_cgal'] is True, 'thumb/palm coverage')
    require(a['clear'] is True and a['triangle_pairs']==a['frames_intersecting']==0
            and a['crossings']==[] and 0<a['min_mm']<a['search_mm']
            and abs(a['min_mm']-a['barycentric_mm'])<1.e-6 and a['frame'] in IX
            and a['time_s']==a['frame']/500, 'thumb/palm gap')
    return a


if __name__=='__main__':
    if len(sys.argv)<2:
        raise SystemExit('usage: python settle_gap.py CASE [CASE ...]')
    rows = [run(key) for key in sys.argv[1:]]
    for row in rows:
        check(row['name'], row['sha256'])

