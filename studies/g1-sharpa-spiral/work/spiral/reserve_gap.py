"""Full 500 Hz left thumb MC to palm surface audit.

A measured gap in the independently audited 356-pose window is an upper
bound on the whole-run minimum. The swept BVH discards only triangle pairs
that cannot improve the search radius. Unresolved pairs are checked by
CGAL for intersections and by vertex/face and edge/edge distances otherwise.
The result concerns stored samples only, with no inter-sample guarantee.
"""
import hashlib
import json
import sys

import numpy as np
from igl.copyleft import cgal
from scipy.optimize import minimize

import settle_gap
from nip_release import folder, require
from scene import build
from settle_gap import GEOMS, IX, distances
from settle_palm import Boxes, EPS, candidate_pairs, mesh, overlap, transforms

FRAMES = 16001
HZ = 500


def intersections(a, b, R, t, ia, ib):
    """Return original face IDs after compacting the CGAL input."""
    i, j = np.unique(ia), np.unique(ib)
    va, fa = np.unique(a.f[i].ravel(), return_inverse=True)
    vb, fb = np.unique(b.f[j].ravel(), return_inverse=True)
    pairs = cgal.intersect_other(a.v[va]@R+t, fa.reshape(-1,3),
                                 b.v[vb], fb.reshape(-1,3), True, False)[0]
    return np.column_stack((i[pairs[:,0]], j[pairs[:,1]])) if len(pairs) else []


def scan(a, b, R, t, radius):
    """Values equal to radius are lower bounds, never reported as exact gaps."""
    value = np.full(len(R), radius)
    faces = np.full((len(R),2), -1, dtype=int)
    crosses = {}
    tested = 0
    # Limit the number of BVH nodes in memory, retaining each input pose.
    arc = np.linalg.norm(np.diff(t,axis=0),axis=1)
    arc += a.max_radius*np.linalg.norm(np.diff(R,axis=0),axis=(1,2))
    block = np.floor(np.r_[0.,np.cumsum(arc)]/.030)
    bounds = np.r_[0,np.flatnonzero(np.diff(block))+1,len(R)]
    for lo, hi in zip(bounds[:-1],bounds[1:]):
        for start, end, ia, ib in candidate_pairs(
                a,b,R[lo:hi],t[lo:hi],max_sweep=.00030,clearance=radius):
            A, B = a.v[a.f[ia]], b.v[b.f[ib]]
            low, high = B.min(1)-radius-EPS, B.max(1)+radius+EPS
            step = max(1, 40000//len(ia))
            for i in range(lo+start, lo+end, step):
                stop = min(i+step, lo+end)
                x = np.einsum('nki,tij->tnkj',A,R[i:stop])+t[i:stop,None,None,:]
                frame, pair = np.nonzero(((x.max(2)>=low)&(x.min(2)<=high)).all(2))
                keep = overlap(x[frame,pair], B[pair], radius+EPS)
                if not keep.any():
                    continue
                frame, pair = frame[keep], pair[keep]
                X, Y = x[frame,pair], B[pair]
                possible = overlap(X,Y,EPS)
                for offset in np.unique(frame[possible]):
                    k = int(i+offset)
                    z = pair[possible & (frame==offset)]
                    hits = intersections(a,b,R[k],t[k],ia[z],ib[z])
                    if len(hits):
                        crosses[k] = len(hits)
                        value[k], faces[k] = 0., hits[0]
                # A true crossing already has distance zero.
                ds = distances(X,Y)
                tested += len(ds)
                edges = np.r_[0,np.flatnonzero(np.diff(frame))+1,len(ds)]
                for p,q in zip(edges[:-1],edges[1:]):
                    k = int(i+frame[p])
                    j = p+ds[p:q].argmin()
                    if ds[j] < value[k]:
                        value[k] = ds[j]
                        faces[k] = (ia[pair[j]],ib[pair[j]])
    return value, faces, crosses, tested


def low_regions(mm, threshold):
    edges = np.flatnonzero(np.diff(np.r_[False, mm<threshold, False])).reshape(-1,2)
    rows = []
    for p,q in edges:
        j = int(p+mm[p:q].argmin())
        rows.append(dict(start_s=p/HZ, end_s=(q-1)/HZ, frames=int(q-p),
                         time_s=j/HZ, min_mm=float(mm[j])))
    return rows


def audit(m, q, ref):
    ids = [m.geom(g).id for g in GEOMS]
    a, b = (Boxes(*mesh(m,g)) for g in ids)
    rot, x = transforms(m,q,ids)
    R = rot[:,0].transpose(0,2,1)@rot[:,1]
    t = np.einsum('ni,nij->nj',x[:,0]-x[:,1],rot[:,1])
    radius = max(.000060, ref['min_mm']*.001+.000003)
    value, faces, crosses, tested = scan(a,b,R,t,radius)
    mm = value*1000
    k = int(mm.argmin())
    require(value[k]<radius and faces[k].min()>=0, 'unresolved global minimum')
    i,j = faces[k]
    X = (a.v[a.f[i]]@R[k]+t[k])*1000
    Y = b.v[b.f[j]]*1000
    fit = minimize(lambda z: np.sum((X.T@z[:3]-Y.T@z[3:])**2),
                   np.full(6, 1/3), bounds=[(0.,1.)]*6, method='SLSQP',
                   options=dict(ftol=1.e-14),
                   constraints=dict(type='eq', fun=lambda z: [z[:3].sum()-1,z[3:].sum()-1]))
    independent = float(np.sqrt(fit.fun))
    require(fit.success and abs(independent-mm[k])<1.e-6, 'closest face optimisation')
    win = int(IX[mm[IX].argmin()])
    inside = {u:n for u,n in crosses.items() if IX[0]<=u<=IX[-1]}
    reference = {u:n for u,n,_ in ref['crossings']}
    match = (inside==reference and abs(mm[win]-ref['min_mm'])<1.e-8
             and abs(mm[ref['frame']]-ref['min_mm'])<1.e-8)
    window = dict(frames=len(IX), start_s=IX[0]/HZ, end_s=IX[-1]/HZ,
                  full_cgal=ref['full_cgal'], frame=win, min_mm=float(mm[win]),
                  reference_min_mm=ref['min_mm'], reference_frame=ref['frame'],
                  frames_intersecting=len(inside), matched=bool(match))
    return dict(geoms=GEOMS, triangles=[len(a.f),len(b.f)], window_check=window,
                frames=len(q), hz=HZ, first_index=0, last_index=len(q)-1,
                frame=k, time_s=k/HZ, min_mm=float(mm[k]), faces=[int(i),int(j)],
                barycentric_mm=independent, tested_triangle_pairs=tested,
                search_mm=radius*1000, exact_frames=int(np.sum(value<radius)),
                bounded_frames=int(np.sum(value>=radius)),
                below_0p05_mm=low_regions(mm,.05), below_0p02_mm=low_regions(mm,.02),
                frames_intersecting=len(crosses), triangle_pairs=sum(crosses.values()),
                crossings=sorted(crosses.items()), clear=bool(match and not crosses and mm[k]>0))


def run(name):
    require(name.replace('_','').isalnum(), 'invalid case name')
    path = folder/(name+'.npz')
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    m = build('bare')
    with np.load(path, allow_pickle=False) as z:
        q, dt = z['body_q'], float(z['dt'])
        np.testing.assert_allclose(z['t'],np.arange(FRAMES)/HZ-5.6,rtol=0,atol=1.e-9)
    require(q.shape==(FRAMES,m.nq) and np.isfinite(q).all(), 'complete body states')
    if (folder/(name+'_gap.json')).is_file():
        ref = settle_gap.check(name,sha)
    else:
        ref = settle_gap.audit(m,q[IX])
    result = audit(m,q,ref)
    result.update(name=name,sha256=sha,dt_s=dt)
    require(sha==hashlib.sha256(path.read_bytes()).hexdigest(), 'changed log')
    (folder/(name+'_reservegap.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(name, result['min_mm'], 'mm at', result['time_s'], 's, crossing frames',
          result['frames_intersecting'], 'window matched', result['window_check']['matched'],flush=True)
    return result


def check(name, sha256):
    a = json.loads((folder/(name+'_reservegap.json')).read_text())
    require(a['name']==name and a['sha256']==sha256 and a['geoms']==GEOMS and
            a['triangles']==[11600,13786] and a['hz']==HZ and a['frames']==FRAMES and
            (a['first_index'],a['last_index'])==(0,FRAMES-1) and
            a['exact_frames']>0 and a['bounded_frames']>=0 and
            a['exact_frames']+a['bounded_frames']==FRAMES, 'full thumb/palm coverage')
    w = a['window_check']
    require(w['matched'] is True and w['full_cgal'] is True and
            w['frames']==len(IX) and w['frame'] in IX and w['reference_frame'] in IX and
            (w['start_s'],w['end_s'])==(10.15,10.86) and w['frames_intersecting']==0 and
            abs(w['min_mm']-w['reference_min_mm'])<1.e-8, 'reference window')
    require(a['clear'] is True and a['triangle_pairs']==a['frames_intersecting']==0 and
            a['crossings']==[] and 0<a['min_mm']<=w['min_mm']<a['search_mm'] and
            abs(a['min_mm']-a['barycentric_mm'])<1.e-6 and 0<=a['frame']<FRAMES and
            a['time_s']==a['frame']/HZ, 'thumb/palm gap')
    return a


if __name__=='__main__':
    if len(sys.argv)<2:
        raise SystemExit('usage: python reserve_gap.py CASE [CASE ...]')
    reports = [run(key) for key in sys.argv[1:]]
    for record in reports:
        check(record['name'],record['sha256'])

