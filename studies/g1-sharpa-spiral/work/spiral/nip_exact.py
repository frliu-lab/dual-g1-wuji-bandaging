"""CGAL crossings between original hand triangles and the complete nip surface.
Use nip_exact.py KEY [KEY ...] --both for both hands in one 100 Hz pass.
Like feed_exact.py the default token is left_thumb. These tests concern
stored triangle surfaces only and do not establish continuous-time clearance.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from feed_exact import m, d, mj, work, parts, cgal


import ctypes as ct
_bounds=ct.CDLL(str(Path(__file__).with_name('nip_bounds.dll')))
_bounds.pairs.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int]+[ct.c_void_p]*4
_bounds.pairs.restype=None

def compact(v,f):
    i,g=np.unique(f.ravel(),return_inverse=True)
    return v[i],g.reshape(-1,3)

class Links:
    """Use the same visual geometry and triangle predicates as feed_exact."""
    def __init__(self, token):
        self.token = token
        names, self.cache = parts(m, token.split('_')[0])
        self.ids = np.array([i for i in names
                             if i in self.cache and m.geom(i).name.startswith(token)], dtype=int)
        if not len(self.ids):
            raise ValueError(f'No visual geometry for {token}')
        self.bounds = {}
        self.events = {m.geom(i).name: [] for i in self.ids}
        self.narrow = 0
        for i in self.ids:
            v, f = self.cache[i][:2]
            tri = v[f]
            self.bounds[i] = tri.min(1), tri.max(1)

    def check(self, k, V, F, world_lo, world_hi):
        P = d.geom_xpos[self.ids]
        radii = m.geom_rbound[self.ids, None]
        possible = np.all((P + radii >= world_lo - 1e-7) &
                          (P - radii <= world_hi + 1e-7), axis=1)
        for i in self.ids[possible]:
            v, f, _, lo, hi = self.cache[i]
            X = (V - d.geom_xpos[i]) @ d.geom_xmat[i].reshape(3, 3)
            # Avoid a 3x6 Boolean allocation per triangle. Each bit labels
            # one separating plane of the link-local box.
            x, y, z = X.T
            if (x.max() < lo[0] or x.min() > hi[0] or
                    y.max() < lo[1] or y.min() > hi[1] or
                    z.max() < lo[2] or z.min() > hi[2]):
                continue
            # Cull triangles only when all vertices are outside the same slab.
            mask = ((x < lo[0]).astype(np.uint8) | ((x > hi[0]).astype(np.uint8) << 1)
                    | ((y < lo[1]).astype(np.uint8) << 2) | ((y > hi[1]).astype(np.uint8) << 3)
                    | ((z < lo[2]).astype(np.uint8) << 4) | ((z > hi[2]).astype(np.uint8) << 5))
            a, b, c = F.T
            ff = F[(mask[a] & mask[b] & mask[c]) == 0]
            if not len(ff):
                continue
            tri = X[ff]
            xl, xh = tri.min((0, 1)), tri.max((0, 1))
            low, high = self.bounds[i]
            keep = np.all((high >= xl) & (low <= xh), axis=1)
            if not np.any(keep):
                continue
            lo1,hi1,lo2,hi2=[np.ascontiguousarray(a,dtype=np.float64) for a in
                            (low[keep],high[keep],tri.min(1),tri.max(1))]
            ar=np.zeros(len(lo1),bool)
            br=np.zeros(len(lo2),bool)
            _bounds.pairs(len(ar),lo1.ctypes.data,hi1.ctypes.data,len(br),
                          lo2.ctypes.data,hi2.ctypes.data,ar.ctypes.data,br.ctypes.data)
            if not ar.any():continue
            self.narrow += 1
            if len(cgal.intersect_other(*compact(v,f[keep][ar]),*compact(X,ff[br]),True,True)[0]):
                self.events[m.geom(i).name].append(k)

    def result(self, digest, samples):
        steps = sorted({k for hits in self.events.values() for k in hits})
        return dict(mesh='nip', sha256=digest, hz=100, samples=samples,
                    left_thumb_only=self.token == 'left_thumb',
                    narrow_phase_calls=self.narrow, intersecting_samples=len(steps),
                    first_s=steps[0]/100 if steps else None,
                    last_s=steps[-1]/100 if steps else None,
                    crossings_by_link=self.events, clear=not steps)


def inspect(z, tokens, surface):
    body = z['body_q']
    n = len(z['web'])
    if n < 1 or body.shape != (5*(n-1)+1, m.nq) or not np.isfinite(body).all():
        raise ValueError('Invalid 500 Hz body trace for the 100 Hz mesh')
    groups = [Links(token) for token in tokens]
    for k in range(n):
        d.qpos[:] = body[5*k]
        mj.mj_fwdPosition(m, d)
        V, F = surface(z, k)
        V, F = np.ascontiguousarray(V, dtype=float), np.asarray(F)
        if (V.ndim != 2 or V.shape[1] != 3 or not np.isfinite(V).all() or
                F.ndim != 2 or F.shape[1] != 3 or not len(F) or
                F.dtype.kind not in 'iu' or F.min() < 0 or F.max() >= len(V)):
            raise ValueError(f'Invalid nip surface at sample {k}')
        F = np.ascontiguousarray(F, dtype=np.int64)
        lo, hi = V.min(0), V.max(0)
        for group in groups:
            group.check(k, V, F, lo, hi)
    return groups


def audit_groups(path, tokens):
    from nip_surface import surface
    path = Path(path)
    with np.load(path, allow_pickle=False) as src:
        z = {key: src[key] for key in ('body_q', 'web', 'rows', 'logkey', 'x', 'axis', 'unilateral')}
        if 'refine' in src:
            z['refine'] = src['refine']
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    results = {}
    for group in inspect(z, tokens, surface):
        token = group.token
        result = group.result(digest, len(z['web']))
        result['refine'] = int(z.get('refine', 3))
        dest = work / (path.stem + '_' + token + '.json')
        dest.write_text(json.dumps(result, indent=2), encoding='utf-8')
        results[token] = result
        print(path.stem, token, result['intersecting_samples'],
              result['first_s'], result['last_s'], flush=True)
    return results


def audit(path, token='left_thumb'):
    return audit_groups(path, [token])[token]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('keys', nargs='+')
    parser.add_argument('--both', action='store_true')
    args = parser.parse_args()
    for key in args.keys:
        audit_groups(work / (key + '.npz'), ('left', 'right') if args.both else ('left_thumb',))

