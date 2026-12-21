"""Check the rendered Sharpa triangles independently of simulation proxies.

Run python work/spiral/hand_shell.py main. All optimizer inputs and returned
points/gaps use SI units. Audit results use mm and elapsed video seconds.
"""
from functools import lru_cache
from typing import NamedTuple
import json
import sys

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from scene import build, center, axis, out


class _Piece(NamedTuple):
    name: str
    body: int
    offset: np.ndarray
    v: np.ndarray
    f: np.ndarray
    radius: float


@lru_cache(maxsize=4)
def parts(m, group=1):
    """Meshes recentered in link axes, using compiled geom transforms."""
    items = []
    for g in range(m.ngeom):
        k = m.geom_dataid[g]
        body = int(m.geom_bodyid[g])
        link = m.body(body).name
        if (k < 0 or m.geom_group[g] != group or
                not any(x in link for x in ('_hand_C_', '_pinky_', '_ring_', '_middle_', '_index_', '_thumb_'))):
            continue
        v0, f0 = m.mesh_vertadr[k], m.mesh_faceadr[k]
        v = m.mesh_vert[v0:v0 + m.mesh_vertnum[k]].astype(float)
        f = m.mesh_face[f0:f0 + m.mesh_facenum[k]].copy()
        local = Rotation.from_quat(np.roll(m.geom_quat[g], -1)).as_matrix()
        v = v @ local.T + m.geom_pos[g]
        origin = v.mean(0)
        v -= origin
        name = link[:-3] + '_elastomer' if 'elastomer' in m.mesh(k).name else link
        items.append(_Piece(name, body, origin, v, f, float(np.linalg.norm(v, axis=1).max())))
    if not items or len(set(p.name for p in items)) != len(items):
        raise ValueError('Unexpected Sharpa mesh names')
    return tuple(items)


def _targets(X, A, elbow_offset):
    elbow = center - .275 * axis + np.asarray(elbow_offset)
    direction = np.array([.013, -.30, .009])
    length = np.linalg.norm(direction)
    return dict(roll=(X, A, (.027, -.059, .059, False)),
                forearm=(center, axis, (.046, -.28, .255, True)),
                elbow=(elbow, direction / length, (.048, 0., length, True)))


def _signed(p, a, shape, gradient=False):
    """Exact point distance to a finite cylinder or capsule, axis through zero."""
    r, low, high, capsule = shape
    h = np.einsum('...i,...i->...', p, a)
    axial = h - np.clip(h, low, high)
    v = p - (h - axial if capsule else h)[..., None] * a
    rho = np.sqrt(np.einsum('...i,...i->...', v, v))
    radial = rho - r
    if capsule:
        if not gradient:
            return radial
        return radial, v / np.maximum(rho, 1.e-14)[..., None]
    ends = np.maximum(h - high, low - h)
    gap = np.minimum(np.maximum(radial, ends), 0.) + np.hypot(np.maximum(radial, 0.), np.maximum(ends, 0.))
    if not gradient:
        return gap
    n = v / np.maximum(rho, 1.e-14)[..., None]
    edge = (radial > 0.) & (ends > 0.)
    normal = np.where((radial >= ends)[..., None], n, np.where((h > (high + low) / 2)[..., None], a, -a))
    combined = radial[..., None] * n + axial[..., None] * a
    return gap, np.where(edge[..., None], combined / np.maximum(1.e-14, gap)[..., None], normal)


def closest(m, d, X, A, margin=.004, elbow_offset=(0., 0., 0.)):
    """For IK after mj_kinematics, one closest visual vertex per nearby pair.

    Returns (part, body_id, target, point_world, normal_world, signed_gap_m).
    normal_world @ point_jacobian differentiates gap for a fixed target.
    For final verification use audit(), which also bounds face interiors.
    """
    pieces = parts(m)
    bids = [p.body for p in pieces]
    rotations = d.xmat[bids].reshape(-1, 3, 3)
    origins = d.xpos[bids] + np.einsum('ijk,ik->ij', rotations, [p.offset for p in pieces])
    radius = np.array([p.radius for p in pieces])
    result = []
    for tag, (origin, direction, shape) in _targets(X, A, elbow_offset).items():
        for j in np.flatnonzero(_signed(origins - origin, direction, shape) - radius < margin):
            p = pieces[j]
            world = p.v @ rotations[j].T + origins[j]
            distances = _signed(world - origin, direction, shape)
            i = distances.argmin()
            if distances[i] < margin:
                gap, normal = _signed(world[i] - origin, direction, shape, True)
                result.append((p.name, p.body, tag, world[i], normal, float(gap)))
    return result


def _refine(tri, a, shape, threshold, tol=1.e-5):
    """Bound minimum signed distance across triangles by supporting planes.

    Each tangent plane to the convex signed-distance function bounds it
    from below. Its minimum over a triangle occurs at a vertex. Subdivide
    any triangle whose lower bound can still change the reported result.
    """
    best = np.inf
    proven = np.inf
    for _ in range(10):
        gaps, normals = _signed(tri, a, shape, True)
        best = min(best, float(gaps.min()))
        edges = np.roll(tri, 1, axis=1) - tri
        right = np.einsum('ijk,ijk->ij', edges, normals)
        left = np.einsum('ijk,ijk->ij', -np.roll(edges, -1, axis=1), normals)
        bound = np.max(gaps + np.minimum(0., np.minimum(right, left)), axis=1)
        active = bound < min(threshold, best) - tol
        proven = min(proven, float(bound[~active].min(initial=np.inf)))
        if not active.any():
            return proven, best
        if active.sum() > 10000:
            break
        v = tri[active]
        mids = (v + np.roll(v, 1, axis=1)) * .5
        tri = np.concatenate([mids, np.stack((v, mids, np.roll(mids, -1, axis=1)), axis=2).reshape(-1, 3, 3)])
    return min(proven, float(bound.min())), best


def _row(piece, positions, rotations, target, times, loaded=None):
    """One mesh against one target over the selected frame times."""
    origin, direction, shape = target
    offsets = np.einsum('ni,nij->nj', positions - origin, rotations)
    axes = np.einsum('ni,nij->nj', np.broadcast_to(direction, offsets.shape), rotations)
    center_gaps = _signed(offsets, axes, shape)
    start = center_gaps.argmin()
    v = piece.v
    initial = _signed(v + offsets[start], axes[start], shape).min()
    broad = center_gaps - piece.radius
    ids = np.flatnonzero((broad <= initial + 1.e-10) | (False if loaded is None else loaded))
    lower = broad.copy()
    samples = np.full(len(times), np.inf)
    vertex = np.empty(len(times), dtype=int)
    # Distances are invariant to the link transform. Evaluate axial and
    # transverse projections in link axes, with all vertices in each batch.
    r, low, high, capsule = shape
    norm2 = np.einsum('ij,ij->i', v, v)
    for chunk in range(0, len(ids), 96):
        k = ids[chunk:chunk + 96]
        w, u = offsets[k], axes[k]
        h = u @ v.T + np.einsum('ij,ij->i', w, u)[:, None]
        d2 = (2 * w) @ v.T + np.einsum('ij,ij->i', w, w)[:, None] + norm2
        d2 -= h*h
        if capsule:
            dist = np.sqrt(np.maximum(0., d2) + (h - np.clip(h, low, high))**2) - r
        else:
            radial = np.sqrt(np.maximum(0., d2)) - r
            ends = np.maximum(h - high, low - h)
            dist = np.minimum(np.maximum(radial, ends), 0.) + np.hypot(np.maximum(radial, 0.), np.maximum(ends, 0.))
        ii = dist.argmin(axis=1)
        vertex[k] = ii
        samples[k] = dist[np.arange(len(k)), ii]
        # One plane per frame certifies the entire shell if its projection
        # provides a sufficient gap. Refine only ambiguous frames.
        _, n = _signed(v[ii] + w, u, shape, True)
        lower[k] = np.maximum(lower[k], samples[k] + (n @ v.T).min(1) - np.einsum('ij,ij->i', v[ii], n))
    threshold = min(.003, float(samples.min()))
    vertex_min = float(samples.min())
    for k in np.flatnonzero(lower < threshold - 1.e-5):
        lo, hi = _refine((v + offsets[k])[piece.f], axes[k], shape, threshold)
        samples[k] = min(samples[k], hi)
        lower[k] = max(lower[k], lo)
        threshold = min(threshold, hi)
    j = int(samples.argmin())
    row = dict(vertex_gap_mm=1000*vertex_min, gap_mm=float(samples[j]*1000),
               lower_mm=float(lower.min()*1000), worst_index=j, elapsed_s=float(times[j]),
               penetrating_samples=int(np.count_nonzero(samples < 0.)))
    if loaded is not None and loaded.any():
        row['loaded_vertex_gap_mm'] = (1000 * np.percentile(samples[loaded], [0., 50., 100.])).tolist()
    return row


def audit(z, m=None, stride=20, elbow_offset=(0., 0., 0.), *, include_endpoint=False):
    """Movie checks omit the extra endpoint. Dense checks can include it."""
    if m is None:
        m = build('bare')
    d = mj.MjData(m)
    idx = np.arange(0, len(z['t']) if include_endpoint else len(z['t']) - 1, stride)
    t = z['t'][idx] + 5.6
    X, A = z['x'][idx], z['axis'][idx]
    if not np.allclose(np.linalg.norm(A, axis=1), 1., atol=1.e-7):
        raise ValueError('Roll axes must be unit vectors')
    links = parts(m)
    bids = [p.body for p in links]
    mats = np.empty((len(t), len(links), 3, 3))
    positions = np.empty((len(t), len(links), 3))
    for i, q in enumerate(z['body_q'][idx]):
        d.qpos[:] = q
        mj.mj_kinematics(m, d)
        mats[i] = d.xmat[bids].reshape(-1, 3, 3)
        positions[i] = d.xpos[bids]
    targets = _targets(X, A, elbow_offset)
    caps = [s + '_' + f for s in ('right', 'left') for f in ('thumb', 'index', 'middle')]
    loaded = z['fn'][idx] > .5
    result = dict(samples=len(t), dt_s=float(t[1]-t[0]), elbow_offset_m=list(elbow_offset),
                  links={}, proxy_caps={}, minimum={})
    for j, p in enumerate(links):
        R = mats[:, j]
        origin = positions[:, j] + R @ p.offset
        finger = p.name.removesuffix('_elastomer')
        active = loaded[:, caps.index(finger)] if finger in caps else None
        if active is not None:
            g = m.geom(finger + '_cap').id
            mid = positions[:, j] + R @ m.geom_pos[g]
            cap = {}
            for tag, (o, a, sh) in targets.items():
                gap = _signed(mid - o, a, sh) - m.geom_size[g, 0]
                cap[tag] = dict(gap_mm=float(gap.min()*1000), elapsed_s=float(t[gap.argmin()]),
                                penetrating_samples=int(np.count_nonzero(gap < 0.)))
            result['proxy_caps'][finger] = cap
        result['links'][p.name] = {tag: _row(p, origin, R, target, t, active if tag == 'roll' else None)
                                   for tag, target in targets.items()}
    for tag in targets:
        records = {p: f[tag] for p, f in result['links'].items()}
        worst = min(records, key=lambda p: records[p]['gap_mm'])
        result['minimum'][tag] = dict(link=worst, **records[worst],
                                      all_lower_mm=min(r['lower_mm'] for r in records.values()))
    result['sampled_shell_clear'] = all(x['all_lower_mm'] > 0 for x in result['minimum'].values())
    return result


if __name__ == '__main__':
    for key in sys.argv[1:] or ['main']:
        with np.load(out/'fullbody'/(key+'.npz')) as trial:
            print(json.dumps({key: audit(trial)}, indent=2))
