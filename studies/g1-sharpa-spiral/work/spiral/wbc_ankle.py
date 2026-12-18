"""Audit the source G1 shin/foot meshes, including their overlapping pin.

The solver assumes stance support at the five sole spheres per foot. This
independent check retains every original triangle, including parts of the
imported linkage which already intersect at zero joint angles. Surface
intersection and sampled signed depths are reported separately.

Usage: python work/spiral/wbc_ankle.py main half
"""
from functools import lru_cache
import json
import sys

import igl
import mujoco as mj
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from scene import build, out


def _mesh(m, d, name):
    """Recover world triangles from the exact visual/collider asset."""
    g = m.geom(name).id
    i = m.geom_dataid[g]
    v0 = m.mesh_vertadr[i]
    f0 = m.mesh_faceadr[i]
    v = m.mesh_vert[v0:v0 + m.mesh_vertnum[i]].astype(float)
    f = m.mesh_face[f0:f0 + m.mesh_facenum[i]].astype(np.int64)
    v = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
    # Identify parts by connectivity rather than triangle order.
    a, b = f.ravel(), f[:, [1, 2, 0]].ravel()
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(v), len(v)))
    _, component = connected_components(graph, directed=False)
    return v, f, component[f[:, 0]]


def _partitions(v, f, ids, center, frame):
    local = (v - center) @ frame
    pins = []
    for i in np.unique(ids):
        vertices = local[np.unique(f[ids == i])]
        mid = (vertices.min(0) + vertices.max(0)) / 2
        # A transverse, chamfered 6 x 36 mm pin in the source ankle assembly.
        if (np.allclose(np.ptp(vertices, axis=0), [.006, .036, .006], atol=.00004)
                and np.allclose(mid, [.022, 0., .008], atol=.0001)):
            pins.append(i)
    if len(pins) != 1 or np.count_nonzero(ids == pins[0]) != 192:
        raise ValueError("Unrecognized ankle mesh. Recheck the pin geometry.")
    return ids == pins[0]


def _distances(a, b, tol=.0032):
    """Triangle distances after conservative AABB pruning.

    Pairs omitted by the broad phase have an axis gap greater than tol.
    This gives the true minimum if smaller than tol, else a lower bound.
    """
    lo, hi = a.min(1), a.max(1)
    bl, bh = b.min(1), b.max(1)
    ii = np.flatnonzero(((hi >= bl.min(0) - tol) & (lo <= bh.max(0) + tol)).all(1))
    jj = np.flatnonzero(((bh >= lo.min(0) - tol) & (bl <= hi.max(0) + tol)).all(1))
    nearest = np.full(len(a), tol**2)
    for start in range(0, len(ii), 128):
        block = ii[start:start + 128]
        mask = np.ones((len(block), len(jj)), dtype=bool)
        for axis in range(3):
            mask &= hi[block, None, axis] >= bl[None, jj, axis] - tol
            mask &= lo[block, None, axis] <= bh[None, jj, axis] + tol
        i, j = np.nonzero(mask)
        for u, v in zip(block[i], jj[j]):
            sq, _, _ = igl.simplex_simplex_squared_distance(a[u], b[v])
            nearest[u] = min(nearest[u], sq)
    return np.sqrt(nearest)


def _pin_depth(vertices, faces, pin):
    # Sample triangle interiors too. Vertices alone miss most of each rod.
    u = np.linspace(0., 1., 65)
    uv = np.stack(np.meshgrid(u, u), -1).reshape(-1, 2)
    uv = uv[uv.sum(1) <= 1.]
    bary = np.c_[uv, 1. - uv.sum(1)]
    samples = (bary @ pin).reshape(-1, 3)
    dist, _, _, _ = igl.signed_distance(samples, vertices, faces,
                                         igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL)
    return float(max(0., -dist.min()) * 1000)


def _geometry(m, d, side):
    knee = side + '_knee_link'
    foot = side + '_ankle_roll_link'
    shin, f, parts = _mesh(m, d, knee)
    v, g, components = _mesh(m, d, foot)
    ankle = m.body(foot).id
    roll = d.xpos[ankle]
    pitch = d.xpos[m.body(side + '_ankle_pitch_link').id]
    pin = _partitions(v, g, components, roll, d.xmat[ankle].reshape(3, 3))
    raw = mj.mj_geomDistance(m, d, m.geom(knee).id, m.geom(foot).id, .1, None)
    pin_dist = _distances(shin[f], v[g[pin]])
    other = _distances(shin[f], v[g[~pin]])
    hit = np.unique(parts[pin_dist < 1.e-9])
    # The two simplified rod meshes are each about 170 mm tall and 19 mm
    # wide. Retain all other triangles when bounding possible new contacts.
    rod_counts = sorted(int(np.count_nonzero(parts == i)) for i in hit)
    if rod_counts != [472, 484]:
        raise ValueError(f"Unexpected {side} attachment intersections: {rod_counts}")
    third = pin_dist[~np.isin(parts, hit)].min()
    report = dict(hull_gap_mm=float(raw * 1000),
                  pin_rod_face_counts=rod_counts,
                  pin_sampled_depth_mm=_pin_depth(shin, f, v[g[pin]]),
                  nonpin_gap_lower_mm=float(other.min() * 1000),
                  pin_to_other_parts_lower_mm=float(third * 1000))
    radius = np.array([np.linalg.norm(v - p, axis=1).max() for p in (pitch, roll)])
    pin_radius = np.array([np.linalg.norm(v[g[pin]] - p, axis=-1).max() for p in (pitch, roll)])
    return report, radius, pin_radius, float(v[:, 2].min())


@lru_cache(maxsize=4)
def _baseline(q0, floor):
    m = build('bare')
    d = mj.MjData(m)
    data = {}
    for side in ('left', 'right'):
        d.qpos[:] = m.qpos0
        mj.mj_fwdPosition(m, d)
        neutral = _geometry(m, d, side)[0]
        d.qpos[:22] = q0
        mj.mj_fwdPosition(m, d)
        start, radius, pin_radius, foot_z = _geometry(m, d, side)
        start['sole_mesh_gap_to_support_plane_mm'] = (foot_z - floor) * 1000
        data[side] = (neutral, start, radius, pin_radius)
    return data


def audit(z):
    """Separate static asset interference from motion-dependent clearance."""
    q0 = z['stance_q']
    q = z['body_q']
    indices = [11, 12, 17, 18]
    delta = np.max(abs(q[:, indices] - q0[indices]), axis=0)
    # For semi-implicit Euler each scalar hinge position has second
    # differences bounded by max |acceleration| times dt^2. Maximum
    # departure from each logged chord is at most A * sample_gap^2 / 8.
    t = z['t']
    if len(q) != len(t) or len(t) < 2 or np.any(np.diff(t) <= 0):
        raise ValueError("Inconsistent whole-body sample times")
    gap = np.max(np.diff(t))
    envelope = delta + z['body_peaks'][6] * gap**2 / 8.
    if not np.isfinite(envelope).all():
        raise ValueError("Non-finite ankle range")
    result = dict(coverage='between first and last log, excluding initial settling',
                  simulation_interval_s=t[[0, -1]].tolist(),
                  elapsed_interval_s=(t[[0, -1]] + 5.6).tolist(),
                  imported_pin_interference=True,
                  unmodified_meshes_separated=False)
    baseline = _baseline(tuple(q0[:22]), float(z['floor_z']))
    for i, side in enumerate(('left', 'right')):
        neutral, start, r, rp = baseline[side]
        # In the shank frame, only ankle pitch and roll move these rigid
        # meshes. A rotation moves a point by at most radius times |angle|.
        angles = envelope[2*i:2*i + 2]
        movement = float(r @ angles * 1000)
        pin_movement = float(rp @ angles * 1000)
        result[side] = dict(neutral=neutral, stance=start,
                            sampled_max_change_rad=delta[2*i:2*i + 2].tolist(),
                            motion_bound_mm=movement,
                            pin_motion_bound_mm=pin_movement,
                            nonpin_gap_lower_mm=start['nonpin_gap_lower_mm'] - movement,
                            pin_to_other_parts_lower_mm=start['pin_to_other_parts_lower_mm'] - pin_movement)
    result['no_new_part_intersections'] = all(
        min(result[s]['nonpin_gap_lower_mm'], result[s]['pin_to_other_parts_lower_mm']) > 0.
        for s in ('left', 'right'))
    return result


if __name__ == '__main__':
    for key in sys.argv[1:] or ['main']:
        with np.load(out / 'fullbody' / (key + '.npz')) as trial:
            print(json.dumps({key: audit(trial)}, indent=2))

