"""Sharpa visual-mesh audit for 500 Hz fullbody NPZ trials.

Each distinct-finger and cross-hand pair is screened with its convex hull.
Ambiguous pairs are tested on the actual triangles with CGAL. For finger to
palm contacts, classify actual mesh vertices by majority of three directed
rays, then measure their nearest distance to the palm triangles. Confirm each
worst overlap using triangle intersections. This sampled depth is not a mesh
translation distance. Articulated root joints are reported separately.
"""
from pathlib import Path
import json
import numpy as np
import mujoco as mj
import igl
from igl.copyleft import cgal
from embreex.rtcore_scene import EmbreeScene
from embreex.mesh_construction import TriangleMesh


class Palm:
    def __init__(self, vertices, faces):
        self.v, self.f = vertices, faces
        self.lo, self.hi = vertices.min(0), vertices.max(0)
        self.scene = EmbreeScene()
        self.mesh = TriangleMesh(scene=self.scene,
                                 vertices=np.array(vertices * 1000., dtype=np.float32),
                                 indices=faces.astype(np.int32))
        self.tree = igl.AABB()
        self.tree.init(vertices, faces)
        self.normals = np.cross(vertices[faces[:, 1]]-vertices[faces[:, 0]],
                                vertices[faces[:, 2]]-vertices[faces[:, 0]])
        self.directions = np.array([[.617, .842, .215], [-.511, .676, .769],
                                    [.231, -.661, .659]], np.float32)

    def depth(self, samples):
        x = samples[np.all((samples > self.lo) & (samples < self.hi), axis=1)]
        if not len(x):
            return 0.
        orig = np.ascontiguousarray(1000.*x, dtype=np.float32)
        votes = np.zeros(len(x), np.uint8)
        for u in self.directions:
            hit = self.scene.run(orig, np.tile(u, (len(orig), 1)))
            votes += (hit >= 0) & ((self.normals[hit] @ u) > 0)
        if not np.any(votes >= 2):
            return 0.
        dist2 = self.tree.squared_distance(self.v, self.f, x[votes >= 2])[0]
        return float(1000.*np.sqrt(dist2.max()))


def _mesh(m, g):
    meshi = m.geom_dataid[g]
    a, b = m.mesh_vertadr[meshi], m.mesh_faceadr[meshi]
    return (m.mesh_vert[a:a+m.mesh_vertnum[meshi]].astype(float),
            m.mesh_face[b:b+m.mesh_facenum[meshi]].astype(np.int64))


def _spans(mask, index):
    spans = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    return [[int(index[a]), int(index[b-1])] for a, b in spans]


def audit(z, stride=20, m=None, *, include_endpoint=False):
    """Report visible mesh checks for each rendered frame, or a denser stride."""
    if m is None:
        from bare import m
    if isinstance(z, (str, Path)):
        with np.load(z, allow_pickle=False) as archive:
            return audit({'body_q': archive['body_q']}, stride=stride, m=m, include_endpoint=include_endpoint)
    q = np.asarray(z['body_q'])
    if q.ndim != 2 or q.shape[1] != m.nq or len(q) < 2 or not np.isfinite(q).all():
        raise ValueError('Expected a finite 500 Hz body_q array')
    ix = np.arange(0, len(q) if include_endpoint else len(q)-1, stride, dtype=int)
    frames = ix // 20
    ids, names, digit, side = [], [], [], []
    for g in np.flatnonzero((m.geom_group == 1) &
                             (m.geom_type == mj.mjtGeom.mjGEOM_MESH)):
        name = m.body(m.geom_bodyid[g]).name
        fields = name.split('_')
        if len(fields) < 3 or fields[0] not in ('left', 'right') or fields[1] not in (
                'thumb', 'index', 'middle', 'ring', 'pinky', 'hand'):
            continue
        ids.append(g)
        names.append(name + ('_pad' if 'elastomer' in m.mesh(m.geom_dataid[g]).name else ''))
        side.append(fields[0])
        digit.append(fields[1])
    if len(ids) != 56:
        raise ValueError('Expected 28 visual meshes per Sharpa hand')
    raw = [_mesh(m, g) for g in ids]
    palms = {i: Palm(*raw[i]) for i in range(len(ids)) if digit[i] == 'hand'}
    pairs, groups = [], []
    for i in range(len(ids)):
        for j in range(i):
            if side[i] != side[j]:
                group = 'opposite'
            elif digit[i] == digit[j]:
                continue
            elif j in palms or i in palms:
                finger, palm = (i, j) if j in palms else (j, i)
                root = m.body_parentid[m.geom_bodyid[ids[finger]]] == m.geom_bodyid[ids[palm]]
                pairs.append((finger, palm))
                groups.append('root_hinge' if root else 'finger_palm')
                continue
            else:
                group = 'interdigit'
            pairs.append((i, j))
            groups.append(group)
    pairs = np.array(pairs)
    groups = np.array(groups)
    g1, g2 = np.asarray(ids)[pairs].T
    cutoff = .004
    limit = m.geom_rbound[g1] + m.geom_rbound[g2] + cutoff
    hull = np.full((len(ix), len(pairs)), cutoff)
    d = mj.MjData(m)
    p = np.empty((len(ix), len(ids), 3))
    R = np.empty((len(ix), len(ids), 3, 3))
    for t, idx in enumerate(ix):
        d.qpos[:] = q[idx]
        mj.mj_fwdPosition(m, d)
        p[t] = d.geom_xpos[ids]
        R[t] = d.geom_xmat[ids].reshape(-1, 3, 3)
        mask = np.linalg.norm(d.geom_xpos[g1]-d.geom_xpos[g2], axis=1) <= limit
        for k in np.flatnonzero(mask):
            hull[t, k] = mj.mj_geomDistance(m, d, g1[k], g2[k], cutoff, None)

    def local(t, i, j):
        return raw[i][0] @ (R[t, i].T @ R[t, j]) + (p[t, i]-p[t, j]) @ R[t, j]

    def hits(t, i, j):
        a = local(t, i, j)
        b, faces = raw[j]
        return len(cgal.intersect_other(a, raw[i][1], b, faces, True, False)[0])

    info = dict(frames=len(ix), stride_500hz=int(stride), visual_meshes=len(ids),
                hull_distance_cap_mm=cutoff*1000., pairs_per_frame=len(pairs))
    for group in ('opposite', 'interdigit'):
        subset = np.flatnonzero(groups == group)
        dist = hull[:, subset]
        t, b = np.unravel_index(dist.argmin(), dist.shape)
        i, j = pairs[subset[b]]
        clips = []
        for a, c in zip(*np.where(dist <= 1.e-6)):
            u, v = pairs[subset[c]]
            n = hits(a, u, v)
            if n:
                clips.append([int(frames[a]), names[u], names[v], int(n)])
        info[group] = dict(min_hull_mm=float(1000.*dist[t, b]),
                           closest_pair=[names[i], names[j]], frame=int(frames[t]), elapsed_s=float(ix[t]/500),
                           frames_intersecting=len({r[0] for r in clips}),
                           triangle_crossing_examples=clips[:8])
    for group in ('finger_palm', 'root_hinge'):
        records = {}
        peak = np.zeros(len(ix))
        for k in np.flatnonzero(groups == group):
            i, j = pairs[k]
            depth = np.zeros(len(ix))
            for t in np.flatnonzero(hull[:, k] <= 1.e-6):
                depth[t] = palms[j].depth(local(t, i, j))
            if depth.max() < 1.e-4:
                continue
            peak = np.maximum(peak, depth)
            t = int(depth.argmax())
            records[names[i]] = dict(peak_mm=float(depth[t]), frame=int(frames[t]),
                elapsed_s=float(ix[t]/500), peak_triangle_crossings=hits(t, i, j),
                frames_over_0p1mm=int(np.sum(depth > .1)),
                frames_over_1mm=int(np.sum(depth > 1.)),
                frame_spans_over_1mm=_spans(depth > 1., frames))
        info[group] = dict(peak_mm=float(peak.max()), frames_over_1mm=int(np.sum(peak > 1.)),
                           by_mesh=records)
    return info


if __name__ == '__main__':
    import sys
    print(json.dumps(audit(sys.argv[1]), indent=2))

