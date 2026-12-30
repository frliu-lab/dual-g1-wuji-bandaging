"""Check the two sets of finger capsules even across excluded collision pairs.

Compute segment distance independently for every pair of distinct digits and
every native step. Cross-check each minimum with MuJoCo's narrow phase.
"""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import mujoco as mj
import numpy as np


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def segment_gap(a, u, b, v):
    """Distance between finite segments a+[0,1]u and b+[0,1]v."""
    r = a - b
    uu, vv, uv = dot(u, u), dot(v, v), dot(u, v)
    ur, vr = dot(u, r), dot(v, r)

    def sq(x, d, t):
        w = x + d * np.clip(t, 0, 1)[..., None]
        return dot(w, w)

    best = np.minimum(sq(r, -v, vr / vv), sq(r + u, -v, (vr + uv) / vv))
    best = np.minimum(best, sq(r, u, -ur / uu))
    best = np.minimum(best, sq(r - v, u, (uv - ur) / uu))
    det = uu * vv - uv * uv
    denom = np.where(det > 1e-14 * uu * vv, det, np.inf)
    s = (uv * vr - vv * ur) / denom
    t = (uu * vr - uv * ur) / denom
    inside = (s > 0) & (s < 1) & (t > 0) & (t < 1)
    delta = r + s[..., None] * u - t[..., None] * v
    return np.sqrt(np.where(inside, np.minimum(best, dot(delta, delta)), best))


def scan(pair):
    from alternate import scene
    from vale import DIR
    from vale_skin import aligned_scene, check_model

    hz, path, expected = pair
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != expected:
            raise ValueError("Trace mismatch")
    with np.load(path) as z:
        q = z["q"]
    with np.load(DIR / "grasp.npz") as z:
        plain = scene(hz, dict(z))[0]
        m, d, digits, _ = aligned_scene(hz, dict(z))
        check_model(plain, m)
    ids = digits.flatten()
    if len(ids) != 30 or not np.all(m.geom_type[ids] == mj.mjtGeom.mjGEOM_CAPSULE):
        raise ValueError("Expected three capsules per digit")
    bodies = m.geom_bodyid[ids]
    local = m.geom_pos[ids]
    radius = m.geom_size[ids, 0]
    half = np.empty((len(ids), 3))
    for i, geom in enumerate(ids):
        mj.mju_rotVecQuat(
            half[i], np.array([0.0, 0.0, m.geom_size[geom, 1]]), m.geom_quat[geom]
        )
    starts = np.empty((len(q), len(ids), 3))
    edges = np.empty_like(starts)
    for k, row in enumerate(q):
        d.qpos[:] = row
        mj.mj_kinematics(m, d)
        rotation = d.xmat[bodies].reshape(-1, 3, 3)
        starts[k] = d.xpos[bodies] + np.einsum("nij,nj->ni", rotation, local - half)
        edges[k] = 2 * np.einsum("nij,nj->ni", rotation, half)
    i, j = np.triu_indices(len(ids), 1)
    distinct = (i // 3) != (j // 3)
    out = {"hz": hz, "steps": len(q), "trace_sha256": digest}
    for label, mask in (
        ("right", j < 15),
        ("left", i >= 15),
        ("between", (i < 15) & (j >= 15)),
    ):
        x, y = i[mask & distinct], j[mask & distinct]
        closest = (np.inf, None, None)
        upper = radius + np.linalg.norm(half, axis=1)
        for k in range(0, len(q), 512):
            start = starts[k : k + 512]
            edge = edges[k : k + 512]
            center = start + edge * 0.5
            # Bounding spheres allow only pairs that cannot improve the
            # measured minimum to be skipped.
            diff = center[:, x] - center[:, y]
            limit = upper[x] + upper[y] + max(0.0, closest[0])
            t, h = np.nonzero(dot(diff, diff) <= limit**2)
            if len(t) == 0:
                continue
            a, b = x[h], y[h]
            gap = (
                segment_gap(start[t, a], edge[t, a], start[t, b], edge[t, b])
                - radius[a]
                - radius[b]
            )
            best = int(gap.argmin())
            closest = min(closest, (float(gap[best]), k + int(t[best]), int(h[best])))
        dist, tick, h = closest
        ga, gb = ids[x[h]], ids[y[h]]
        d.qpos[:] = q[tick]
        mj.mj_fwdPosition(m, d)
        check = mj.mj_geomDistance(m, d, ga, gb, 1.0, None)
        if abs(check - dist) > 1e-8 or dist <= 0:
            raise ValueError((label, hz, dist, check, tick))
        out[label] = {
            "pairs": len(x),
            "step": tick,
            "time_s": tick / hz,
            "capsule_gap_mm": dist * 1e3,
            "mujoco_gap_mm": check * 1e3,
            "geom": [m.geom(ga).name, m.geom(gb).name],
        }
    # Raw source-model gaps at rest reveal the alignment problem.
    orig = mj.MjData(plain)
    orig.qpos[:] = q[0]
    mj.mj_fwdPosition(plain, orig)
    out["source_initial_gap_mm"] = {
        f"{prefix}{finger}-{finger + 1}": 1000
        * mj.mj_geomDistance(
            plain,
            orig,
            plain.geom(f"{prefix}{finger}proxph_skin_r").id,
            plain.geom(f"{prefix}{finger + 1}proxph_skin_r").id,
            1.0,
            None,
        )
        for prefix in ("", "L_")
        for finger in range(2, 5)
    }
    return out


def integrate(pair):
    from unittest.mock import patch

    import balance_integration
    from vale import DIR
    from vale_skin import aligned_scene

    hz, path, expected = pair
    with (
        patch.object(balance_integration, "DIR", DIR),
        patch.object(balance_integration, "scene", aligned_scene),
    ):
        result = balance_integration.replay(hz, path)
    if (
        result["trace_sha256"] != expected
        or result["resets"]
        or result["direct_hand_or_roll_torque"]
    ):
        raise ValueError("Invalid control replay")
    return result


def main():
    from vale import DIR

    manifest = json.loads((DIR / "verified_vale.json").read_text(encoding="utf-8"))
    cases = [
        (r["hz"], DIR / f"accepted_{r['hz']}.npz", r["events"]["trace_sha256"])
        for r in manifest["trials"]
    ]
    if manifest["failures"] or sorted(row[0] for row in cases) != [2000, 4000]:
        raise ValueError("Verified trials required")
    from vale_skin import SHIFT_MM

    with ProcessPoolExecutor(max_workers=4) as pool:
        replays = [pool.submit(integrate, case) for case in cases]
        result = list(pool.map(scan, cases))
        for row, replay in zip(result, replays, strict=True):
            row["control_replay"] = replay.result()
            row["local_x_shift_mm"] = SHIFT_MM
    (DIR / "vale_clearance.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
