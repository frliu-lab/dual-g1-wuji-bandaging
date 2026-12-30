"""One-step friction-cone allocation for the MS-Human-700 tabletop task.

The decision variables are changes to 18 arm torques and 76 reachable
next-step muscle activations. The simulation alone computes actual
contact forces. No control, impulse or constraint is attached to the roll.
"""

import clarabel
import daqp
import mujoco as mj
import numpy as np
from lift_plan import CENTER
from muscle import smooth
from scipy.sparse import csc_matrix
from soft_reflex import sel

weights = np.tile([0.55, 0.4, 0.55, 0.8, 0.48, 0.18, 0.12, 0.12, 0.12], 2)
motors = np.r_[43:81, 124:162]


def muscle_bounds(m, d, act, cap=0.89):
    a = act[motors]
    k = 0.5 + 1.5 * a
    # MuJoCo muscle activation times
    return a - a * (k * m.opt.timestep / 0.04), a + (cap - a) * (
        m.opt.timestep / 0.01
    ) / k


def torque_sys(m, d, ct, prev):
    """Linear response for a fixed next pose with the current active contacts.

    D = J M^-1 J.T + R, K = a_ref - J a_free. First column is the nominal
    offset, others are the input derivatives. Include all equality constraints.
    """
    jac = np.empty((d.nefc, m.nv))
    mj.mju_sparse2dense(jac, d.efc_J, d.efc_J_rownnz, d.efc_J_rowadr, d.efc_J_colind)
    H = np.empty_like(jac)
    mj.mj_solveM(m, d, H, jac)
    D = jac @ H.T + np.diag(d.efc_R)
    a = np.array(
        [
            mj.mju_muscleGain(d.actuator_length[i], d.actuator_velocity[i], *p)
            for i, p in zip(ct.motor, ct.gpar)
        ]
    )
    mj.mju_sparse2dense(
        ct.alloc, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind
    )
    B = H @ ct.alloc[motors].T * a
    r = np.maximum(
        0.0001,
        ct.act_scale
        * m.opt.timestep
        * 2.0e3
        / (np.linalg.norm(ct.alloc[motors], axis=1) * abs(a) + 0.01),
    )
    r = np.minimum(r, 0.02)
    w = weights * ct.torque_scale
    K = np.column_stack([d.efc_aref - jac @ d.qacc_smooth, -H[:, sel] * w, -B * r])
    low, high = muscle_bounds(m, d, prev)
    b = d.act[motors]
    F = np.vstack((np.eye(m.nv)[sel] * w[:, None], ct.alloc[motors] * (a * r)[:, None]))
    G = np.empty_like(F)
    mj.mj_solveM(m, d, G, F)
    X = np.column_stack([d.qacc_smooth, G.T])
    return D, K, w, r, (low - b) / r, (high - b) / r, H, X


def proj(m, d, mat, ops, ct, drop=()):
    """Require sticking at loaded contacts and a separating acceleration at the others."""
    D, K, w, r, low, high, H, X = mat
    scaled = np.zeros_like(K)
    if drop:
        take = np.ones(d.nefc, dtype=bool)
        for j in drop:
            i = ops[j].efc_address
            take[i : i + ops[j].dim] = False
        scaled[take] = np.linalg.solve(D[take][:, take], K[take])
        scaled[~take] = D[~take] @ scaled - K[~take]
    else:
        scaled = np.linalg.solve(D, K)
    if drop:
        motion = X + H[take].T @ scaled[take]
    else:
        motion = X + H.T @ scaled
    cs = []
    rows = []
    for j, c in enumerate(ops):
        i = c.efc_address
        tr = scaled[i : i + c.dim].copy()
        if j in drop:
            tr[1:] *= c.friction[: c.dim - 1, None]
        else:
            tr[1:] /= c.friction[: c.dim - 1, None]
        tr[0] *= ct.fac
        tr[0, 0] -= (
            ct.reserve
            if j not in drop
            else (ct.release_clear if d.time > ct.reg_after else ct.clear)
        )
        cs.append(clarabel.SecondOrderConeT(c.dim))
        rows.append(tr)
    Z = np.vstack(rows)
    A = -Z[:, 1:]
    b = Z[:, 0]
    # Keep thumb MCP below the EPL muscle routing discontinuity.
    thumb = np.array([22, 64])
    boundv = ct.omega * (0.3875 - d.qpos[thumb])
    ceiling = ct.speed * (boundv - d.qvel[thumb])
    extra = np.zeros((2, A.shape[1]))
    extra[:, : motion.shape[1] - 1] = motion[thumb, 1:]
    A = np.vstack([A, extra])
    b = np.r_[b, ceiling - motion[thumb, 0]]
    cs.append(clarabel.NonnegativeConeT(2))
    n = A.shape[1]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_iter = 28
    bound = np.eye(n)[: len(w) + len(r)]
    limit = np.full(len(w), ct.bound)
    A = np.vstack([A, bound, -bound])
    b = np.r_[b, limit, np.maximum(0.0, high), limit, np.maximum(0.0, -low)]
    cs.append(clarabel.NonnegativeConeT(2 * len(limit) + len(high) * 2))
    P = np.eye(n)
    q = np.zeros(n)
    if ct.cost:
        # Keep the donor free to open once it has transferred the load.
        if ct.shift and ct.shift + ct.free < d.time < ct.end_free:
            motion[42:84, 1:] = 0.0
        if ct.timers[2] > 0 and d.time > ct.timers[2] + ct.clear_r:
            motion[:42, 1:] = 0.0
        loss = motion[:84, 1:] / ct.cost
        k = loss.shape[1]
        P[:k, :k] += loss.T @ loss
        q[:k] += loss.T @ ((motion[:84, 0] + ct.damp * d.qvel[:84]) / ct.cost)
    if d.time > ct.reg_after:
        js = []
        goals = []
        for j, c in enumerate(ops):
            if j in drop:
                continue
            if not hasattr(ct, "slots"):
                ct.slots = {int(v): x for x, v in np.ndenumerate(ct.targets)}
            slot = ct.slots.get(c.geom[0], ct.slots.get(c.geom[1]))
            if slot is None:
                continue
            h, f = slot
            js.append(c.efc_address)
            goal = ct.des[h, f]
            if h == 0 and ct.timers[2] > 0:
                u = d.time - ct.timers[2]
                goal = min(
                    goal, ct.load[0, f] * max(0.004, 1.0 - smooth(u / ct.rolloff))
                )
            goals.append(max(0.0, goal))
        if js:
            D0 = scaled[js, 1:] / ct.force_reg
            P += D0.T @ D0
            q += D0.T @ ((scaled[js, 0] - goals) / ct.force_reg)
    ret = ct.timers[0]
    swap = ct.timers[2]
    if ret > 0 and d.time >= ret + ct.load_on and (swap < 0 or d.time < swap + ct.off):
        # Track support from raw contact wrenches as the returning hand loads.
        if not hasattr(ct, "roll_id"):
            ct.roll_id = m.geom("bandage").id
        nz = np.zeros((2, n + 1))
        for j, c in enumerate(ops):
            if j in drop:
                continue
            ga, gb = c.geom
            if ga != ct.roll_id and gb != ct.roll_id:
                continue
            slot = ct.slots.get(ga, ct.slots.get(gb))
            if slot is None:
                continue
            i = c.efc_address
            nz[slot[0]] += (1 if gb == ct.roll_id else -1) * (
                c.frame[2::3] @ scaled[i : i + 3]
            )
        if not hasattr(ct, "received"):
            ct.received = float(np.clip(ct.fz[1], 0.0, 0.54))
        target = 0.53955 + (ct.received - 0.53955) * (
            1.0 - smooth((d.time - ret - ct.load_on) / ct.load_rise)
        )
        if swap > 0:
            target += 0.53955 * smooth((d.time - swap) / ct.load_span)
        nz[:, 0] -= [1.0791 - target, target]
        nz *= (
            1.0 if swap < 0 else 1.0 - smooth((d.time - swap - ct.off + 0.12) / 0.12)
        ) / ct.fz_reg
        P += nz[:, 1:].T @ nz[:, 1:]
        q += nz[:, 1:].T @ nz[:, 0]
    # Successive tangent planes give a small QP. Check the original
    # cones after every solve, falling back to an SOCP if necessary.
    # A moving free body must not creep away from the palm as the
    # supporting wrist holds position. Add soft linear and angular damping
    # through contact responses. Do not prescribe pose or velocity.
    if swap > 0 and d.time >= swap + ct.steady:
        r0 = d.qpos[-7:-4] - CENTER - np.array([0.0, 0.0, 0.082])
        change = np.r_[r0 * ct.kp_roll, np.zeros(3)]
        drag = np.array([1.0, 1.0, 1.0, 0.04, 0.04, 0.04]) / ct.anchor
        align = motion[-6:, 1:] * drag[:, None]
        P += align.T @ align
        q += align.T @ ((motion[-6:, 0] + ct.kd_roll * d.qvel[-6:] + change) * drag)
    if ct.fast:
        L = len(Z)
        if all(c.dim == 6 for c in ops):
            z = Z.reshape(-1, 6, n + 1)
        else:
            z = np.zeros((len(ops), 6, n + 1))
            for j, c in enumerate(ops):
                z[j, : c.dim] = rows[j]
        x = np.zeros(n + 1)
        x[0] = 1.0
        box = np.column_stack([b[L : L + 2], -A[L : L + 2]])
        upper = b[L + 2 : L + 2 + n]
        lower = -b[L + 2 + n :]
        for k0 in range(14):
            v = z @ x
            vn = np.linalg.norm(v[:, 1:], axis=1)
            test = v[:, 0] - vn
            bad = test < -ct.tol * np.maximum(v[:, 0] + 0.0001, 0.0002)
            if k0 and not bad.any():
                return x[1 : len(w) + 1] * w, x[len(w) + 1 :] * r, np.linalg.norm(x)
            gr = z[bad, 0] - np.einsum(
                "ij,ijk->ik", v[bad, 1:] / (vn[bad, None] + 1.0e-16), z[bad, 1:]
            )
            box = np.vstack([box, gr])
            tmp, _, flag, _ = daqp.solve(
                P,
                q,
                -box[:, 1:].copy(),
                np.r_[upper, box[:, 0]],
                np.r_[lower, np.full(len(box), -1.0e25)],
                iter_limit=160,
                primal_tol=1.0e-8,
            )
            if flag != 1:
                break
            x[1:] = tmp
    solver = clarabel.DefaultSolver(csc_matrix(P), q, csc_matrix(A), b, cs, settings)
    sol = solver.solve()
    if str(sol.status) in ("Solved", "AlmostSolved"):
        x = np.array(sol.x[: len(w)])
        a = np.array(sol.x[len(w) : len(w) + len(r)])
        return x * w, a * r, np.linalg.norm(sol.x)
    return None


def adjust(m, d, ct, prev):
    """Try release, static contact, then separation of the weakest at-risk pad."""
    ops = [c for c in d.contact if c.efc_address >= 0]
    if not ops:
        return
    # Retain the single-hand reserve until the other hand actually loads.
    if 11.89 <= d.time <= 12.38 and not any(
        d.efc_force[c.efc_address] > 0
        and (c.geom[0] in ct.targets[1] or c.geom[1] in ct.targets[1])
        for c in ops
    ):
        ct.fac = ct.receive_cap
    active = []
    drop = []
    peak = 0.0
    for j, c in enumerate(ops):
        w = d.efc_force[c.efc_address : c.efc_address + c.dim]
        if w[0] < 1.0e-11:
            drop.append(j)
        else:
            ratio = np.linalg.norm(w[1:] / c.friction[: c.dim - 1]) / w[0]
            peak = max(peak, ratio)
            if ratio >= ct.fac:
                active.append(j)
    who = ct.timers[2]
    if who > 0:
        ct.drop_after = ct.off_when - 0.065
        ct.when = ct.off_when
        ct.release_clear = ct.clear_after
        ct.force_reg = ct.after_reg if d.time > who + ct.off else ct.donor_reg
    donor = 0 if who > 0 else 1
    transfer = who if donor == 0 else ct.shift
    if transfer is None or d.time < transfer + ct.drop_after or d.time > transfer + 2.9:
        transfer = None
    switch = []
    if transfer:
        for j, c in enumerate(ops):
            if j in drop or not any(g in ct.targets[donor] for g in c.geom):
                continue
            force = d.efc_force[c.efc_address]
            if force < ct.trigger or d.time > transfer + ct.when:
                switch.append(j)
    if peak < ct.fac and not switch:
        return
    mat = torque_sys(m, d, ct, prev)
    if switch:
        res = proj(m, d, mat, ops, ct, drop + switch)
        if res is not None and (res[2] < ct.effort or d.time > transfer + ct.when):
            return res
    res = proj(m, d, mat, ops, ct, drop)
    if res is None:
        weak = sorted(active, key=lambda j: d.efc_force[ops[j].efc_address])[:3]
        for nxt in ([j] for j in weak):
            res = proj(m, d, mat, ops, ct, drop + nxt)
            if res is not None:
                return res
        if drop:
            res = proj(m, d, mat, ops, ct, [])
            if res is not None:
                return res
        ct.fail += 1
    return res


def excite(m, old, a):
    """Invert MuJoCo's piecewise muscle ODE at this actual step length."""
    k = 0.5 + 1.5 * old
    return np.clip(
        old + (a - old) * np.where(a > old, 0.01 * k, 0.04 / k) / m.opt.timestep,
        0.0,
        0.89,
    )
