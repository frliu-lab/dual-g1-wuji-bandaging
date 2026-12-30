"""Release after a supported regrasp, with activation-slew regularization.

This stage shares the free dynamics, activation bounds and contact
linearization with Balance. Solve for arm torques and feasible activations
before integration. Only commands are returned to the live model.
"""

import clarabel
import daqp
import mujoco as mj
import numpy as np
from alternate import ARM, DT_CONTROL
from balance_projection import excite, motors, sel, torque_sys
from lift_plan import CENTER
from muscle import smooth
from scipy.sparse import csc_matrix

SLEW = 36.0
PRESSURE_SCALE = 0.004
FADE_START = 1.05
FADE_DURATION = 0.32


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
    # Local muscle dynamics map activation changes to excitation changes.
    # Penalize distance to next activation if the last command were held.
    # Resolve the exact piecewise inverse after each QP, so physical bounds
    # still hold when recruitment changes to deactivation or vice versa.
    if SLEW > 0.0:
        a0 = len(w)
        inv = SLEW * r * ct.rate
        P[np.arange(a0, n), np.arange(a0, n)] += inv * inv
        q[a0:] += inv * (SLEW * ct.rate * (d.act[motors] - ct.pref_act))
    if ct.cost:
        # Keep the donor free to open once it has transferred the load.
        if ct.timers[2] > 0:
            fade = 1.0 - smooth((d.time - ct.timers[2] - FADE_START) / FADE_DURATION)
            motion[:42, 1:] *= fade
            motion[:42, 0] = (
                fade * motion[:42, 0] - (1.0 - fade) * ct.damp * d.qvel[:42]
            )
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
        # Track the falling pressure target more closely after the vertical
        # transfer ramp. Use the actual input tick, not the predicted next tick.
        ct.force_reg = ct.after_reg if d.time > who + ct.off else ct.pressure_scale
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


class Opening:
    """Blend from the observed posture to relaxed hand targets after load-off.

    The tactile controller still supplies the nominal demand and computes all
    activation targets. This changes its reference torque, never the hand state.
    """

    duration = 1.6

    def __init__(self, control):
        self.control = control
        self.nominal = control.adapt_torque
        self.update = control.cycle
        self.start = control.timers[2] + control.off_when
        self.rest = None

    def torque(self, m, d, t, h, qs, tau):
        self.nominal(m, d, t, h, qs, tau)
        if h != 0 or t <= self.start:
            return
        if self.rest is None:
            self.rest = d.qpos[qs].copy()
        elapsed = t - self.control.timers[2] - self.control.off_when
        blend = 0.94 * (1.0 - smooth(elapsed / self.duration))
        ref = self.rest + (self.control.finger[0, 0] - self.rest) * smooth(
            elapsed / 0.55
        )
        target = d.qfrc_bias[qs] - 0.09 * d.qvel[qs] + (ref - d.qpos[qs]) * 0.25
        tau[:] = tau * (1.0 - blend) + blend * target

    def cycle(self, m, d, t, obs):
        self.update(m, d, t, obs)
        elapsed = t - self.control.timers[2] - self.control.off_when
        if 0 < elapsed < self.duration:
            mix = 1.0 - (1.0 - smooth(elapsed / self.duration)) * 0.08
            right = slice(43, 81)
            d.ctrl[right] = d.ctrl[right] * mix + d.act[right] * (1.0 - mix)


def release(self, m, d, t):
    """Predict one tick ahead and penalize rapid excitation changes."""
    dt = m.opt.timestep
    if not hasattr(self, "recent"):
        self.recent = self.command[motors].copy()
        opening = Opening(self)
        self.adapt_torque = opening.torque
        self.cycle = opening.cycle
    old = d.act[motors]
    kact = 0.5 + 1.5 * old
    self.rate = np.where(self.recent > old, 0.01 * kact, 0.04 / kact) / dt
    self.pref_act = old + (self.recent - old) / self.rate
    self.pressure_scale = (
        0.0025 if t - self.timers[2] >= self.load_span + 0.05 - 1e-10 else PRESSURE_SCALE
    )
    self.act_scale = self.after
    self.fac = 0.926 if t > self.timers[2] + 0.77 else 0.965
    if self.fail > 1:
        raise ValueError(("No feasible contact allocation", t))
    k = round(t / dt)
    stride = round(DT_CONTROL / dt)
    if k % stride == 0:
        self.command[:] = d.ctrl
    d.ctrl[:] = self.command
    d.ctrl[motors] = self.recent + (self.command[motors] - self.recent)
    d.qfrc_applied[sel] += self.arm
    self.arm.fill(0.0)
    # Excitation affects activation one step later. Predict that step
    # in private data. Never write back a predicted pose, velocity or force.
    r = self.aux
    r.qpos[:] = d.qpos
    r.qvel[:] = d.qvel
    r.act[:] = d.act
    r.ctrl[:] = d.ctrl
    r.time = d.time
    r.qfrc_applied[:] = d.qfrc_applied
    r.qacc_warmstart[:] = d.qacc_warmstart
    mj.mj_step(m, r)
    tn = (k + 1) * dt
    qb = self.joints(tn)
    qa = self.joints(t)
    if (k + 1) % stride == 0:
        mj.mj_forward(m, r)
    r.qfrc_applied[ARM] = (
        r.qfrc_bias[ARM]
        + np.tile([6000.0] * 16 + [1500.0] * 4, 2) * (qb - r.qpos[ARM])
        + m.dof_damping[ARM] * (qb - qa) / dt
    )
    mj.mj_forward(m, r)
    res = adjust(m, r, self, d.act)
    if res is not None:
        arm, da, _ = res
        self.arm[:] = arm
        d.ctrl[motors] = excite(m, d.act[motors], r.act[motors] + da)

    self.recent = d.ctrl[motors].copy()
