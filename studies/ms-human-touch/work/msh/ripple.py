"""Rate-constrained muscle control during the complete roll handoff."""

import mujoco as mj
import numpy as np
from alternate import ARM, DT_CONTROL
from alternate import run as simulate
from balance import Balance
from balance_projection import excite, motors, sel
from ripple_projection import adjust
from silk import DIR as PREVIOUS
from silk_release import Opening

DIR = PREVIOUS.parent / "ripple"
DIR.mkdir(exist_ok=True)


def step_activation(a, u, dt):
    k = 0.5 + 1.5 * a
    return a + (u - a) * dt / np.where(u > a, 0.01 * k, 0.04 / k)


def schedule(t, dt):
    """Native excitation change bound and soft penalty for this tabletop task.

    These windows are fitted to this approach and return path. The load
    switches in Alternate still wait for tactile and vertical support.
    """
    if t < 1.472:
        return 240.0 * dt, 4.0
    if t < 1.60:
        return 420.0 * dt, 1.0
    if t < 4.59:
        return 490.0 * dt, 12.0
    if t < 5.08:
        return min(0.235, 940.0 * dt), 8.0
    if t < 11.85:
        return 370.0 * dt, 17.0
    if t < 13.128:
        return 370.0 * dt, 5.0
    if t < 13.14:
        return 270.0 * dt, 10.0
    if t < 13.78:
        return 270.0 * dt, 36.0
    if t < 14.18:
        return min(0.135, 540.0 * dt), 36.0
    if t < 14.57:
        # Preserve enough one-step activation authority to separate the pads.
        # The normalized step stays capped even on the faster clock.
        return min(0.18, 0.135 * 0.0005 / dt), 36.0
    if t < 16.20:
        # Avoid repeated clipping while the unloaded wrist retracts.
        return min(350.0 * 0.0005, 680.0 * dt), 36.0
    return 100.0 * dt, 85.0


def verify_commands(ctrl, hz):
    """Check every real command against its tick's bound, including startup."""
    values = ctrl[:, motors]
    peak = np.max(
        np.abs(np.diff(values, axis=0, prepend=np.zeros((1, len(motors))))), axis=1
    )
    bound = np.array([schedule(i / hz, 1.0 / hz)[0] for i in range(len(values))])
    if (
        not np.isfinite(peak).all()
        or np.any(peak > bound + 1.0e-6)
        or np.max(peak) > 0.25
    ):
        raise ValueError("Muscle excitation outside the declared slew envelope")
    return {
        "steps": len(values),
        "channels": len(motors),
        "max_excess": float(max(0.0, (peak - bound).max())),
        "maximum_limit": float(bound.max()),
    }


class Ripple(Balance):
    """Two tactile feedback loops and a native-rate contact allocator."""

    reachbias = 0.014
    steady = 2.20
    off = 1.31
    off_when = 1.165
    slide = 1.145
    clear_after = 0.22
    lead = 1.045
    support_reg = 0.0
    force_end = 1.60
    taper = False
    peel_start = 1.355
    peel_span = 0.32
    ring = 0.0025
    on = 0.95

    def joints(self, t):
        if not (1.472 < t < 1.86):
            return super().joints(t)
        from muscle import smooth

        # Small vertical preshape bias, in mm. No object constraint.
        return self.path(
            self.height(t)
            + self.reachbias
            * 1e-3
            * smooth((t - 1.472) / 0.06)
            * smooth((1.86 - t) / 0.22)
        )

    def weight(self, h, f, u, goal):
        from muscle import smooth

        if not self.taper:
            return goal
        fraction = 0.001 + 0.999 * (
            1.0 - smooth((u - self.peel_start + self.peel_span) / self.peel_span)
        )
        return min(goal, self.load[h, f] * fraction)

    def __getstate__(self):
        return {k: v for k, v in vars(self).items() if k != "aux"}

    def steer(self, m, d, t, roll):
        dt = m.opt.timestep
        k = round(t / dt)
        stride = round(DT_CONTROL / dt)
        if not hasattr(self, "recent"):
            self.command = d.ctrl.copy()
            self.recent = np.zeros(len(motors))
            self.arm = np.zeros(len(sel))
        if k % stride == 0:
            self.command[:] = d.ctrl
        swap = self.timers[2]
        if swap > 0:
            if not hasattr(self, "opening_stage"):
                self.opening_stage = Opening(self)
                self.opening_stage.start = swap + self.lead
                self.adapt_torque = self.opening_stage.torque
                self.cycle = self.opening_stage.cycle
            self.pressure_scale = self.ring if t - swap >= self.on - 1e-10 else 0.004
        elif t >= 12.48:
            self.force_reg = 0.018
        delta, self.slew = schedule(t, dt)
        if 4.59 <= t < 5.08:
            self.taper = True
            self.support_reg = 0.003
            self.force_reg = round(0.005 + 32 * dt, 6)
        elif 5.08 <= t < 11.85:
            self.force_reg = 0.035
        self.lo = np.maximum(0.0, self.recent - delta)
        self.hi = np.minimum(0.89, self.recent + delta)
        d.ctrl[:] = self.command
        d.ctrl[motors] = np.clip(self.command[motors], self.lo, self.hi)
        if t < 1.22:
            self.recent[:] = d.ctrl[motors]
            return
        old = d.act[motors]
        kact = 0.5 + 1.5 * old
        self.rate = np.where(self.recent > old, 0.01 * kact, 0.04 / kact) / dt
        self.pref_act = old + (self.recent - old) / self.rate
        self.low_act = step_activation(old, self.lo, dt)
        self.high_act = step_activation(old, self.hi, dt)
        if t > 1.94:
            self.act_scale = 0.00011 if t < 4.2 else self.after
        self.fac = self.liftcone if 1.905 < t < 3.06 else 0.965
        if (self.shift and self.shift + 0.87 < t < 11.89) or (
            swap > 0 and t > swap + 0.77
        ):
            self.fac = 0.926
        if self.fail > 1:
            raise ValueError(("no solution", t))
        if not hasattr(self, "aux"):
            self.aux = mj.MjData(m)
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
        if np.max(abs(d.ctrl[motors] - self.recent)) > delta + 1e-6:
            raise ValueError(("slew", t))
        self.recent[:] = d.ctrl[motors]


def run(hz=2000, *, p=None, stop=22.5, verbose=False):
    if p is None:
        with np.load(PREVIOUS / "grasp.npz") as f:
            p = dict(f)
    return simulate(hz, p=p, stop=stop, verbose=verbose, controller=Ripple)
