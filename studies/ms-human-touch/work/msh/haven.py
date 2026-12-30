"""Smooth the returning hand and distribute effort across motor channels."""

import mujoco as mj
import numpy as np
from alternate import ARM, DT_CONTROL
from alternate import run as simulate
from balance_projection import excite, motors, sel
from haven_projection import adjust
from muscle import smooth
from ripple import DIR as PREVIOUS
from ripple import (
    Ripple,
    schedule,
    step_activation,
)
from ripple import verify_commands as prior_commands
from silk_release import Opening

DIR = PREVIOUS.parent / "haven"
DIR.mkdir(exist_ok=True)


def bounds(t, dt):
    delta, slew = schedule(t, dt)
    if 12.48 <= t < 13.128:
        slew = 14.0 if dt == 0.0005 else 30.0
    if dt == 0.0005 and t >= 15.61:
        delta, slew = min(delta, 100.0 * dt), 85.0
    if dt == 0.00025 and t >= 16.58:
        # Smooth transition to the final single-hand hold penalty.
        slew += (33.0 - 85.0) * smooth((t - 16.58) / 0.40)
    return delta, slew


def verify_commands(ctrl, hz):
    stats = prior_commands(ctrl, hz)
    u = ctrl[:, motors]
    peak = np.abs(np.diff(u, axis=0, prepend=np.zeros((1, len(motors))))).max(axis=1)
    bound = np.array([bounds(i / hz, 1.0 / hz)[0] for i in range(len(u))])
    excess = max(0.0, float(np.max(peak - bound)))
    if excess > 1.0e-6:
        raise ValueError("Exceeded Haven excitation slew envelope")
    stats.update(max_excess=excess, maximum_limit=float(bound.max()))
    return stats


class Haven(Ripple):
    """Use Ripple up to the returning hand, then retune the contact allocation."""

    build_ramp = 0.0

    def steer(self, m, d, t, roll):
        if t < 11.76:
            return super().steer(m, d, t, roll)
        dt = m.opt.timestep
        k = round(t / dt)
        stride = round(DT_CONTROL / dt)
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
        # Penalize excitation changes more once the returning hand is loaded.
        delta, self.slew = bounds(t, dt)
        if dt == 0.0005 and t >= 14.57 and swap > 0:
            # On the coarser clock, phase in roll damping earlier. The longer
            # torque blend keeps the released digits compliant during retraction.
            # The neutral-pose reference still reaches its target in 550 ms.
            self.steady = 1.43
            # Strengthen the position cost gradually over 650 ms to limit a
            # sustained offset between the roll and the tabletop target.
            self.anchor = 0.045 + (0.021 - 0.045) * smooth((t - 14.57) / 0.65)
            self.kp_roll = 192.0
            self.build_ramp = 0.08
            self.opening_stage.duration = 24.0
        self.lo = np.maximum(0.0, self.recent - delta)
        self.hi = np.minimum(0.89, self.recent + delta)
        d.ctrl[:] = self.command
        d.ctrl[motors] = np.clip(self.command[motors], self.lo, self.hi)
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
        if np.any(abs(d.ctrl[motors] - self.recent) > delta + 1.0e-6):
            raise ValueError(("slew", t))
        self.recent[:] = d.ctrl[motors]


def run(hz=2000, *, p=None, stop=22.5, verbose=False):
    if hz not in (2000, 4000):
        raise ValueError("Only 2000 and 4000 Hz are calibrated")
    if p is None:
        with np.load(PREVIOUS / "grasp.npz") as f:
            p = dict(f)
    return simulate(hz, p=p, stop=stop, verbose=verbose, controller=Haven)
