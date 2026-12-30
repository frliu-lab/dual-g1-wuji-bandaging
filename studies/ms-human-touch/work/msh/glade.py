"""Small corrective motions in the single-hand support phase of a free roll.

Until the right fingers unload, use the accepted Haven grasp, lift and
handoff policy. Keep its native excitation limits throughout the task.
"""

import mujoco as mj
import numpy as np
from alternate import ARM, DT_CONTROL
from alternate import run as simulate
from balance_projection import excite, motors, sel
from glade_projection import adjust
from haven import DIR as PREVIOUS
from haven import Haven, bounds, verify_commands
from muscle import smooth
from ripple import step_activation

__all__ = ["DIR", "Glade", "run", "verify_commands"]

DIR = PREVIOUS.parent / "glade"
DIR.mkdir(exist_ok=True)


class Glade(Haven):
    """Follow tactile acquisition with a separate stabilization schedule."""

    def joints(self, t):
        """Slow only the unloaded right arm's reference, including wrist clearance.

        Integrate the quintic smoothstep over 180 ms so that the velocity
        transitions continuously. Left-hand feedback stays on simulation time.
        """
        q = super().joints(t)
        out = self.timers[4]
        if out > 0 and t > out and getattr(self, "extend_retraction", False):
            dt = t - out
            u = min(dt / 0.18, 1.0)
            delay = (1.0 - 1.05 / 1.55) * (
                0.18 * (2.5 * u**4 - 3.0 * u**5 + u**6) + max(0.0, dt - 0.18)
            )
            q[:20] = super().joints(t - delay)[:20]
        return q

    def steer(self, m, d, t, roll):
        swap = self.timers[2]
        if t < 14.57 or swap <= 0 or t < swap + 1.43 - 1.0e-10:
            return super().steer(m, d, t, roll)
        dt = m.opt.timestep
        k = round(t / dt)
        stride = round(DT_CONTROL / dt)
        if k % stride == 0:
            self.command[:] = d.ctrl
        self.pressure_scale = self.ring if t - swap >= self.on - 1.0e-10 else 0.004
        delta, self.slew = bounds(t, dt)
        if dt == 0.0005:
            self.extend_retraction = True
            # Strengthen damping after the load is on the left palm. The
            # growing weight acts only through the contact allocation.
            self.steady = 1.43
            self.anchor = 0.045 + (0.018 - 0.045) * smooth((t - 14.57) / 0.65)
            self.kp_roll = 220.0
            self.build_ramp = 0.08
            self.opening_stage.duration = 24.0
            if t < 15.61:
                # Target the left opponens digiti minimi (actuator 149).
                weight = smooth((t - 14.57) / 0.04) * smooth((15.61 - t) / 0.04)
                self.slew = np.full(len(motors), self.slew)
                self.slew[63] += (70.0 - self.slew[63]) * weight
            if t >= 16.58:
                self.slew += (115.0 - self.slew) * smooth((t - 16.58) / 0.40)
                # Keep the unladen right hand independent of grip damping.
                self.slew = np.full(len(motors), self.slew)
                self.slew[:38] = 55.0
        else:
            self.opening_stage.duration = 24.0
            # Settle after the initial 770 ms of full load on the left.
            if t < 15.34:
                self.kp_roll = 68.0
                self.slew = 70.0
            else:
                self.kp_roll = 64.0
                self.slew = 60.0 if t < 16.2 else 40.0
                if t >= 16.58:
                    self.slew += (33.0 - self.slew) * smooth((t - 16.58) / 0.40)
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
    return simulate(hz, p=p, stop=stop, verbose=verbose, controller=Glade)
