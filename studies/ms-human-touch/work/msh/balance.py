"""MS-Human-700 bimanual grip with a coupled arm / muscle contact predictor."""

import mujoco as mj
import numpy as np
from alternate import ARM, DAMPING, DT_CONTROL
from alternate import run as simulate
from balance_projection import adjust, excite, motors, sel
from muscle import smooth
from shared import Shared as Basic
from shared import pulse
from soft import DIR as PREVIOUS
from soft import Soft

DIR = PREVIOUS.parent / "balance"
DIR.mkdir(exist_ok=True)


__all__ = ["DAMPING", "DIR", "DT_CONTROL", "Balance", "run"]


class Balance(Soft):
    """Extend the 250 Hz tactile grasp servo with a simulation-rate allocator."""

    fast = True
    tol = 0.014
    reserve = 0.004
    clear = 0.04
    act_scale = 0.00008
    torque_scale = 0.4
    bound = 9.0
    fac = 0.965
    fail = 0
    omega = 75.0
    speed = 330.0
    cost = 1.0
    damp = 60.0
    advance = 0.38
    stretch = 0.02
    free = 1.52
    clear_r = 1.24
    opp = 0.95
    after = 0.0002
    liftcone = 0.81
    trigger = 0.075
    load_on = 1.825
    load_rise = 0.31
    load_span = 0.9
    off = 1.18
    rolloff = 1.04
    donor_reg = 0.001
    off_when = 1.045
    end_free = 12.025
    clear_after = 0.13
    up = 0.43
    after_reg = 0.035
    fz_reg = 0.002
    reg_after = 4.2001
    force_reg = 0.035
    drop_after = 0.94
    effort = 40.0
    extend = 0.16
    peel = 0.052
    when = 1.38
    release_clear = 0.15

    def preshape(self, t, h, targets):
        if t < 2.0:
            # Begin 380 ms earlier and slow down the final approach.
            u = smooth((t - 1.04 + self.advance) / (0.55 + self.advance + self.stretch))
            targets[:] = self.finger[h, 0] * (1.0 - u) + self.finger[h, 1] * u
        elif self.timers[2] > 0 and h == 0:
            w = pulse(t - self.timers[2], self.slide, 0.68, 3.04, 0.77)
            targets[5:] += (
                self.widen * w * (self.finger[0, 0, 5:] - self.finger[0, 1, 5:])
            )
            targets += (
                self.extend
                * pulse(t - self.timers[2], 0.86, 0.73, 1.83, 0.96)
                * (self.finger[0, 0] - self.finger[0, 1])
            )
        else:
            super().preshape(t, h, targets)
            if h == 1 and self.shift and self.exit is None:
                targets += (
                    self.peel
                    * pulse(t - self.shift, 1.18, 0.67, 1.9, 1.01)
                    * (self.finger[1, 0] - self.finger[1, 1])
                )

    def adapt_torque(self, m, d, t, h, qs, tau):
        if self.timers[2] > 0:
            Basic.adapt_torque(self, m, d, t, h, qs, tau)
        else:
            Soft.adapt_torque(self, m, d, t, h, qs, tau)

    def adapt_grasp(self, t, h, ramp, target):
        if self.timers[2] > 0 and h == 0:
            fade = 1.0 - smooth((t - self.timers[2]) / 0.68)
            target[4] += fade * (0.42 * self.axes[0, 4] + [0.0, 0.31, 0.24])
            target[0] += fade * 0.42 * self.axes[0, 0]
            target[3, 2] -= fade * 0.24
        else:
            super().adapt_grasp(t, h, ramp, target)

    # During the second release, move the wrist out as the thumb clears.
    receive_cap = 0.93
    steady = 2.46
    kp_roll = 45.0
    kd_roll = 120.0
    anchor = 0.009
    outward = 3.8
    widen = 0.34
    slide = 1.60

    def joints(self, t):
        swap = self.timers[2]
        if swap < 0:
            return super().joints(t)
        q = Basic.joints(self, t) if t - swap < 2.94 else super().joints(t)
        q[:20] += (
            self.outward * self.offset * pulse(t - swap, self.slide, 1.12, 3.36, 0.79)
        )
        return q

    def cycle(self, m, d, t, obs):
        if self.timers[2] > 0:
            self.opening = self.opp
            self.step = self.up
            Basic.cycle(self, m, d, t, obs)
        else:
            super().cycle(m, d, t, obs)

    def steer(self, m, d, t, roll):
        # Start before the first possible thumb contact. Use the same
        # physical times, activation model and target margins on both grids.
        if t < 1.22:
            return
        if t >= 12.48 and self.timers[2] < 0:
            self.force_reg = 0.018
        if t > 1.94:
            self.act_scale = 0.00011 if t < 4.2 else self.after
        self.fac = self.liftcone if 1.905 < t < 3.06 else 0.965
        if (self.shift and self.shift + 0.87 < t < 11.89) or (
            self.timers[2] > 0 and t > self.timers[2] + 0.77
        ):
            self.fac = 0.926
        if self.fail > 1:
            raise ValueError(("No feasible contact allocation", t))
        dt = m.opt.timestep
        if not hasattr(self, "aux"):
            self.aux = mj.MjData(m)
            if not hasattr(self, "command"):
                self.command = d.ctrl.copy()
                self.arm = np.zeros(len(sel))

        k = round(t / dt)
        stride = round(DT_CONTROL / dt)
        if k % stride == 0:
            self.command[:] = d.ctrl
        d.ctrl[:] = self.command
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


def run(hz=2000, *, p=None, verbose=False, stop=22.5):
    if p is None:
        with np.load(DIR / "grasp.npz") as data:
            p = dict(data)
    return simulate(hz, p=p, verbose=verbose, stop=stop, controller=Balance)
