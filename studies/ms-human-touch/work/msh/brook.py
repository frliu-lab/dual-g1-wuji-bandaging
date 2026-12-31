"""Tactile transfer of a free roll with a torque-controlled supporting wrist.

Vale's approach and establishment of the new grip are kept intact.
All changes run inside the controller, before the forward dynamics step.
"""

import mujoco as mj
import numpy as np
from alternate import ARM, DT_CONTROL
from alternate import run as simulate
from balance_projection import excite, motors, sel
from glade_projection import adjust
from haven import bounds
from muscle import smooth
from ripple import step_activation
from vale import DIR as PREVIOUS
from vale import Vale, verify_commands

__all__ = ["DIR", "Brook", "run", "verify_commands"]

DIR = PREVIOUS.parent / "brook"
DIR.mkdir(exist_ok=True)


class Brook(Vale):
    """Support the load through palm motion and muscle recruitment alone."""

    def thumb_clearance(self, m, d, t, millimetres):
        """Bias the unloading wrist away from the lower edge of the roll.

        Preserve palm orientation to first order. This is a change to
        joint targets for the torque servo. No state or force is assigned.
        """
        jac = np.zeros((6, m.nv))
        mj.mj_jac(m, d, jac[:3], jac[3:], d.qpos[-7:-4], m.jnt_bodyid[19])
        coupled = np.eye(20)
        a = m.eq_obj1id[:13]
        b = m.eq_obj2id[:13]
        coupled[a] = 0.0
        coupled[a, b] = m.eq_data[:13, 1] + 2.0 * m.eq_data[:13, 2] * d.qpos[b]
        self.right_delta = (
            coupled
            @ np.linalg.lstsq(
                jac[:, :20] @ coupled,
                np.r_[-millimetres * 0.001, np.zeros(5)],
                rcond=1.0e-6,
            )[0]
        )
        self.right_begin = t

    def joints(self, t):
        q = super().joints(t)
        if hasattr(self, "drift_motion"):
            # Rebuild the supporting left arm reference with the faster settling time.
            q[20:] = super(Vale, self).joints(t)[20:] + self.drift_motion * smooth(
                (t - self.drift_start) / 1.75
            )
        if hasattr(self, "right_delta"):
            weight = smooth((t - self.right_begin) / 0.52) * smooth((17.6 - t) / 0.9)
            q[:20] += weight * self.right_delta
        return q

    def steer(self, m, d, t, roll):
        dt = m.opt.timestep
        coarse = dt == 0.0005
        k = round(t / dt)
        stride = round(DT_CONTROL / dt)
        swap = self.timers[2]
        if (
            coarse
            and t >= 14.58
            and swap > 0
            and t >= swap + 1.44 - 1.0e-10
            and k % stride == 0
            and not hasattr(self, "right_delta")
        ):
            self.thumb_clearance(m, d, t, 1.15)
        # Do not move the supporting wrist during two-handed contact.
        if (
            coarse
            and t >= 16.6
            and self.timers[4] > 0
            and not hasattr(self, "drift_motion")
            and k % stride == 0
        ):
            self.wrist_reference(m, d, t)
        if t < 14.31 or swap <= 0 or t < swap + 1.17 - 1.0e-10:
            return super().steer(m, d, t, roll)
        if k % stride == 0:
            self.command[:] = d.ctrl
        self.pressure_scale = self.ring if t - swap >= self.on - 1.0e-10 else 0.004
        delta, self.slew = bounds(t, dt)
        if t < 14.57:
            # Suppress left opponens digiti minimi oscillation as the right
            # hand opens. Blend into the loaded-hand schedule over 20 ms.
            start = 14.31 if coarse else 14.4
            if t >= start:
                target = 50.0 if coarse else 72.0
                weight = smooth((t - start) / 0.02) * smooth((14.57 - t) / 0.02)
                self.slew = np.full(len(motors), self.slew)
                self.slew[63] += (target - self.slew[63]) * weight
            if coarse:
                self.steady = 1.19
                self.build_ramp = 0.09
                self.kp_roll = 260.0
                self.anchor = 0.025
                self.damp = 90.0
        elif coarse:
            self.damp = 90.0
            self.extend_retraction = True
            # Strengthen damping after the load is on the left palm. The
            # growing weight acts only through the contact allocation.
            self.steady = 1.19
            self.anchor = 0.038 + (0.018 - 0.038) * smooth((t - 14.57) / 0.65)
            self.kp_roll = 310.0
            self.kd_roll = 140.0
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
                self.damp = 80.0
                self.after_reg = 0.028
        else:
            self.steady = 1.71
            self.build_ramp = 0.32
            self.opening_stage.duration = 24.0
            if t < 15.34:
                self.kp_roll = 68.0
                self.slew = 87.0
            else:
                self.kp_roll = 64.0
                self.slew = (55.0 if t >= 15.61 else 60.0) if t < 16.2 else 40.0
                if t >= 16.58:
                    self.slew += (33.0 - self.slew) * smooth((t - 16.58) / 0.40)
            # Raise the left middle-finger extensor penalty around release.
            if 15.48 < t < 16.58:
                self.slew = np.full(len(motors), self.slew)
                self.slew[48] *= 1.0 + (1.5 - 1.0) * smooth(
                    (t - 15.48) / 0.07
                ) * smooth((16.58 - t) / 0.07)
            if t >= 16.58:
                self.after_reg = 0.024
        self.lo = np.maximum(0.0, self.recent - delta)
        self.hi = np.minimum(0.89, self.recent + delta)
        d.ctrl[:] = self.command
        d.ctrl[motors] = np.clip(self.command[motors], self.lo, self.hi)
        old = d.act[motors]
        kact = 0.5 + 1.5 * old
        self.rate = np.where(self.recent > old, 0.01 * kact, 0.04 / kact) / dt
        self.pref_act = old + (self.recent - old) / self.rate
        # Predict only a bounded fraction of the last command increment.
        # The physical bounds and the feasible set are still evaluated at
        # the previous command, not at the extrapolated preference.
        momentum = 0.0
        if t >= 16.58:
            momentum = 0.15 if coarse else 0.12
        elif not coarse and t >= 14.57:
            momentum = 0.22
        if momentum:
            previous = getattr(self, "older", self.recent)
            direction = np.clip(self.recent - previous, -0.02, 0.02)
            self.older = self.recent.copy()
            self.pref_act += momentum * direction / self.rate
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
    return simulate(hz, p=p, stop=stop, verbose=verbose, controller=Brook)
