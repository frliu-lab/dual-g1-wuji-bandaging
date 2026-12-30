"""Tests of the command sent to the actuators on both native clocks."""

import unittest
from types import SimpleNamespace

import numpy as np
from balance_projection import excite, motors
from ripple import schedule, step_activation, verify_commands


class ControlTest(unittest.TestCase):
    def test_activation_transition_and_inverse(self):
        rng = np.random.default_rng(706)
        for hz in (2000, 4000):
            dt = 1.0 / hz
            m = SimpleNamespace(opt=SimpleNamespace(timestep=dt))
            a = rng.uniform(0, 0.89, 2000)
            u = rng.uniform(0, 0.89, 2000)
            u[:400] = a[:400]
            nxt = step_activation(a, u, dt)
            np.testing.assert_allclose(excite(m, a, nxt), u, atol=3e-14)
            lower = step_activation(a, np.maximum(0.0, u - 0.1), dt)
            upper = step_activation(a, np.minimum(0.89, u + 0.1), dt)
            self.assertTrue(np.all((lower <= nxt) & (nxt <= upper)))

    def test_all_channels_and_startup(self):
        self.assertEqual(len(set(motors)), 76)
        for hz in (2000, 4000):
            ctrl = np.zeros((3, 162))
            ctrl[0, motors] = 240.0 / hz
            self.assertEqual(verify_commands(ctrl, hz)["channels"], 76)
            for tick, channel in ((0, 0), (1, 37), (2, -1)):
                trial = ctrl.copy()
                trial[tick, motors[channel]] = 0.26
                with self.assertRaises(ValueError):
                    verify_commands(trial, hz)
            for x in (np.nan, np.inf, -np.inf):
                trial = ctrl.copy()
                trial[1, motors[-1]] = x
                with self.assertRaises(ValueError):
                    verify_commands(trial, hz)

    def test_early_late_and_global_bounds(self):
        for hz in (2000, 4000):
            limits = np.array([schedule(j / hz, 1.0 / hz)[0] for j in range(hz * 21)])
            self.assertGreater(limits.min(), 0.0)
            self.assertLessEqual(limits.max(), 0.25)
            self.assertLessEqual(limits[round(13.14 * hz) :].max(), 0.18)
            self.assertLessEqual(limits[round(16.20 * hz) :].max(), 0.05)
            ctrl = np.zeros((round(16.2 * hz) + 1, 162))
            ctrl[-1, motors[-1]] = 0.06
            with self.assertRaises(ValueError):
                verify_commands(ctrl, hz)


if __name__ == "__main__":
    unittest.main()
