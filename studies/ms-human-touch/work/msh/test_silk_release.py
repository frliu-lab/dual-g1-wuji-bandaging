"""Regressions for the hand opening after ownership changes."""

import unittest
from types import SimpleNamespace

import numpy as np
from silk_release import Opening


class Example:
    off_when = 1.045
    timers = np.array([10.676, 12.588, 13.14])
    finger = np.full((2, 2, 22), 0.50)

    def adapt_torque(self, m, d, t, h, qs, tau):
        tau[:] = 0.2

    def cycle(self, m, d, t, obs):
        d.ctrl[:] = 0.6


class TestOpening(unittest.TestCase):
    def setUp(self):
        self.obj = Opening(Example())
        self.data = SimpleNamespace(
            qpos=np.linspace(0.10, 0.25, 91),
            qvel=np.full(90, 0.01),
            qfrc_bias=np.full(90, 0.001),
            ctrl=np.zeros(162),
            act=np.full(162, 0.4),
        )

    def drive(self, t, hand=0):
        tau = np.zeros(22)
        ix = slice(20 + hand * 42, 42 + hand * 42)
        self.obj.torque(None, self.data, self.obj.start + t, hand, ix, tau)
        return tau

    def test_handoff_only_changes_donor(self):
        np.testing.assert_array_equal(self.drive(-0.001), 0.2)
        np.testing.assert_array_equal(self.drive(0.12, 1), 0.2)
        self.assertIsNone(self.obj.rest)
        before = {k: v.copy() for k, v in vars(self.data).items()}
        self.assertTrue(np.all(self.drive(0.001) < 0.02))
        self.assertTrue(np.all(self.drive(0.35) < 0.2))
        np.testing.assert_array_equal(self.drive(1.7), 0.2)
        for k, x in before.items():
            np.testing.assert_array_equal(getattr(self.data, k), x)

    def test_rest_is_captured_once(self):
        self.drive(0.01)
        rest = self.data.qpos[20:42].copy()
        self.data.qpos[20:42] += 0.04
        self.drive(0.12)
        np.testing.assert_array_equal(self.obj.rest, rest)

    def test_command_blend_is_bounded_and_local(self):
        data = self.data
        for t in (-0.01, 0.01, 0.8, 1.6, 2.0):
            self.obj.cycle(None, data, self.obj.start + t, None)
            np.testing.assert_array_equal(data.ctrl[:43], 0.6)
            np.testing.assert_array_equal(data.ctrl[81:], 0.6)
            if 0 < t < 1.6:
                self.assertTrue(
                    np.all((0.584 <= data.ctrl[43:81]) & (data.ctrl[43:81] < 0.6))
                )
            else:
                np.testing.assert_array_equal(data.ctrl[43:81], 0.6)


if __name__ == "__main__":
    unittest.main()
