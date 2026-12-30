"""Tests for the one-step arm and muscle allocation law."""

import unittest
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from balance import Balance
from balance_projection import adjust, excite, motors, muscle_bounds, sel


class AllocationTest(unittest.TestCase):
    def test_actuation_domains(self):
        for ids, expected, size in (
            (motors, np.r_[43:81, 124:162], 76),
            (sel, np.r_[0:20, 42:62], 18),
        ):
            self.assertTrue(np.isin(ids, expected).all())
            self.assertEqual(len(np.unique(ids)), size)

    def test_activation_bounds_and_inverse(self):
        prm = np.array([0.01, 0.04, 0.0])
        state = np.linspace(0.0, 0.89, 162)
        x = state[motors]
        for hz in [2000, 4000]:
            dt = 1.0 / hz
            m = SimpleNamespace(opt=SimpleNamespace(timestep=dt))
            lo, hi = muscle_bounds(m, None, state)
            for u in [np.zeros_like(x), np.full_like(x, 0.89), x[::-1]]:
                expected = x + dt * np.array(
                    [mj.mju_muscleDynamics(v, a, prm) for v, a in zip(u, x)]
                )
                np.testing.assert_array_less(lo - 1.0e-13, expected)
                np.testing.assert_array_less(expected, hi + 1.0e-13)
                np.testing.assert_allclose(excite(m, x, expected), u, atol=2.0e-13)

    def test_returning_hand_must_load_for_reserve_to_change(self):
        # Only a loaded fingertip counts. Mere proximity or tabletop contact
        # cannot end the protected solo interval.
        def contact(gid, addr):
            return SimpleNamespace(
                geom=(gid, 99), efc_address=addr, dim=6, friction=np.ones(5)
            )

        for normal, cap in [(0.0, Balance.receive_cap), (0.08, 0.965)]:
            ctl = SimpleNamespace(
                fac=0.965,
                targets=np.arange(10).reshape(2, 5),
                receive_cap=Balance.receive_cap,
                timers=[10.676, -1.0, -1.0],
                shift=3.564,
                drop_after=0.94,
            )
            data = SimpleNamespace(
                time=12.04,
                contact=[contact(2, 0), contact(8, 6)],
                efc_force=np.array(
                    [0.7, 0.4, 0.0, 0.0, 0.0, 0.0, normal, 0.0, 0.0, 0.0, 0.0, 0.0]
                ),
            )
            self.assertIsNone(adjust(None, data, ctl, None))
            self.assertEqual(ctl.fac, cap)
