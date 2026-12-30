"""Check the finite-axis distances used in the Vale capsule scan."""

import unittest

import numpy as np
from scipy.optimize import lsq_linear

if __package__:
    from .vale_clearance import segment_gap
else:
    from vale_clearance import segment_gap


class GapTest(unittest.TestCase):
    def test_interior_parallel_endpoint_and_touch(self):
        a = np.zeros((5, 3))
        u = np.tile([1.0, 0.0, 0.0], (5, 1))
        b = np.array(
            [[0.5, -1, 0.125], [0, 0.2, 0.0], [2, 1, 0], [0, 0, 0], [2, -2, 0.0]]
        )
        v = np.array([[0, 2.0, 0], [-1, 0, 0], [1, 0, 0], [0.5, 0.5, 0], [0, 4, 0.0]])
        for args in [(a, u, b, v), (b, v, a, u), (a + u, -u, b + v, -v)]:
            np.testing.assert_allclose(segment_gap(*args), [0.125, 0.2, 2**0.5, 0, 1.0])

    def test_against_bounded_least_squares(self):
        a, b, u, v = np.random.default_rng(9984).normal(size=(4, 250, 3))
        ref = [
            np.linalg.norm(
                lsq_linear(
                    np.stack((x, -y), axis=-1), r, bounds=(0.0, 1.0), tol=1e-13
                ).fun
            )
            for x, y, r in zip(u, v, b - a, strict=True)
        ]
        np.testing.assert_allclose(segment_gap(a, u, b, v), ref, rtol=0, atol=1e-8)
