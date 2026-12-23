import unittest

import numpy as np

from winding_support import TransferSupport


class TestApproach(unittest.TestCase):
    @staticmethod
    def target(t, amplitude=.08, donor=.13):
        ctrl = TransferSupport(dict(seat_cushion=amplitude))
        ctrl.load(t, .26, np.ones(6), np.array([donor, 0.]))
        correction = np.zeros((6, 3))
        ctrl.guide(correction, np.array([0.,1.,0.]), np.tile([0.,0.,1.],(6,1)))
        return correction

    def test_outward_left_thumb_only(self):
        initial = self.target(6.38, 0.)
        intended = np.zeros((6,3))
        intended[3,2] = .00008
        np.testing.assert_allclose(self.target(6.38)-initial, intended, atol=1.e-16)
        np.testing.assert_allclose(self.target(6.38, donor=.04)-initial, .5*intended, atol=1.e-16)

    def test_no_interference(self):
        for t in (0., 4.82, 6.33, 6.348, 6.472, 6.60, 14.99):
            np.testing.assert_array_equal(self.target(t), self.target(t, 0.))
        np.testing.assert_array_equal(self.target(6.38, donor=0.), self.target(6.38, 0., 0.))

    def test_limits(self):
        for x in (-.01, .151, np.inf, np.nan):
            with self.assertRaises(ValueError):
                TransferSupport(dict(seat_cushion=x))


if __name__ == '__main__':
    unittest.main()
