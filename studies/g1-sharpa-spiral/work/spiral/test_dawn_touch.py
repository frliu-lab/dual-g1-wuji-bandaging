import unittest

import numpy as np

from dawn_touch import START, STOP, impact


class PadApproach(unittest.TestCase):
    def setUp(self):
        self.samples = np.zeros((STOP-START, 2))
        self.samples[:10, 0] = np.arange(-10, 0)*.025
        self.samples[10:] = [.007, .125]

    def test_last_unloaded_interval_and_native_peak(self):
        for hz in (2000, 4000):
            q = np.zeros((round(1.04*hz), 22))
            # Keep the spike off the 500 Hz grid. Adjacent fingers are separate.
            q[round(.23*hz)+1, 11] = 1./hz**3
            q[round(.23*hz)+1, 10] = 10.
            row = impact(self.samples, q, hz)
            self.assertAlmostEqual(row['prior_closing_mm_s'], 12.5)
            self.assertAlmostEqual(row['pip_peak_rad_s3'], 3.)
            self.assertAlmostEqual(row['first_loaded_s'], 11.90)
            self.assertAlmostEqual(row['first_loaded_N'], .125)
            self.assertEqual(row['unloaded_after'], 0)

    def test_invalid_and_interrupted_trace(self):
        q = np.zeros((2080, 22))
        for trace in (self.samples[:10], self.samples * np.nan,
                      np.zeros_like(self.samples), self.samples * [-1, 1]):
            with self.assertRaises(ValueError):
                impact(trace, q, 2000)
        self.samples[12, 1] = 0.
        self.assertEqual(impact(self.samples, q, 2000)['unloaded_after'], 1)
