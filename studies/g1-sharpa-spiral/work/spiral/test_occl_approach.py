"""Controller preview and feedback regression tests."""
import unittest
import numpy as np
from occl_approach import approach_gap,thumb_braking,yield_to_roll
from occl_quality import onset


class TestApproach(unittest.TestCase):
    def test_speed(self):
        self.assertAlmostEqual(approach_gap(1.05,.72,4.),.72)
        self.assertAlmostEqual(approach_gap(1.07,.72,4.),.70)
        self.assertAlmostEqual(approach_gap(1.03,.72,4.),.74)
        self.assertAlmostEqual(approach_gap(1.5,.72,4.),.68)
        self.assertEqual(approach_gap(1.22,.72,0.),.72)
        for a in (float('nan'), -1., 6.1):
            with self.assertRaises(ValueError):approach_gap(1.,.72,a)

    def test_donor(self):
        for t in np.linspace(6.28,6.45,40):
            self.assertEqual(thumb_braking(t,15.,0.),0.)
            self.assertEqual(thumb_braking(t,0.,.5),0.)
            self.assertLessEqual(abs(thumb_braking(t,15.,.5)),.000088)
        for t in (6.30,6.38,6.45):
            self.assertEqual(thumb_braking(t,15.,.5),0.)
        d=1.e-6
        self.assertAlmostEqual(thumb_braking(6.38+d,12.,.2)/d,.012,places=7)

    def test_advance_and_yield(self):
        self.assertAlmostEqual(thumb_braking(6.37,12.,.08,10.),0.)
        self.assertLess(thumb_braking(6.366,12.,.08,10.),0.)
        self.assertGreater(thumb_braking(6.376,12.,.08,10.),0.)
        for t in (6.29,6.35):
            self.assertEqual(yield_to_roll(t,.024,1.8),0.)
        self.assertEqual(yield_to_roll(6.31,0.,1.8),0.)
        self.assertAlmostEqual(yield_to_roll(6.31,.024,1.8),.0000432)

    def test_contact(self):
        for hz in (2000,4000):
            samples=np.zeros((round(7.96*hz),6))
            i=round(6.3*hz)
            samples[i:,1]=.1
            check=onset(samples,hz)
            self.assertAlmostEqual(check['first_time_s'],11.9)
            np.testing.assert_allclose(check['index_impulse_10_20_mNs'],[1.,2.])
            samples[i+5,1]=0.
            with self.assertRaises(ValueError):onset(samples,hz)


if __name__=='__main__':unittest.main()
