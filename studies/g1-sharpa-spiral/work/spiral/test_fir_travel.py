"""Loaded index tracking and right-hand roll control at the tactile rate."""
import unittest
import numpy as np
from test_poise import AXIS, NORMAL, command
from winding_support import TransferSupport


class FingerTravel(unittest.TestCase):
    def test_receiver_interlock_and_unwind(self):
        for t, mm in ((0.,0.),(.82,0.),(.918,.085),(1.01,.17),(1.70,0.),
                      (2.1,0.),(4.85,0.),(4.962,.11),(5.10,.22),(5.73,0.)):
            for stable in (0.,.08):
                ref,a=command(TransferSupport({}),t,stable)
                moved,b=command(TransferSupport(dict(first_travel=.17,third_travel=.22)),t,stable)
                if stable:
                    ref[1]+=.001*mm*AXIS
                np.testing.assert_allclose(moved,ref,atol=1.e-15)
                np.testing.assert_array_equal(b,a)

    def test_roll_uses_load_without_changing_force_goals(self):
        for tension,stable in ((.12,0.),(.12,.08),(.5,.08)):
            c=TransferSupport(dict(takeup_arc=.17))
            for j in range(180):
                t=6.+j*.002
                load=np.ones(6)
                c.load(t,tension,load,[stable,0.])
                v=np.zeros((6,3))
                c.guide(v,AXIS,NORMAL)
                np.testing.assert_allclose(load,1.)
                if not stable or tension>.37 or t<=6.015 or t>=6.31:
                    np.testing.assert_array_equal(v,0.)
                else:
                    np.testing.assert_array_equal(v[3:],0.)
                    np.testing.assert_allclose(v[:3]@AXIS,0.,atol=1.e-15)
                    self.assertTrue(np.all(np.linalg.norm(v[:3],axis=1)<=.00017))
                    if j==80:
                        self.assertGreater(np.linalg.norm(v[0]),.00016)

    def test_bounds(self):
        for k in ('first_travel','third_travel','takeup_arc'):
            for value in (np.nan,.56,-.56):
                with self.assertRaises(ValueError):
                    TransferSupport({k:value})


if __name__=='__main__':
    unittest.main()
