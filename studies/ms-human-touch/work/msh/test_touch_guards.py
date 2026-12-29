"""Fault injections for the tactile transition guards, without a moving arm."""
from types import SimpleNamespace
import unittest
import numpy as np
from transfer import Transfer, MASS, DT_CONTROL


class TransferGuards(unittest.TestCase):
    def setUp(self):
        self.c=SimpleNamespace(start=2.,shift=4.,release=None,exit=None,solo=None,
            ready=0.,counter=0.,height=lambda t:.082,center=np.zeros((2,3)),
            apply=lambda *args:None, load=np.ones((2,5)),sensor_mask=np.zeros(5,bool))
        self.t=6.
        self.touch=np.ones((2,6))

    def hold(self,right,count):
        self.c.fz=np.array([right,1.-right])*MASS*9.81
        for _ in range(count):
            Transfer.cycle(self.c,None,None,self.t,self.touch)
            self.t+=DT_CONTROL

    def test_missing_digit_stops_lift(self):
        self.c.start=self.c.shift=None
        self.touch[1,4]=0.
        self.hold(.5,100)
        self.assertIsNone(self.c.start)
        self.touch[1,4]=1.
        self.hold(.5,37)
        self.assertIsNotNone(self.c.start)

    def test_right_alone_cannot_trigger_shift(self):
        self.c.shift=None
        self.hold(1.,100)
        self.assertIsNone(self.c.shift)
        self.hold(.6,51)
        self.assertIsNotNone(self.c.shift)

    def test_loss_of_right_opposition_resets_release(self):
        self.hold(.65,80)
        self.assertIsNone(self.c.release)
        self.hold(.88,25)
        self.touch[0,0]=0.
        self.hold(.88,2)
        self.touch[0,0]=1.
        self.hold(.88,25)
        self.assertIsNone(self.c.release)
        self.hold(.88,6)
        self.assertIsNotNone(self.c.release)

    def test_residual_left_touch_stops_withdrawal(self):
        self.c.release=5.
        self.touch[1]=0.
        self.touch[1,0]=.02
        self.hold(1.,100)
        self.assertIsNone(self.c.exit)
        self.touch[1,0]=0.
        self.hold(1.,31)
        self.assertIsNotNone(self.c.exit)
        self.hold(.8,310)
        self.assertIsNone(self.c.solo)
        self.hold(1.,130)
        self.assertIsNotNone(self.c.solo)


if __name__=='__main__':
    unittest.main()
