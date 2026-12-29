import unittest
import numpy as np
from skill_contact import encode, transfers


class ContactTest(unittest.TestCase):
    def test_unknown_vs_unloaded(self):
        packet=encode([[0,.5,2],[4,.8,np.nan]])
        self.assertEqual(packet['right']['levels'],[0,1,2,None,None])
        self.assertEqual(packet['left']['levels'],[3,1,None,None,None])
        self.assertEqual(encode([[0,.5,2,4,1]]*2)['right']['levels'],[0,1,2,3,2])
        self.assertRaises(ValueError,encode,[[-1,0,1]]*2)

    def test_transfer_and_time_shift(self):
        time=np.arange(301)*.002
        f=np.zeros((301,2,3))
        f[:201,0]=1.
        f[100:,1]=1.
        for offset in (0,1.38,19.5):
            event,=transfers(time+offset,f)
            self.assertEqual(event['donor'],'right')
            self.assertEqual(event['receiver'],'left')
            self.assertEqual(event['overlap_ms'],200.)
            self.assertAlmostEqual(event['start_s'],offset+.2)
        self.assertEqual(transfers(time,f[:,::-1])[0]['donor'],'left')

    def test_rejection(self):
        time=np.arange(301)*.002
        f=np.zeros((301,2,3))
        f[:201,0]=1.
        f[100:,1]=1.
        for variant in ('short','both_release','rebound','missing','same_owner'):
            g=f.copy()
            if variant=='short':g[:180,1]=0.
            if variant=='both_release':g[201:,1]=0.
            if variant=='rebound':g[220,0]=1.
            if variant=='missing':g[135,1,2]=np.nan
            if variant=='same_owner':g[201:]=g[0]
            self.assertEqual(transfers(time,g),[])
        time[10]+=.001
        self.assertRaises(ValueError,transfers,time,f)


if __name__=='__main__':
    unittest.main()
