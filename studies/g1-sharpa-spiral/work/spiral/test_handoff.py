import unittest
import numpy as np
from handoff_check import gates
from handoff_evidence import energy,jerk
from winding_support import TransferSupport

class TestHandoff(unittest.TestCase):
    def test_time_units_and_separate_hands(self):
        for rate in (25,500):
            t=np.arange(32*rate+1)/rate
            q=(t[:,None]-10.)**3/6*np.repeat([2.,5.],22)
            np.testing.assert_allclose(jerk(energy(q,rate),rate,(9.798,10.676)),[2.,5.],rtol=1e-6)

    def test_reject_missing_or_invalid(self):
        with self.assertRaises(ValueError):energy(np.zeros((800,44)),25)
        with self.assertRaises(ValueError):jerk(np.zeros((800,2)),25,(0.,32.))
        with self.assertRaises(ValueError):jerk(np.full((798,2),np.nan),25,(0.,32.))

    def test_shorter_motion_does_not_hide_jerk(self):
        old=dict(drift_mm=3.,path_mm=[1.]*6,release_mm=2.,third_release_mm=.75,
                 min_N=.11,max_N=.82,std_N=.13,p01_N=.132)
        metrics=('third_25','fixed_25','third_10hz','third_500','all_25','all_10hz','all_500')
        chain=[hand+'_'+hz for hand in ('arm','wrist','arm_hand') for hz in ('25','500')]
        old['chain']=dict.fromkeys(chain,dict(rms=40.))
        old.update(dict.fromkeys(metrics,[30.,32.]))
        new=dict(old,drift_mm=2.9,**dict.fromkeys(metrics,[27.,31.]))
        new['chain']=dict.fromkeys(chain,dict(rms=38.))
        self.assertTrue(all(gates(old,new).values()))
        for k in chain:
            bad=dict(new,chain={**new['chain'],k:dict(rms=45.)})
            self.assertFalse(gates(old,bad)[k])
        for metric in metrics:
            self.assertFalse(gates(old,dict(new,**{metric:[26.,33.]}))[metric])
        self.assertFalse(gates(old,dict(new,drift_mm=3.01))['axial'])
        self.assertFalse(gates(old,dict(new,min_N=0.))['tension'])

    def test_right_pad_projection(self):
        s=TransferSupport(dict(moment_next=1.85,spread_wrist=1.4))
        rng=np.random.default_rng(226)
        n=rng.normal(size=(6,3))
        n/=np.linalg.norm(n,axis=1,keepdims=True)
        axis=np.array([0.,0.,1.])
        jac=rng.normal(size=(9,20))
        ik=np.zeros((58,18))
        ik[:20,:9]=np.linalg.pinv(jac)
        command=np.zeros(58)
        s.load(4.91,.21,np.zeros(6),[.10,.12])
        s.distribute(ik,4.91,axis,n,command)
        self.assertGreater(np.linalg.norm(command),1e-6)
        np.testing.assert_allclose(jac@command[:20],0.,atol=1e-12)
        np.testing.assert_array_equal(command[20:],0.)

    def test_index_shift_vanishes_outside_transfer(self):
        s=TransferSupport(dict(catch_axis=.2))
        axis=np.array([0.,0.,1.])
        for t,confirmed,want in [(1.,.1,0.),(4.99,0.,0.),(5.,.1,.0002),(5.38,.1,0.)]:
            s.load(t,.3,np.full(6,3.),[confirmed,.1])
            out=np.zeros((6,3))
            s.guide(out,axis,np.zeros_like(out))
            expected=np.zeros_like(out)
            expected[1,2]=want
            np.testing.assert_allclose(out,expected,atol=1.e-12)

if __name__=='__main__':unittest.main()
