"""Regression checks specific to the thumb and release controllers."""
import unittest
import numpy as np
from winding_support import TransferSupport
from reserve_plan import approach,prepare,reach
from reserve_evidence import highband,metrics,landing
from reserve_check import improves


class TestReserve(unittest.TestCase):
    def test_one_missing_sample_fails_table_check(self):
        loads=np.zeros((350,4))
        loads[40:,0]=.24
        loads[:152,1:]=1.
        self.assertEqual(landing(loads)['off_s'],24.204)
        loads[154,0]=0.
        with self.assertRaises(ValueError):
            landing(loads)

    def test_full_rate_spectral_energy(self):
        for count in (500,501):
            t=np.arange(count)/count
            trace=np.tile((3*np.cos(2*np.pi*9*t)+2*np.sin(2*np.pi*80*t))[:,None],(1,22))
            self.assertAlmostEqual(highband(trace),np.sqrt(2.),places=10)
        with self.assertRaises(ValueError):
            metrics(np.zeros((800,22)))

    def test_pregrasp_is_local(self):
        t=np.arange(-60,350)/500
        q=np.random.default_rng(18).standard_normal((len(t),58))
        ref=q.copy()
        approach(q,t,.002,18.)
        self.assertFalse(np.allclose(q,ref))
        np.testing.assert_array_equal(q[:,:36],ref[:,:36])
        np.testing.assert_array_equal(q[t>=.185],ref[t>=.185])
        with self.assertRaises(ValueError):
            approach(q,t,.002,50)

    def test_three_hold_points_unchanged_for_linear_jacobian(self):
        rng=np.random.default_rng(892)
        jac=rng.normal(size=(9,20))
        def kine(q,calc):
            v=(jac@q[29:49]).reshape(3,3)
            return (v,jac) if calc else v
        t=np.arange(6001)*.002
        q=np.zeros((len(t),58))
        prepare(q,t,.002,kine,TransferSupport(dict(palm_bias=.22,first_open=.17,local_thumb=1)))
        np.testing.assert_allclose(q[:,29:49]@jac.T,0.,atol=1.e-10)
        self.assertAlmostEqual(np.rad2deg(q[3324,37]),-.39,places=6)
        self.assertAlmostEqual(np.rad2deg(q[5200,37]),-.22,places=6)

    def test_preshape_ends_before_grip_and_stays_on_the_left(self):
        for dt in (.0005,.00025):
            t=np.arange(-.12,1.7,dt)
            q=np.zeros((len(t),58))
            q[:]=np.maximum(t-1.,0.)[:,None]
            q[:,54]+=np.exp(-((t-.414)/.03)**2)
            ref=q.copy()
            reach(q,t,dt,0.)
            np.testing.assert_array_equal(q,ref)
            reach(q,t,dt,52.)
            self.assertGreater(q[np.argmin(abs(t-1.)),42],.01)
            np.testing.assert_array_equal(q[:,:36],ref[:,:36])
            np.testing.assert_array_equal(q[t<=.53],ref[t<=.53])
            np.testing.assert_array_equal(q[t>=1.337],ref[t>=1.337])
            with self.assertRaises(ValueError):
                reach(q,t,dt,81.)

    def test_release_interlock(self):
        for duration in [0.,.10]:
            ctl=TransferSupport(dict(first_axis=.1))
            ctl.load(1.05,.4,np.ones(6),[duration,0])
            self.assertAlmostEqual(ctl.index_axis,.0001 if duration else 0.)
        for at in (-2.,-1.82,-1.51):
            ctl=TransferSupport(dict(release_shear=1.5))
            g=np.zeros(6)
            ctl.load(at,.0,g,[0.,0.])
            self.assertEqual(bool(ctl.shear_relief),at==-1.82)
            np.testing.assert_array_equal(g,0.)

    def test_jerk_and_gap_are_independent(self):
        old=dict(left_stats=dict(full=115,high=92,start=721),gap_mm=.006,window_mm=.026,
                 all_25=[25,33],drift_mm=2.94,path_mm=[1.,2.],release_mm=2.,third_release_mm=.7,
                 min_N=.11,p01_N=.13,std_N=.13,max_N=.81)
        new=dict(old,left_stats=dict(full=103,high=78,start=200),gap_mm=.041,window_mm=.045,
                 drift_mm=2.88)
        self.assertTrue(all(improves(old,new).values()))
        new['left_stats']['high']=94
        self.assertFalse(improves(old,new)['fast_left'])
        new['gap_mm']=.006
        self.assertFalse(improves(old,new)['full_clearance'])

    def test_table_approach_adjusts_only_the_left_tripod_together(self):
        ctl=TransferSupport(dict(place_rise=.17,place_trim=-.20))
        for at in (6.,17.55,18.48,18.95,21.):
            ctl.load(at,0.,np.ones(6),[0.,0.])
            cmd=np.zeros((6,3))
            ctl.guide(cmd,np.array([0.,0.,1.]),np.zeros_like(cmd))
            expected=np.zeros_like(cmd)
            if at==18.48:
                expected[3:]=[0.,-.00020,.00017]
            np.testing.assert_allclose(cmd,expected,atol=1.e-14)

if __name__=='__main__':unittest.main()

