"""Fourth transfer regressions. Tests do not require a saved simulation."""
import unittest
import numpy as np
from catch_evidence import fourth, measure, improves
from reserve_plan import prepare
from winding_support import TransferSupport
from test_poise import command,NORMAL


class Catch(unittest.TestCase):
    def test_thumb_and_middle_approach(self):
        for dt in (.0005,.00025):
            ctrl = TransferSupport(dict(thumb_brake=.33,mid_brake=.14))
            for t in (0.,.8,2.24,4.91,6.22,6.55):
                u,a = command(TransferSupport({}),t)
                v,b = command(ctrl,t)
                np.testing.assert_array_equal(u,v)
                np.testing.assert_array_equal(a,b)
            for t,pad,size in ((6.332,5,.14),(6.39,3,.33)):
                t = round(t/dt)*dt
                u,a = command(TransferSupport({}),t)
                v,b = command(ctrl,t)
                np.testing.assert_array_equal(a,b)
                np.testing.assert_allclose((v-u)[pad],size*.001*NORMAL[pad],atol=1.e-12)
                np.testing.assert_array_equal(u[:3],v[:3])

    def test_outward_slope(self):
        ctrl = TransferSupport(dict(thumb_slow=.12,slow_time=6.34,slow_ms=60.))
        for t,a in ((6.2,0.),(6.30,1.),(6.34,.5),(6.37,0.)):
            p,_ = command(ctrl,t)
            np.testing.assert_allclose(p[3],-.00012*a*NORMAL[3],atol=1.e-11)
        for opts in (dict(slow_time=-1),dict(slow_ms=-1),dict(thumb_brake=np.nan)):
            with self.assertRaises(ValueError):
                TransferSupport(opts)

    def test_donor_waits_for_receiver(self):
        for t in (6.66,6.77,6.93):
            for ready in (0.,.08):
                c = TransferSupport(dict(thumb_exit=.135))
                c.load(t,.36,np.ones(6),[.08,ready])
                self.assertAlmostEqual(c.thumb_open,.000135 if ready and t==6.77 else 0.)

    def test_local_thumb_pulse(self):
        jac = np.random.default_rng(4).normal(size=(9,20))
        def tripod(q,full):
            y = (jac@q[29:49]).reshape(3,3)
            return (y,jac) if full else y
        dt = .008
        t = np.arange(0.,14.,dt)
        base = np.zeros((len(t),58))
        new = base.copy()
        for q,x in ((base,0.),(new,.021)):
            prepare(q,t,dt,tripod,TransferSupport(dict(local_thumb=1,palm_bias=.19,palm_room=x,carry_room=x)))
        delta = new-base
        np.testing.assert_allclose(delta[:,29:49]@jac.T,0.,atol=1.e-10)
        np.testing.assert_array_equal(delta[:,:29],0.)
        np.testing.assert_allclose(delta[((t<10.18)|(t>10.65))&((t<3.87)|(t>5.21))],0.,atol=1.e-12)
        self.assertAlmostEqual(np.rad2deg(delta[round(10.44/dt),37]),-.021)
        self.assertAlmostEqual(np.rad2deg(delta[round(4.75/dt),37]),-.021)

    def test_clocks_and_masks(self):
        for hz in (500,2000,4000):
            q = np.zeros((round(hz*1.04),22))
            q[round(.01*hz),3] = 20.
            q[round(.32*hz),7] = -1.
            q[round(1.03*hz),11] = 20.
            r = fourth(q,hz)
            self.assertEqual(r['joint'],43)
            self.assertAlmostEqual(r['time_s'],12.-.5/hz)
            self.assertEqual(r['peak'],3.*hz**3)
            with self.assertRaises(ValueError):
                fourth(q[:-1],hz)
            q[0,0] = np.nan
            with self.assertRaises(ValueError):
                fourth(q,hz)

    def test_solver_index_and_clock(self):
        q = np.zeros((16001,22))
        for hz in (2000,4000):
            data = np.zeros((round(hz*1.04),22))
            path = np.zeros((round(7.96*hz),6))
            for i,t in enumerate((0.,1.40,3.40,5.40)):
                path[round(t*hz),4] = 1.+i
            path[0,1] = 5.
            data[101,2] = .05
            row = measure(q,data,path,1/hz)
            self.assertEqual(row['left_mm'],[1.,2.,3.,4.])
            self.assertEqual(row['right_mm'],[5.,0.,0.,0.])
            self.assertGreater(row['native']['peak'],row['fourth']['peak'])
            data[0,0] = 1.
            with self.assertRaises(AssertionError):
                measure(q,data,path,1/hz)

    def test_subsample_peak_must_also_improve(self):
        a = dict(left_stats=dict(max_abs=8.),path_mm=[0.,4.,0.,0.,.2,0.],gap_mm=.051,window_mm=.051)
        b = dict(left_stats=dict(max_abs=6.),path_mm=[0.,4.,0.,0.,.1,0.],gap_mm=.052,window_mm=.053,
                 index=dict(third_mm=0.),drift_mm=2.88,min_N=.118,p01_N=.132,max_N=.82,std_N=.126)
        p = dict(before=a,after=b,before_right_mm=[2.09],after_right_mm=[2.09],before_fourth=dict(peak=8.),
                 after_fourth=dict(peak=6.),before_native=dict(peak=22.),after_native=dict(peak=25.))
        self.assertFalse(improves(p)['native'])
        p['after_native']['peak'] = 20.
        self.assertTrue(all(improves(p).values()))
        p['after_right_mm'] = [2.10]
        self.assertFalse(improves(p)['first'])


if __name__=='__main__':
    unittest.main()
