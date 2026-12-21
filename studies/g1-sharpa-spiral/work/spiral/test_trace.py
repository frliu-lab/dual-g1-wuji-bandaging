"""Check prepositioning, reference smoothing and slip accounting."""
import unittest
import numpy as np
from test_poise import command, AXIS
from reserve_plan import initial_join, prepare
from winding_support import TransferSupport
from trace_evidence import first_exchange, improves, contact_stats

class Trace(unittest.TestCase):
    def test_preposition(self):
        for dt in (.0005,.00025):
            base=TransferSupport(dict(first_axis=.19))
            active=TransferSupport(dict(seed_mm=.23,first_axis=.19))
            for t,factor in ((0.,0.),(.2,0.),(.3,.5),(.4,1.),(.8,1.),(.906,.5),(.982,0.),(1.2,0.),(4.91,0.)):
                for ready in (0.,.08):
                    clock=round(t/dt)*dt
                    u,a=command(base,clock,ready)
                    v,b=command(active,clock,ready)
                    u[1]-=.00023*factor*AXIS
                    np.testing.assert_allclose(v,u,atol=1.e-14)
                    np.testing.assert_array_equal(a,b)

    def test_force_and_saturation_samples(self):
        samples=np.zeros((701,2))
        samples[264:,0]=2.4
        samples[:,1]=-29.
        ms=np.zeros(5600)
        ms[3551:3561]=.25
        r=contact_stats(samples,ms,.00025)
        self.assertAlmostEqual(r['start_s'],6.128)
        self.assertEqual(r['saturated_ms'],2.5)
        self.assertEqual(r['loaded_samples'],437)
        self.assertTrue(r['uninterrupted'])
        samples[400,0]=0.
        self.assertFalse(contact_stats(samples,ms,.00025)['uninterrupted'])
        ms[400]=.5
        with self.assertRaises(ValueError):contact_stats(samples,ms,.00025)

    def test_control_limits(self):
        for field,value in [('start_ms',33),('late_ms',-1),('phase_seed',.3),
                            ('brace_n',-1.),('bridge_ms',46)]:
            with self.assertRaises(ValueError):
                TransferSupport({field:value})
        for t in (.7,.94,1.3,1.6):
            base=TransferSupport({})
            tuned=TransferSupport(dict(share_late=.25,brace_n=.05,brace_t=.15))
            x,a=command(base,t)
            y,b=command(tuned,t)
            np.testing.assert_array_equal(x[3:],y[3:])
            np.testing.assert_array_equal(a[3:],b[3:])
            self.assertAlmostEqual(b[:3].sum(),a[:3].sum()*(1.05 if t==.94 else 1.))
            np.testing.assert_allclose(y[1]+y[2],x[1]+x[2],atol=1.e-14)

    def test_no_change_at_pickup(self):
        for dt in (.0005,.00025):
            t=np.arange(0.,.7,dt)
            nom=np.zeros((len(t),58))
            nom[t>=.2]=.1
            original=nom.copy()
            initial_join(nom,t,dt,0.)
            np.testing.assert_array_equal(nom,original)
            initial_join(nom,t,dt,24.)
            np.testing.assert_array_equal(nom[t>.34],original[t>.34])
            np.testing.assert_array_equal(nom[:,:36],original[:,:36])
            self.assertLess(abs(np.diff(nom[:,36])).max(),.005)
            for width in (-5.,33.,np.nan):
                with self.assertRaises(ValueError):
                    initial_join(nom,t,dt,width)

    def test_added_clearance_moves_no_pad_references(self):
        jac=np.random.default_rng(19).normal(size=(9,20))
        def tripod(q,full):
            y=(jac@q[29:49]).reshape(3,3)
            return (y,jac) if full else y
        for field,center in [('raise_clear',5.25),('hold_clear',22.4),('last_clear',13.434)]:
            dt=.008
            clock=np.arange(0.,32.,dt)
            ref=np.zeros((len(clock),58))
            new=ref.copy()
            ctrl=dict(local_thumb=1.,palm_bias=.19)
            prepare(ref,clock,dt,tripod,TransferSupport(ctrl.copy()))
            prepare(new,clock,dt,tripod,TransferSupport(dict(ctrl,**{field:.04})))
            delta=new-ref
            np.testing.assert_allclose(delta[:,29:49]@jac.T,0.,atol=1.e-10)
            self.assertAlmostEqual(np.rad2deg(delta[round(center/dt),37]),-.04)
            np.testing.assert_array_equal(delta[:,:29],0.)

    def test_both_step_clocks(self):
        for dt in (.0005,.00025):
            trace=np.zeros((round(7.96/dt),6))
            for i,t in enumerate((5.6,6.5,6.6,7.)):
                trace[round((t-5.6)/dt),1]=i+1
            trace[:,4]=.1
            bins,pieces,curve=first_exchange(trace,dt)
            self.assertEqual(bins[:2],[6.,4.])
            self.assertEqual(pieces,[1.,2.,3.])
            self.assertEqual(len(curve),1+round(1.4/dt))
            self.assertEqual(curve[-1],6.)
            with self.assertRaises(ValueError):first_exchange(trace[:-1],dt)

    def test_total_cannot_mask_first_slip(self):
        before=dict(path_mm=[0.,4.6,0.,0.,.2,0.],left_stats=dict(full=100.,high=76.),gap_mm=.049)
        after=dict(path_mm=[0.,4.0,0.,0.,.2,0.],left_stats=dict(full=95.,high=73.),gap_mm=.051,
                   index=dict(third_mm=0.),drift_mm=2.85,min_N=.117,p01_N=.13,max_N=.82,std_N=.126)
        p=dict(before=before,after=after,before_right_mm=[2.37],after_right_mm=[2.38])
        self.assertFalse(improves(p)['first_index'])
        p['after_right_mm']=[2.15]
        self.assertTrue(all(improves(p).values()))

if __name__=='__main__':unittest.main()
