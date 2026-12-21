"""Control and acceptance checks independent of a simulated success."""
import unittest
from unittest.mock import patch
import hashlib
import numpy as np
from bower_evidence import cut_projection, tension, improves, surface
from winding_support import TransferSupport
from test_poise import command, NORMAL
from reserve_plan import prepare


class Bower(unittest.TestCase):
    def test_single_step_drop(self):
        for hz in (2000,4000):
            force = np.full(round(7.96*hz),.21)
            j = round(6.16475*hz)
            force[j] = .112
            obs = tension(force,1/hz)
            self.assertAlmostEqual(obs['time_s'],5.6+j/hz)
            self.assertEqual(obs['approach_min_N'],.112)
            self.assertEqual(obs['below_012_ms'],1000/hz)
            self.assertGreater(obs['p01_N'],.20)
            force[50] = .110
            obs = tension(force,1/hz)
            self.assertEqual(obs['approach_min_N'],.112)
            self.assertEqual(obs['min_N'],.110)
            with self.assertRaises(ValueError):
                tension(force[:-1],1/hz)
            force[-1] = 0.
            with self.assertRaises(ValueError):
                tension(force,1/hz)

    def test_fourth_cushion(self):
        for seconds,weight in ((1.,0.),(4.8,0.),(6.235,0.),(6.279,.5),(6.33,1.),(6.404,0.)):
            for ready in (0.,.08):
                old,a = command(TransferSupport({}),seconds,ready)
                new,b = command(TransferSupport({'index_cushion':.30}),seconds,ready)
                old[4] += .0003*weight*NORMAL[4]
                np.testing.assert_allclose(new,old,atol=1.e-12)
                np.testing.assert_array_equal(a,b)

    def test_retraction_windows(self):
        jac = np.random.default_rng(26).normal(size=(9,20))
        def contact(q,full):
            x = (jac@q[29:49]).reshape(3,3)
            return (x,jac) if full else x
        t = np.arange(0.,32.,.008)
        a = np.zeros((len(t),58))
        b = a.copy()
        for q,x in ((a,0.),(b,.042)):
            prepare(q,t,.008,contact,TransferSupport(dict(local_thumb=1,palm_bias=.19,
                                                       release_room=x,finish_room=x)))
        d = b-a
        np.testing.assert_array_equal(d[:,:29],0.)
        np.testing.assert_allclose(d[:,29:49]@jac.T,0.,atol=1.e-11)
        for center in (24.194,27.732):
            self.assertAlmostEqual(np.rad2deg(d[round(center/.008),37]),-.042)
        np.testing.assert_allclose(d[(t<23.84)|((t>24.61)&(t<27.3))|(t>28.43)],0.,atol=1.e-11)

    def test_non_grasping_fingers_only(self):
        t = np.array([0.,4.75,11.89,25.29,25.725,26.25,26.50,26.96,32.])
        x = np.zeros((len(t),58))
        TransferSupport({}).clear_tail(x,t)
        np.testing.assert_array_equal(x,0.)
        TransferSupport(dict(tail_ring=4.35,tail_pinky=10.85,tail_pip=3.,tail_dip=5.)).clear_tail(x,t)
        exp = np.zeros_like(x)
        exp[4:7,20] = 4.35
        exp[4:7,22:24] = [-3.,-5.]
        exp[4:7,25] = 10.85
        np.testing.assert_allclose(np.degrees(x),exp,atol=1.e-10)
        for field,value in [('tail_ring',-2.),('tail_pinky',18.)]:
            with self.assertRaises(ValueError):
                TransferSupport({field:value}).clear_tail(x,t)

    def test_substep_fingerprint(self):
        cmc = np.ones((64001,2))
        record = dict(name='trial',sha256='raw',hz=2000,frames=64001,
                      geoms=['left_thumb_MC_visual','left_hand_C_MC_visual'],
                      cmc_sha256=hashlib.sha256(cmc.tobytes()).hexdigest(),
                      clear=True,frames_intersecting=0,bounded=64000,exact=1,
                      min_mm=.054,common_mm=.055,bound_mm=.056,frame=5,time_s=.0025)
        with patch('bower_evidence.read',return_value=record):
            row = dict(sha256='raw',gap_mm=.055)
            self.assertEqual(surface('trial',2000,cmc,row),.054)
            cmc[5,0] = 1.1
            with self.assertRaises(ValueError):
                surface('trial',2000,cmc,row)

    def test_cut_draw(self):
        ctrl = TransferSupport({'cut_draw':.70})
        for t,w in ((6.33,0.),(14.9,0.),(14.9625,.5),(15.025,1.),
                    (15.126,1.),(15.253,.5),(15.38,0.),(18.,0.)):
            base = TransferSupport({})
            ref,loads = command(base,t)
            actual,forces = command(ctrl,t)
            self.assertAlmostEqual(ctrl.draw_m,.00070*w)
            self.assertEqual(base.draw_m,0.)
            np.testing.assert_array_equal(loads,forces)
            np.testing.assert_array_equal(ref,actual)
        for x in (-.01,2.51,np.inf):
            with self.assertRaises(ValueError):
                TransferSupport({'cut_draw':x})

    def test_last_edge(self):
        ctrl = TransferSupport(dict(cut_tilt=.2,cut_hold=.45))
        tangent = np.array([1.,0.,0.])
        axis = np.array([0.,1.,0.])
        arm = np.array([.04,-.04,0.])[:,None]*axis
        for t,active in ((6.,False),(14.45,False),(14.88,True),
                         (15.08,True),(15.38,False)):
            d = np.zeros((6,3))
            command(ctrl,t)
            ctrl.guide_cut(d,axis,tangent,arm)
            e = np.zeros_like(d)
            if active:
                e[3:,0]=.00045+arm[:,1]*np.deg2rad(.2)
            np.testing.assert_allclose(d,e,atol=1.e-15)
        for opts in [dict(cut_tilt=.7),dict(cut_hold=2.,cut_draw=1.)]:
            with self.assertRaises(ValueError):
                TransferSupport(opts)

    def test_projection_sampling(self):
        for rate in (2000,4000):
            trace = np.full(round((20.60-13.56)*rate),.08)
            trace[-1] = -.003
            result = cut_projection(trace,rate,20.60)
            self.assertEqual(result['nonpositive_steps'],1)
            self.assertEqual(result['common_min_N'],.08)
            self.assertAlmostEqual(result['time_s'],20.60-1/rate)
            with self.assertRaises(ValueError):
                cut_projection(trace[:-1],rate,20.60)

    def test_blade_seat(self):
        ctrl = TransferSupport({'shear_seat':.58})
        for t,w in ((7.,0.),(14.5,0.),(14.66,.5),(14.82,1.),
                    (15.18,1.),(15.34,.5),(15.50,0.),(26.,0.)):
            ref,loads = command(TransferSupport({}),t)
            actual,forces = command(ctrl,t)
            self.assertAlmostEqual(ctrl.seat_m,.00058*w)
            self.assertEqual(ctrl.draw_m,0.)
            self.assertEqual(ctrl.cut_angle,0.)
            np.testing.assert_array_equal(ref,actual)
            np.testing.assert_array_equal(loads,forces)
        with self.assertRaises(ValueError):
            TransferSupport({'shear_seat':1.1})

    def test_staggered_opening(self):
        t=np.array([0.,25.6,26.50,26.56,26.86,27.16,27.30])
        a=np.zeros((len(t),58))
        b=a.copy()
        opts=dict(tail_ring=5.13,tail_pinky=14.65)
        TransferSupport(opts.copy()).clear_tail(a,t)
        TransferSupport(dict(opts,tail_delay=.06,tail_ease=.14)).clear_tail(b,t)
        np.testing.assert_array_equal(a[:3],b[:3])
        np.testing.assert_array_equal(np.delete(a,25,axis=1),np.delete(b,25,axis=1))
        np.testing.assert_allclose(np.degrees(b[3:,25]),[14.65,7.325,0.,0.],atol=1.e-12)
        with self.assertRaises(ValueError):
            TransferSupport(dict(opts,tail_delay=-.01)).clear_tail(b,t)

    def test_independent_gates(self):
        a = dict(gap_mm=.051,min_N=.113)
        b = dict(gap_mm=.054,min_N=.115,p01_N=.13,std_N=.126,max_N=.82,
                 path_mm=[0.,4.34,0.,0.,.104,0.],index=dict(third_mm=0.),drift_mm=2.88)
        p = dict(dt_ms=.25,before=a,after=b,before_native=dict(peak=80000.),
                 after_native=dict(peak=77000.),solver_gap_mm=.053,after_right_mm=[2.06])
        self.assertTrue(all(improves(p).values()))
        b['min_N']=.112
        self.assertFalse(improves(p)['fine_tension'])
        p['solver_gap_mm']=.05
        self.assertFalse(improves(p)['clearance'])
        p['after_native']['peak']=80100.
        self.assertFalse(improves(p)['native'])


if __name__=='__main__':
    unittest.main()
