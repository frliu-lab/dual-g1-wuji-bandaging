import unittest
from types import SimpleNamespace

import numpy as np

from elm_evidence import profile, goals
from winding_support import TransferSupport
from wbc_drive import WholeDrive, release_window


class ElmTests(unittest.TestCase):
    def test_jerk(self):
        t = np.arange(16001)/500
        q = np.zeros((len(t),22))
        q[:,0] = .01*t**3
        p = profile(q)
        self.assertAlmostEqual(p['full'],.06 / np.sqrt(22), places=6)
        self.assertEqual(p['counts'], [249]+[250]*62+[249])
        self.assertEqual(sum(p['counts']),15998)
        self.assertAlmostEqual(np.average(np.square(p['bins']),weights=p['counts']),p['full']**2)
        for bad in (q[:-1], q[:,1:], q*np.nan):
            with self.assertRaises(ValueError):
                profile(bad)

    def test_early_and_late_only(self):
        self.assertEqual(release_window(6.43),1.)
        self.assertEqual(release_window(10.43),1.)
        for t in (6.3, 7., 10.21, 11.9, 12.31, 20.6):
            self.assertEqual(release_window(t),0.)

    def test_actuator(self):
        for dt in (.0005,.00025):
            for t,amplitude in [(6.5,.5),(10.5,.5),(6.427,.1),(20.5,.3),(24.17,.6),(11.9,.7),(8.,0.)]:
                d=SimpleNamespace(dt=dt,rate_damping=.7,rate_state=np.zeros(22),extra_control=True,
                                  release_damping=.1,withdraw_damping=.4,cut_damping=.3,parking_damping=.6,
                                  first_soft=0.,third_soft=0.,index_soft=0.)
                act=np.zeros(44)
                WholeDrive.damp_receiver(d,act,np.ones(44),np.ones(44),t)
                np.testing.assert_array_equal(act[:22],0.)
                np.testing.assert_allclose(act[22:],amplitude*.008/(.008+dt))

    def test_command_lag(self):
        for dt in (.0005,.00025):
            for t in (6.419,6.50,8.,10.50,12.00):
                cfg = dict(open_lag_ms=5.)
                ctrl = TransferSupport(cfg)
                self.assertFalse(cfg)
                q = np.zeros(58)
                ctrl.approach_target(q,np.ones_like(q),dt,t)
                expected = np.full(58,dt/(.0015+dt))
                if t in (6.50,10.50):
                    expected[41:49] = dt/(.0065+dt)
                np.testing.assert_allclose(q,expected,rtol=1.e-14)
        for cfg in (dict(open_lag_ms=-1),dict(release_blend=1.1),dict(cut_damping=np.inf),
                    dict(withdraw_damping=1.31)):
            with self.assertRaises(ValueError):
                TransferSupport(cfg)

    def test_no_compensation_between_metrics(self):
        row = dict(dt_ms=.5,before=dict(left_stats=dict(full=88.),gap_mm=.065),
                   after=dict(left_stats=dict(full=86.),gap_mm=.0651,min_N=.123,drift_mm=2.88,
                              path_mm=[0.,4.,0.,0.,.09,0.]),
                   before_solver_gap_mm=.065,after_solver_gap_mm=.0651,
                   before_precut=dict(min_N=.044),
                   after_precut=dict(nonpositive_steps=0,hz=2000,min_N=.050),
                   after_native=dict(peak=15400.),after_middle=dict(path_mm=0.),
                   after_support=dict(unsupported=0))
        self.assertTrue(all(goals(row).values()))
        row['after_precut']['min_N']=.043
        self.assertFalse(goals(row)['cut'])
        row['after']['left_stats']['full']=88.
        self.assertFalse(goals(row)['full_rms'])
        row['after_solver_gap_mm']=.065
        self.assertFalse(goals(row)['native_gap'])
        row['after_native']['peak']=21000.
        self.assertFalse(goals(row)['fourth'])
