import unittest
from types import SimpleNamespace
import numpy as np

import ash_feed
from ash_evidence import goals
from ash_metrics import events, extract, paired, verify_common
from wbc_drive import WholeDrive


class ReleaseTests(unittest.TestCase):
    def test_windows_are_independent(self):
        for hz in (500,2000,4000):
            t=np.arange(round(.24*hz))/hz
            x=np.zeros((len(t)*2,22))
            x[:len(t),0]=t**3
            x[len(t):,21]=.2-2*t**3
            a,b=events(x,hz)
            for row,idx,peak in [(a,36,6.),(b,57,12.)]:
                self.assertEqual(row['joint'],idx)
                self.assertLessEqual(row['start_s'],row['peak_s'])
                self.assertGreater(row['end_s'],row['peak_s'])
                self.assertAlmostEqual(row['peak'],peak,places=4)
                self.assertAlmostEqual(row['rms'],peak/np.sqrt(22),places=5)
            for z in (x[:-1],x[:,1:],x*np.nan):
                with self.assertRaises(ValueError):
                    events(z,hz)

    def test_replay_clock(self):
        q=np.random.default_rng(17).random((16001,22))
        for hz in (2000,4000):
            z=extract(q).repeat(hz//500,axis=0)
            self.assertEqual(verify_common(z,hz,q)['common'],events(extract(q),500))
            z[0,0]+=.1
            with self.assertRaises(AssertionError):
                verify_common(z,hz,q)
        with self.assertRaises(ValueError):
            paired(extract(q),500)
        with self.assertRaises(ValueError):
            extract(q[1:])

    def test_learned_command(self):
        for dt in (.0005,.00025):
            ctrl=ash_feed.ReleaseFeed(dt,.32)
            for tick,q,v,a in ctrl.windows:
                np.testing.assert_allclose(np.cumsum(a,axis=0)*dt,np.vstack([v[1:],v[-1:]]),atol=1.e-12)
                np.testing.assert_allclose(np.cumsum(v,axis=0)*dt,q,atol=1.e-12)
                np.testing.assert_array_equal(q[[0,-1]],0.)
                i=np.argmax(np.linalg.norm(a,axis=1))
                cmd=np.zeros(44)
                ctrl.adjust((tick+i)*dt,cmd,np.eye(44),np.ones(44),np.ones(44))
                np.testing.assert_array_equal(cmd[:22],0.)
                np.testing.assert_allclose(cmd[22:35],a[i]+v[i]+q[i])
            for t in (0.,6.35,7.,10.72,12.,20.5):
                cmd=np.zeros(44)
                ctrl.adjust(t,cmd,None,None,None)
                np.testing.assert_array_equal(cmd,0.)
        for dt,g in ((.001,.1),(.0005,-.1),(.00025,1.1)):
            with self.assertRaises(ValueError):
                ash_feed.ReleaseFeed(dt,g)

    def test_touch_blend(self):
        for t in (6.43,10.43,8.2,6.1,10.53,21.):
            d=SimpleNamespace(dt=.0005,touch_ms=1.5,touch_state=np.zeros(22),unload_blend=.4)
            x=np.ones(44)
            WholeDrive.shape_touch(d,x,t)
            y=np.ones_like(x)
            if t in (6.43,10.43):
                y[22:35]=.7
            np.testing.assert_allclose(x,y)

    def test_receiver_uses_previous_measurement(self):
        from winding_support import TransferSupport
        for mm,expected in ((.74,0.),(.69,.04),(.52,.08)):
            ctrl=TransferSupport(dict(arrival_trim=1.2))
            ctrl.approach_clearance(6.284,mm)
            self.assertEqual(ctrl.index_open,0.)
            ctrl.approach_clearance(6.294,.5)
            self.assertAlmostEqual(ctrl.index_open,.0012*expected)
            ctrl.index_open=0.
            ctrl.approach_clearance(6.325,.5)
            self.assertEqual(ctrl.index_open,0.)
        for value in (-.1,np.inf,4.01):
            with self.assertRaises(ValueError):
                TransferSupport(dict(arrival_trim=value))

    def test_independent_gates(self):
        def pair(value):
            return {grid:[dict(peak=value,rms=value) for _ in range(2)]
                    for grid in ('common','native')}
        row=dict(dt_ms=.25,before=dict(left_stats=dict(full=86.),gap_mm=.065),
                 after=dict(left_stats=dict(full=82.),gap_mm=.0651,min_N=.121,drift_mm=2.88,
                            path_mm=[0.,4.,0.,0.,.09,0.]),
                 before_solver_gap_mm=.065,after_solver_gap_mm=.0651,
                 before_precut=dict(min_N=.042),
                 after_precut=dict(nonpositive_steps=0,hz=4000,min_N=.044),
                 after_native=dict(peak=23400.),after_middle=dict(path_mm=0.),
                 before_release=pair(12.),after_release=pair(8.))
        self.assertTrue(all(goals(row).values()))
        for i,label in enumerate(('first','third')):
            for grid in ('common','native'):
                for k in ('peak','rms'):
                    row['after_release'][grid][i][k]=12.
                    self.assertEqual([g for g,x in goals(row).items() if not x],[label+'_'+grid+'_'+k])
                    row['after_release'][grid][i][k]=8.
        row['after_precut']['min_N']=.042
        self.assertFalse(goals(row)['before_cut'])


if __name__=='__main__':
    unittest.main()
