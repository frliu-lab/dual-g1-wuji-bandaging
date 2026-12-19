"""Check the two distinct sources of index slip and the clearance manoeuvres."""
import unittest
import numpy as np
from winding_support import TransferSupport
from shift_evidence import improves,index_metrics

class Shift(unittest.TestCase):
    def test_blend_timing(self):
        for settings in (dict(thumb_return=.49),dict(third_span=-.086),
                         dict(land_span=-.02),dict(third_fade=-.12)):
            with self.assertRaises(ValueError):
                TransferSupport(settings)

    def test_integrator_indices(self):
        for dt in (.0005,.00025):
            n=round(7.96/dt)
            path=np.zeros((n,6))
            t=np.arange(n)*dt
            release=np.zeros((n,6))
            release[:,0]=1.
            for start in (.84,4.84):
                idle=(t>=start)&(t<start+.75)
                release[idle,0]=0.
                release[idle&(t>=start+.18),2]=60.
            path[round((7.9-5.6)/dt),4]=.18
            path[round((10.431-5.6)/dt),4]=.001
            path[round((10.676-5.6)/dt),4]=.025
            release[round(4.84/dt):round(4.85/dt),1]=.3
            release[:,4]=-20.
            m=index_metrics(path,release,dt)
            self.assertAlmostEqual(m['third_mm'],.001)
            self.assertAlmostEqual(m['segments_mm'][1],.18)
            self.assertAlmostEqual(m['travel_mm'],.2)
            self.assertAlmostEqual(m['duration_ms'],10.)
            path[0,3]=np.nan
            with self.assertRaises(ValueError):index_metrics(path,release,dt)

    def test_approach_is_local_and_release_is_guarded(self):
        settings=dict(catch_in=.1,donor_axis=.05,clear_mp=.15,late_share=.2)
        for state in (0.,.09):
            c=TransferSupport(settings.copy())
            for at in (0.,2.18,4.858,5.28,6.45,7.2):
                goal=np.ones(6)
                c.load(at,.38,goal,[state,0.])
                delta=np.zeros(58)
                c.finger_target(delta)
                self.assertEqual(bool(delta[41]),at==4.858 and state>0.)
                self.assertEqual(bool(c.left_axis),at==2.18 or (at==4.858 and state>0.))
                self.assertEqual(goal[4]>1.,at==6.45 and state>0.)

    def test_donor_jerk_cannot_be_hidden_by_full_trajectory(self):
        def row(v):
            return dict(fixed_25=[1.,v],fixed_500=[1.,v],third_10hz=[1.,v],
                        gap_mm=.08/v,window_mm=.09/v,path_mm=[v]*6,
                        drift_mm=2.88,min_N=.11,max_N=.81,std_N=.13,
                        index=dict(third_mm=v,travel_mm=v))
        old,new=row(2.),row(1.)
        self.assertTrue(all(improves(old,new).values()))
        new['fixed_500'][1]=2.1
        new['index']['third_mm']=2.01
        self.assertFalse(improves(old,new)['fixed_500'])
        self.assertFalse(improves(old,new)['third_slip'])
if __name__=='__main__':unittest.main()

