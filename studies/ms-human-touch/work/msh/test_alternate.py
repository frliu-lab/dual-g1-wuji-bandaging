"""Short synthetic timing tests and contact replay checks, independent of saved trials."""
import json
import unittest

import mujoco as mj
import numpy as np

if __package__:
    from .alternate_audit import EVENTS, _handoffs, _gates, audit, free_span
    from .test_transfer import model, trace
else:
    from alternate_audit import EVENTS, _handoffs, _gates, audit, free_span
    from test_transfer import model, trace


class AlternateTest(unittest.TestCase):
    def test_full_support_includes_opening_and_return(self):
        speed = np.zeros_like(self.raw)
        self.cone[50,0,4] = 1.
        self.cone[379,0,4] = 1.
        self.cone[420,1,4] = .84
        self.cone[-1,1,4] = .88
        right, left = [free_span(self.t,self.raw,self.force,self.cone,speed,self.e,h)
                       for h in (0,1)]
        self.assertEqual(right['steps'],330)
        self.assertEqual(right['saturated_steps'][4],3)
        self.assertEqual(left['steps'],311)
        self.assertEqual(left['peak_cone'][4],.88)
        self.assertEqual(left['peak_other_support_N'],0.)
        self.raw[:,1] = 0.
        with self.assertRaisesRegex(ValueError,'did not touch'):
            free_span(self.t,self.raw,self.force,self.cone,speed,self.e,0)

    def setUp(self):
        self.e = dict(zip(EVENTS,(10,20,30,40,50,60,360,390,400,410,420,430)))
        self.t = np.arange(731)*.01
        self.raw = np.zeros((731,2,6))
        self.raw[:50,:,:5] = .10
        self.raw[50:420,0,:5] = .10
        self.raw[380:,1,:5] = .10
        self.cone = self.raw.copy()
        self.cone[360,0,4] = 1.  # Return is outside the first solo.
        self.force = np.zeros((731,3))
        self.force[:30,:2] = .50
        self.force[30:390,0] = 1.
        self.force[390:400,:2] = .50
        self.force[400:,1] = 1.
        self.contact = self.force>0.
        self.palm = np.zeros((731,2,3))
        self.palm[360:,0,0] = .05  # Intentional retreat, not holder slip.
        self.palm[:430,1,0] = .05
        self.center = np.zeros((731,3))

    def windows(self):
        return _handoffs(self.e,self.t,.01,1.,self.raw,self.cone,self.force,
                         self.contact,self.palm,np.full(731,25.),self.center,np.full(731,80.))

    def test_disjoint_holds_and_last_sample(self):
        w = self.windows()
        for s in w.values():
            self.assertAlmostEqual(s['solo_s'],3.)
            self.assertEqual(s['bilateral_share'],[.5,.5])
            self.assertEqual(s['pre_release_share'],1.)
            self.assertEqual(s['solo_palm_motion_mm'],0.)
            self.assertEqual(s['donor_contact_steps'],0)
            self.assertEqual(s['receiver_opposition_losses'],0)
        self.assertEqual(w['right']['solo_peak_cone'][4],.10)
        self.center[-1,2] = .004
        self.palm[-1,1,0] = .006
        self.raw[-1,1,0] = .04
        self.contact[-1,0] = True
        self.cone[359,0,4] = .96
        self.raw[359,0,4] = .049
        w = self.windows()
        self.assertEqual(w['left']['donor_contact_steps'],1)
        self.assertEqual(w['left']['receiver_opposition_losses'],1)
        self.assertEqual(w['left']['solo_palm_motion_mm'],6.)
        self.assertEqual(w['left']['solo_drift_mm'],4.)
        self.assertEqual(w['right']['solo_drift_mm'],0.)
        self.assertEqual(w['right']['solo_peak_cone'][4],.96)
        self.assertEqual(w['right']['solo_min_digit_N'][4],.049)

    def test_short_native_replay_rejects_invented_motion(self):
        m = model()
        m.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
        g = m.geom('bandage').id
        m.geom_priority[g],m.geom_condim[g] = 2,6
        m.geom_friction[g] = [.8,.004,.003]
        z = {k:v[:130].copy() if isinstance(v,np.ndarray) else v for k,v in trace(m).items()}
        z['q'][:,1],z['q'][:,3] = -.001,.001
        z['v'][:,-3:] = [.3,.5,.7]
        for i,k in enumerate(EVENTS):
            z[k+'_start'] = .01*(i+1)
        r = audit(m,z)
        json.dumps(r,allow_nan=False)
        self.assertEqual(r['hand_contact_dimensions'],[6])
        self.assertIn('right_continuous_free_span',r['failures'])
        self.assertNotIn('wrench',r['failures'])
        self.assertGreater(r['moment_balance_error_Nm'],r['moment_tolerance_Nm'])
        self.assertTrue({'integration','dynamics','left_duration','right_duration'}<=set(r['failures']))
        r.update(self.windows())
        self.assertNotIn('right_little_cone',_gates(r))
        r['right']['solo_peak_cone'][4] = .951
        self.assertIn('right_little_cone',_gates(r))
        z['applied'][51,-2] = .0001
        with self.assertRaisesRegex(ValueError,'torque'):
            audit(m,z)


if __name__ == '__main__':
    unittest.main()
