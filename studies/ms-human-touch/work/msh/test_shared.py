"""Fault injection at contact and transfer boundaries, at both solver clocks."""
import json
import unittest

import mujoco as mj
import numpy as np

if __package__:
    from .shared_audit import audit, metrics, check, previous, LIMITS
    from .test_transfer import model, trace
else:
    from shared_audit import audit, metrics, check, previous, LIMITS
    from test_transfer import model, trace


class SharedTest(unittest.TestCase):
    def test_first_and_last_contact_and_overlap(self):
        for hz in (2000,4000):
            t = np.arange(hz*2)/hz
            e = dict(lift=hz//4,hold=hz//2,reshift=hz*3//2)
            e['return'] = hz
            a, b = e['lift'], e['reshift']+hz//5
            raw,speed,cone = np.zeros((3,len(t),2,6))
            raw[:hz//2,1,0] = raw[hz+5:,1,0] = .1
            raw[a:b,0,4] = .05
            raw[[a-1,b],0,4] = .01
            cone[a-1:b+1,0,4] = .6
            cone[[a-1,b],0,4] = 1.
            speed[a-1:b+1,0,4] = .001
            met = metrics(t,e,raw,speed,cone)
            self.assertEqual(check(met,t,e,cone,cone),[])
            json.dumps(met,allow_nan=False)
            over = cone.copy()
            loads = raw.copy()
            loads[:hz//8,0,4] = .1
            over[:hz//8,0,4] = 1.
            spike = metrics(t,e,loads,speed,over)
            self.assertIn('bounded_closing_and_release',check(spike,t,e,over,over))
            self.assertEqual(met['all']['weak_saturated_steps'],2)
            self.assertEqual(met['closing']['loaded_steps'],0)
            self.assertEqual(met['donor']['weak_saturated_steps'],1)
            self.assertEqual(met['bimanual']['saturated_steps'],2)
            self.assertAlmostEqual(met['receive']['start_s'],t[hz+5])
            self.assertAlmostEqual(met['carry']['slip_mm'],1.45)
            self.assertAlmostEqual(met['all']['slip_mm'],1.45+2./hz)
            self.assertEqual(met['all']['loaded_peak_cone'],.6)
            self.assertEqual(met['all']['peak_cone'],1.)
            self.assertEqual(met['last_touch_s'],t[b])
            cone[[a,b-1],0,4] = LIMITS['saturated_at']
            met = metrics(t,e,raw,speed,cone)
            self.assertIn('right_little_margin',check(met,t,e,cone,cone))
            self.assertEqual(met['lift']['loaded_saturated_steps'],1)
            self.assertEqual(met['receive']['loaded_saturated_steps'],1)
            raw[a+3:a+6,0,4] = 0.
            raw[a+6,0,4] = .049
            met = metrics(t,e,raw,speed,cone)
            self.assertIn('right_little_engaged',check(met,t,e,cone,cone))
            self.assertAlmostEqual(met['carry']['longest_gap_s'],3./hz)
            self.assertAlmostEqual(met['carry']['longest_underload_s'],4./hz)

    def test_free_hand_requires_all_fingers(self):
        from unittest.mock import patch
        for side,channel in [('right',1),('left',4)]:
            for field,value in [('min_normal_N',.049),('peak_cone',.951)]:
                t = np.arange(4000)/2000
                raw,speed,cone = np.zeros((3,len(t),2,6))
                raw[:,:,4] = .1
                e = dict(lift=500,hold=1000,reshift=3000)
                e['return'] = 2000
                report = {k:dict(free_span=dict(min_normal_N=[.1]*5,peak_cone=[.82]*5))
                          for k in ('right','left')}
                report[side]['free_span'][field][channel]=value
                report['failures'] = []
                with patch.object(previous,'audit',return_value=(report,t,e,raw,speed,cone)):
                    r=audit(None,dict(t=t,cone_ratio=cone))
                self.assertEqual(r['failures'],[side+'_all_digit_independent_reserve'])

    def test_native_replay_rejects_fabricated_ratios(self):
        m = model()
        m.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
        g = m.geom('bandage').id
        m.geom_priority[g],m.geom_condim[g] = 2,6
        m.geom_friction[g] = [.8,.004,.003]
        z = {k:v[:340].copy() if isinstance(v,np.ndarray) else v for k,v in trace(m).items()}
        z['q'][:,1],z['q'][:,3] = -.001,.001
        z['v'][:,-3:] = [.3,.5,.7]
        for i,k in enumerate(previous.EVENTS):
            z[k+'_start'] = .01*(i+1)
        r = audit(m,z)
        self.assertIn('dynamics',r['failures'])
        self.assertIn('cone_replay',r['failures'])
        self.assertGreater(r['shared']['little_cone_replay_error'],.01)
        z['cone_ratio'][-1,1,1] = np.nan
        with self.assertRaisesRegex(ValueError,'cone_ratio'):
            audit(m,z)


if __name__ == '__main__':
    unittest.main()
