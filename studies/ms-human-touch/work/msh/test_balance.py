"""Regression and fault-injection tests for ten-finger native-step accounting."""
import copy
import hashlib
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

if __package__:
    from . import balance_audit as audit
else:
    import balance_audit as audit


def fixture(hz):
    n = hz+1
    starts = {k:(i+1)*.06 for i,k in enumerate(audit.native.EVENTS)}
    rows = {k+'_start':v for k,v in starts.items()}
    raw, cone = np.zeros((2,n,2,6))
    raw[:,:,:5] = .1
    cone[:,:,:5] = .6
    v = np.zeros((n,90))
    v[:,20] = np.sin(np.arange(n)*2*np.pi*5/hz)
    z = dict(t=np.arange(n)/hz, raw=raw, cone_ratio=cone, v=v, **rows)
    motion = audit.soft.motion(v,hz,starts)
    return z, starts, motion


class BalanceAuditTest(unittest.TestCase):
    def test_every_weak_contact_and_last_sample(self):
        for hz in (2000,4000):
            raw, cone = np.zeros((2,6,2,6))
            # Three ticks on one digit, two on another. They overlap on
            # exactly one tick. The last digit only touches at the last tick.
            raw[:3,0,0] = [.00001,.8,.00001]
            raw[2:4,1,2] = [1.,1.]
            raw[-1,0,4] = 1.e-12
            raw[:,1,5] = 3.  # Palm is not a sixth digit.
            cone[raw>0] = audit.LIMITS['saturated_at']
            w = audit.window(raw,cone,hz)
            self.assertEqual(w['saturated_steps'], [[3,0,0,0,1],[0,0,2,0,0]])
            self.assertEqual(w['weak_saturated_steps'][0], [2,0,0,0,1])
            self.assertAlmostEqual(w['load_Ns'][0][0],.80002/hz)
            self.assertAlmostEqual(w['total_load_Ns'],(2.80002+1.e-12)/hz)
            self.assertAlmostEqual(w['max_run_ms'],3000./hz)
            self.assertAlmostEqual(w['longest_any_ms'],4000./hz)
            self.assertAlmostEqual(w['any_ms'],5000./hz)
            self.assertAlmostEqual(w['finger_ms'],6000./hz)
            self.assertEqual(w['longest_ms'][0][4],1000./hz)
            self.assertEqual(w['unloaded_ratio_steps'],0)
            json.dumps(w,allow_nan=False)

    def test_disjoint_phases_preserve_global_runs(self):
        for hz in (2000,4000):
            z,e,v = fixture(hz)
            cone = z['cone_ratio']
            i=round(e['lift']*hz)
            cone[i-1:i+2,1,1] = 1.
            cone[-1,0,0] = 1.
            a=audit.metrics(z['raw'],cone,hz,e,v)
            spans=a['phases']
            self.assertEqual(spans['closing']['saturated_steps'][1][1],1)
            self.assertEqual(spans['lift']['saturated_steps'][1][1],2)
            self.assertEqual(spans['left_hold']['saturated_steps'][0][0],1)
            self.assertEqual(sum(w['steps'] for w in spans.values()),hz+1)
            self.assertEqual(a['whole']['max_run_ms'],3000./hz)
            for key in ('any_ms','finger_ms','total_load_Ns'):
                self.assertAlmostEqual(sum(w[key] for w in spans.values()),a['whole'][key])
            self.assertEqual(a['lift_peak'],.6)
            bad=dict(e,hold=e['lift'])
            with self.assertRaisesRegex(ValueError,'overlapping'):
                audit.metrics(z['raw'],cone,hz,bad,v)

    def test_one_step_replay_or_log_failure_is_not_improvement_clearance(self):
        z,e,v=fixture(2000)
        base=audit.metrics(z['raw'],z['cone_ratio'],2000,e,v)
        base['logged_lift_peak']=base['lift_peak']
        cur=copy.deepcopy(base)
        cur['logged_whole']=copy.deepcopy(cur['whole'])
        self.assertTrue(audit.compare(cur,base)['improvement_failures'])
        for key in ('finger_ms','total_load_Ns'):
            base['whole'][key]=100.
        base['lift_peak']=base['logged_lift_peak']=.7
        base['rms_jerk_rad_s3']['closing']['both']+=1.
        clean=audit.compare(cur,base)
        self.assertTrue(clean['all_ten_clear'] and clean['stage_improved'])
        z['raw'][-1,1,4]=1.e-12
        z['cone_ratio'][-1,1,4]=1.
        for key,source in [('whole','replay'),('logged_whole','log')]:
            other=copy.deepcopy(cur)
            other[key]=audit.window(z['raw'],z['cone_ratio'],2000)
            result=audit.compare(other,base)
            self.assertEqual(result['strict_failures'],['left_little_saturation_'+source])
            self.assertTrue(result['stage_improved'])
            self.assertFalse(result['all_ten_clear'])
        # A padded zero normal value must not suppress a logged saturation.
        z['raw'][-1,1,4]=0.
        cur['logged_whole']=audit.window(z['raw'],z['cone_ratio'],2000)
        self.assertIn('unloaded_ratio_log',audit.compare(cur,base)['strict_failures'])
        z['cone_ratio'][0,1,3]=np.nan
        with self.assertRaisesRegex(ValueError,'Invalid'):
            audit.window(z['raw'],z['cone_ratio'],2000)

    def test_verified_baseline_hash_events_and_motion(self):
        z,e,v=fixture(2000)
        fp=io.BytesIO()
        np.savez(fp,**z)
        data=fp.getvalue()
        sha=hashlib.sha256(data).hexdigest()
        body=dict(steps=len(z['t']),events_s=e,dt_s=.0005,hand_order=list(audit.SIDES),
                  channels=[*audit.DIGITS,'palm'],failures=[],
                  soft=dict(current=dict(motion=v,r5=dict(lift=dict(peak_cone=.6)))))
        row=dict(hz=2000,audit=body,events=dict(trace_sha256=sha),failures=[])
        doc=dict(trials=[row],limits=audit.LIMITS,failures=[])
        folder=MagicMock()
        path=folder.__truediv__.return_value
        path.read_text.side_effect=lambda **kw:json.dumps(doc)
        path.open.side_effect=[io.BytesIO(x) for x in (data,data+b'x',data,data)]
        with patch.object(audit,'BASELINE',folder):
            ref,digest=audit.baseline(2000)
            self.assertEqual(digest,sha)
            self.assertEqual(ref['lift_peak'],ref['logged_lift_peak'])
            with self.assertRaisesRegex(ValueError,'Changed'):
                audit.baseline(2000)
            v['closing']['right']['rms_jerk_rad_s3']+=.1
            with self.assertRaisesRegex(ValueError,'Inconsistent'):
                audit.baseline(2000)
            e['lift']+=.001
            with self.assertRaisesRegex(ValueError,'Mismatched'):
                audit.baseline(2000)
            with self.assertRaisesRegex(ValueError,'compatible'):
                audit.baseline(4000)

    def test_inherited_gate_failures_survive_aggregation(self):
        z,e,v=fixture(2000)
        r=dict(events_s=e,soft=dict(current=dict(motion=v)),failures=['collision'])
        base=audit.metrics(z['raw'],z['cone_ratio'],2000,e,v)
        base['logged_lift_peak']=base['lift_peak']
        m=SimpleNamespace(opt=SimpleNamespace(timestep=.0005))
        z['cone_ratio'][0,0,3]=1.
        with patch.object(audit,'baseline',return_value=(base,'digest')), \
             patch.object(audit,'_inherited',return_value=(r,z['raw'],z['cone_ratio'])):
            out=audit.audit(m,z)
        self.assertEqual(out['balance']['inherited_failures'],['collision'])
        self.assertFalse(out['balance']['stage_improved'])
        self.assertIn('right_ring_saturation_replay',out['failures'])
        self.assertIn('right_ring_saturation_log',out['failures'])
        self.assertIn('collision',out['failures'])
        json.dumps(out,allow_nan=False)


if __name__=='__main__':
    unittest.main()
