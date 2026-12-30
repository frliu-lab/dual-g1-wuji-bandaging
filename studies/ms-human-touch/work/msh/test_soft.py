"""Regression checks for release transients, motion windows and the comparator."""
import copy
import hashlib
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

if __package__:
    from . import soft_audit as soft
else:
    import soft_audit as soft


def sample(hz):
    t = np.arange(hz+1)/hz
    events = dict(lift=.1,hold=.15,solo=.2,reshift=.6,rewithdraw=.8,final=.9)
    events['return'] = .4
    v = np.zeros((len(t),90))
    v[:,20] = np.sin(2*np.pi*5*t)
    v[:,83] = 2*v[:,20]
    v[:,[19,42,61,84]] = 100.
    raw, slip, cone = np.zeros((3,len(t),2,6))
    raw[:,0,4] = .5
    raw[:,1,0] = .2
    slip[:,0,1] = .001
    cone[:,0,4] = .75
    trace = dict(t=t, v=v, raw=raw, slip_speed=slip, cone_ratio=cone)
    return trace, events


def report(z,e,hz):
    idx = {k:round(s*hz) for k,s in e.items()}
    shared = soft.previous.metrics(z['t'],idx,z['raw'],z['slip_speed'],z['cone_ratio'])
    return dict(steps=len(z['t']), events_s=e, dt_s=1./hz, shared=shared,
                whole_trace_surface_slip_mm=(z['slip_speed'].sum(axis=0)*1000./hz).tolist(),
                failures=[])


class SoftTest(unittest.TestCase):
    def test_weak_first_and_last_samples_on_both_clocks(self):
        for hz in (2000,4000):
            z,e = sample(hz)
            for j in (0, -1, round(hz*e['reshift'])):
                z['raw'][j,0,4] = 1.e-12
                z['cone_ratio'][j,0,4] = soft.LIMITS['saturated_at']
                z['slip_speed'][j,0,4] = .002
            r = report(z,e,hz)
            a = soft._summary(z,r,hz)
            self.assertEqual(a['logged_saturated_steps'],3)
            for phase,n in [('closing',1),('unloading',2),('whole',3),('lift',0)]:
                m = a['r5'][phase]
                self.assertEqual(m['saturated_steps'],n)
                self.assertAlmostEqual(m['duration_ms'],1000.*n/hz)
                self.assertAlmostEqual(m['slip_mm'],2.*n/hz)
            z['cone_ratio'][:,0,4] = .99
            hide = soft._summary(z,r,hz)
            self.assertIn('right_little_full_replay',soft.failures(hide,a))
            self.assertNotIn('right_little_full_log',soft.failures(hide,a))

    def test_bandwidth_hand_order_and_boundaries(self):
        values = []
        for hz in (2000,4000):
            z,e = sample(hz)
            m = soft.motion(z['v'],hz,e)
            self.assertEqual(m['closing']['steps'],round(.1*hz))
            self.assertEqual(m['unloading']['steps'],round(.2*hz))
            self.assertEqual(m['whole']['right']['peak_speed_rad_s'],1.)
            self.assertEqual(m['whole']['left']['peak_speed_rad_s'],2.)
            for window in m.values():
                r,l,b = [window[h]['rms_jerk_rad_s3'] for h in ('right','left','both')]
                self.assertAlmostEqual(r*2,l)
                self.assertAlmostEqual(np.hypot(r,l)/np.sqrt(2),b)
            # The middle of this trace has a sinusoidal velocity. Its second
            # derivative has a known Gaussian attenuation at the same physical
            # frequency on both clocks. Filtering each window would bias this.
            w = 2*np.pi*5
            theory = w*w*np.exp(-.5*(.020*w)**2)/np.sqrt(2*22)
            value = m['unloading']['right']['rms_jerk_rad_s3']
            self.assertAlmostEqual(value,theory,delta=.001*theory)
            values.append(value)
        self.assertAlmostEqual(*values, delta=.0001*values[0])

    def test_strict_comparison_and_inherited_failures(self):
        hz = 2000
        z,e = sample(hz)
        r = report(z,e,hz)
        a = soft._summary(z,r,hz)
        self.assertCountEqual(soft.failures(a,a),['right_index_slip_lower','whole_hand_jerk_lower'])
        ref = copy.deepcopy(a)
        ref['motion']['whole']['both']['rms_jerk_rad_s3'] += .01
        ref['right_index_slip_mm'] += .01
        self.assertEqual(soft.failures(a,ref),[])
        z['cone_ratio'][-1,0,4] = 1.
        r['failures'].append('collision')
        m = SimpleNamespace(opt=SimpleNamespace(timestep=1./hz))
        with patch.object(soft.previous,'audit',return_value=r), \
             patch.object(soft,'baseline',return_value=(ref,'digest')) as baseline:
            out = soft.audit(m,z)
            baseline.assert_called_once_with(hz)
        self.assertCountEqual(out['failures'],['collision','right_little_full_log'])
        self.assertEqual(out['soft']['baseline_sha256'],'digest')
        json.dumps(out['soft'], allow_nan=False)

    def test_reject_modified_reference_and_clock(self):
        hz = 2000
        z,e = sample(hz)
        r = report(z,e,hz)
        fp = io.BytesIO()
        np.savez(fp,**z)
        data = fp.getvalue()
        digest = hashlib.sha256(data).hexdigest()
        row = dict(hz=hz, events=dict(trace_sha256=digest), failures=[], audit=r)
        doc = dict(failures=[],trials=[row],limits=soft.LIMITS)
        folder = MagicMock()
        path = folder.__truediv__.return_value
        path.read_text.return_value = json.dumps(doc)
        path.open.side_effect = [io.BytesIO(data), io.BytesIO(data+b'x')]
        with patch.object(soft,'BASELINE',folder):
            ref, sha = soft.baseline(hz)
            self.assertEqual(sha,digest)
            self.assertAlmostEqual(ref['right_index_slip_mm'],(hz+1)/hz)
            with self.assertRaisesRegex(ValueError,'Changed'):
                soft.baseline(hz)
            with self.assertRaisesRegex(ValueError,'compatible'):
                soft.baseline(4000)
        z['t'][30] += .000001
        with self.assertRaisesRegex(ValueError,'clock'):
            soft._summary(z,r,hz)


if __name__=='__main__':
    unittest.main()
