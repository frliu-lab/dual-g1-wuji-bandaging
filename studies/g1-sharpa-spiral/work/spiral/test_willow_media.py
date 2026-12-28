"""Test the native fourth handoff and its 25 Hz full-body captions."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

import willow_body_movie as body
import willow_focus as focus
import willow_movie as movie
from test_cedar_media import contact, report as previous


def report():
    data = dict(previous(),baseline=movie.BASE)
    for p,hz in zip(data['pairs'],movie.RATES,strict=True):
        p['hold_limits'].update(mpm2_left_mm=.094,mpm2_impulse_10ms_mNs=2.6,mpm2_impulse_20ms_mNs=5.2)
        # The coarse first force improves even though integrated impulse grows a little.
        _, touch, event = contact(hz,.10 if hz == 2000 else .16,.25)
        p['after_touchdown'], p['after_index_onset'] = touch,event
    return data


def handoff_data():
    spans = [[6.134,6.42],[7.946,8.196],[10.048,10.424],[11.988,12.236]]
    stages = ['左手持卷']*800
    rows = []
    for n, (s,e) in enumerate(spans):
        rows.append(dict(overlap_s=[s,e],duration_ms=round(1000*(e-s))))
        for i in range(800):
            if s <= i/25 <= e:
                stages[i] = f'第 {n+1} 次交接'
    return dict(stages=stages,winding=dict(overlap_s=spans)), rows


class HandMedia(unittest.TestCase):
    def test_force_and_native_jerk_are_distinct_from_impulse(self):
        data = movie.deltas(report())
        a,b = data['index_touchdown']
        self.assertLess(a['change_pct'],0.)
        self.assertGreater(b['change_pct'],0.)
        self.assertAlmostEqual(a['after']['first_N'],.1)
        self.assertEqual(data['native_handoff'][0]['after']['peak'],14000.)
        row = data['left_index_impulse'][0]
        self.assertGreater(row['after']['impulse_10ms_mNs'],row['before']['impulse_10ms_mNs'])
        self.assertEqual(row['after']['samples_10ms'],20)

    def test_false_gain_wrong_event_or_clock(self):
        data = report()
        p = data['pairs'][0]
        p['after_touchdown']['events'][0]['first_N'] = p['after_index_onset']['first_N'] = .15
        with self.assertRaisesRegex(ValueError,'coarse first'):
            movie.deltas(data)
        data = report()
        p = data['pairs'][0]
        p['after_native']['peak'] = p['before_native']['peak']
        data['coarse_peak_change_pct'] = 0.
        with self.assertRaisesRegex(ValueError,'coarse fourth'):
            movie.deltas(data)
        for k,v in (('first_N',.095),('start_s',11.9),('hz',4000),('samples_10ms',19)):
            data = report()
            data['pairs'][0]['after_index_onset'][k] = v
            with self.assertRaises(ValueError):
                movie.deltas(data)

    def test_impulses_and_slip_against_historical_limits(self):
        for i,prefix in ((0,'mpm2_'),(1,'lrck2_')):
            for field in ('impulse_10ms_mNs','impulse_20ms_mNs'):
                data = report()
                p = data['pairs'][i]
                p['hold_limits'][prefix+field] = p['after_index_onset'][field]
                with self.assertRaisesRegex(ValueError,'impulse limit'):
                    movie.deltas(data)
        data = report()
        p = data['pairs'][1]
        p['after']['path_mm'][4] = .093
        movie.deltas(data)
        p['after']['path_mm'][4] = .094
        with self.assertRaisesRegex(ValueError,'slip limit'):
            movie.deltas(data)

    def test_transfer_metadata_bound_to_coarse_load_and_peak(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            data = report()
            (root/'trial_willow.json').write_text(json.dumps(data))
            dest = root/'trial_verified'
            dest.mkdir()
            item = dict(trial='trial',baseline=movie.BASE,displayed_dt_ms=.50,**movie.deltas(data))
            grip = dest/'grip_checks.json'
            grip.write_text(json.dumps(item))
            transfer = dest/'transfer_checks.json'
            item.update(before_left_index_mm=[.09,.09],after_left_index_mm=[.091,.081])
            transfer.write_text(json.dumps([item]))
            movie.verify_badges(root,'trial',True)
            item['native_handoff'][0]['after']['peak'] -= 1.
            transfer.write_text(json.dumps([item]))
            with self.assertRaisesRegex(ValueError,'coarse badge'):
                movie.verify_badges(root,'trial',True)

    def test_space_for_peak_and_first_force(self):
        draw = Mock()
        movie.badge(draw,report(),324,53)
        right = 300
        lines = []
        for call in draw.text.call_args_list:
            (x,y),text = call.args
            lines.append(text)
            a,b,c,d = call.kwargs['font'].getbbox(text,anchor=call.kwargs['anchor'])
            self.assertGreaterEqual(x+a-right,2,text)
            self.assertGreater(y+b,26)
            self.assertLess(y+d,82)
            right = x+c
        self.assertLess(right,1110)
        self.assertIn('0.1000',lines)
        self.assertIn('14000',lines)

    def test_reject_wrong_peak_in_focus(self):
        info = dict(grids=[dict(peak_change_pct=-12.5,
                                before=dict(native=dict(peak=16000.)),
                                after=dict(native=dict(peak=14000.))) for _ in range(2)])
        focus.footer(Mock(),info)
        info['grids'][1]['after']['native']['peak'] += 1.
        with self.assertRaisesRegex(ValueError,'wrong jerk'):
            focus.footer(Mock(),info)


class BodyMedia(unittest.TestCase):
    def test_measured_handoffs_not_rounded_to_frames(self):
        info,rows = handoff_data()
        labels = body.stage_labels(info,rows)
        self.assertIn('第 4 次交接',labels[300])
        self.assertIn('248 ms',labels[300])
        self.assertIn('已交接 3 次',labels[299])
        self.assertIn('已交接 4 次',labels[306])
        self.assertEqual(labels[:140],info['stages'][:140])
        self.assertEqual(labels[340:],info['stages'][340:])
        rows[3]['duration_ms'] = 240
        with self.assertRaisesRegex(ValueError,'durations'):
            body.stage_labels(info,rows)

    def test_500_hz_scissors_reach(self):
        series = np.zeros((16001,9))
        series[:,5:7] = [145.,175.]
        series[7901,7] = -3.
        series[10250,1:3] = [1.,2.]
        series[10251,7] = 8.
        bridge = dict(start_s=15.8,end_s=20.5,samples=2351,pelvis_roll_range_deg=3.,
                      waist_yaw_roll_pitch_range_deg=[0.,0.,0.],knee_range_deg_LR=[1.,2.],
                      min_normal_N_LR=[145.,175.])
        receipt = body.reach_trace(series,bridge)
        self.assertEqual(receipt['sha256'],body.fingerprint(series[7900:10251]))
        series[7901,7] = 0.
        with self.assertRaises(AssertionError):
            body.reach_trace(series,bridge)

    def test_body_cannot_use_another_trial(self):
        info = dict(displayed_dt_ms=.25,simulation_sha256='one')
        report = dict(case='test',passed=True,sample_hz=500,
                      pairs=[None,dict(case='testHalf',dt_ms=.25,sha256='other')])
        with patch.object(body.replay,'prepare',return_value=(None,info,None,None)), \
                patch.object(body,'read',return_value=report), \
                self.assertRaisesRegex(ValueError,'recording mismatch'):
            body.prepare('test',None)


if __name__ == '__main__':
    unittest.main()
