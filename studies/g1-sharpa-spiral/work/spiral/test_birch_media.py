"""Regression tests for RMS, unsampled peaks, post-cut continuity and video timing."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import birch_body_movie as body
import birch_compare as posture
import birch_focus as focus
import birch_movie as movie
from test_willow_media import report as previous


def report():
    info = dict(previous(),baseline=movie.BASE,coarse_full_rms_change_pct=-12.5)
    p = info['pairs'][0]
    p['hold_limits'].update(cdi0_first_N=.19,cdi0_peak=17000.)
    return info


def follow_data():
    series = np.zeros((16001,9))
    series[:,5:7] = [170.,155.]
    series[:,7] = np.arange(16001)/5000.
    series[10249,7],series[15751,7] = -20.,20.
    series[10250,:3] = [-1.,2.,3.]
    series[15750,:3] = [2.,1.,-.5]
    windows = np.diff(series[10250:15751,[7,4,3,0]],axis=0)
    d = np.r_[0.,np.linalg.norm(windows,axis=1).cumsum()]
    ref = dict(start_s=20.5,end_s=31.5,samples=5501,windows=5351,
               min_window_travel_deg=round((d[150:]-d[:-150]).min(),7),
               min_normal_N_LR=[170.,155.],pelvis_roll_range_deg=1.1,
               knee_range_deg_LR=[2.,3.5],waist_yaw_roll_pitch_range_deg=[0.,0.,3.])
    return series, ref


class Handoff(unittest.TestCase):
    def test_rms_peak_and_previous_force_limit(self):
        data = report()
        p = data['pairs'][0]
        p['after_touchdown']['events'][0]['first_N'] = p['after_index_onset']['first_N'] = .17
        values = movie.deltas(data)
        self.assertGreater(values['index_touchdown'][0]['change_pct'],0.)
        self.assertAlmostEqual(values['full_rms_change_pct'][0],-12.5)
        self.assertEqual(values['native_handoff'][0]['after']['peak'],14000.)
        p['hold_limits']['cdi0_first_N'] = .17
        with self.assertRaisesRegex(ValueError,'coarse index force'):
            movie.deltas(data)

    def test_rms_peak_and_impulses_all_bound(self):
        bad=report()
        bad['pairs'][0]['after']['left_stats']['full']=80.
        bad['coarse_full_rms_change_pct']=0.
        with self.assertRaisesRegex(ValueError,'RMS did not drop'):
            movie.deltas(bad)
        bad=report()
        bad['pairs'][0]['after_native']['peak']=16000.
        bad['coarse_peak_change_pct']=0.
        with self.assertRaisesRegex(ValueError,'peak did not drop'):
            movie.deltas(bad)
        with self.assertRaisesRegex(ValueError,'RMS change'):
            movie.deltas(dict(report(),coarse_full_rms_change_pct=-10.))
        for i,key in enumerate(('mpm2','lrck2')):
            for ms in (10,20):
                bad = report()
                field = f'impulse_{ms}ms_mNs'
                p = bad['pairs'][i]
                p['hold_limits'][key+'_'+field] = p['after_index_onset'][field]
                with self.assertRaisesRegex(ValueError,'impulse limit'):
                    movie.deltas(bad)

    def test_badges_bind_to_whole_hand(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            dest = root/'trial_verified'
            dest.mkdir()
            data = report()
            (root/'trial_birch.json').write_text(json.dumps(data))
            item = dict(trial='trial',baseline=movie.BASE,displayed_dt_ms=.50,**movie.deltas(data))
            (dest/'grip_checks.json').write_text(json.dumps(item))
            transfer = dest/'transfer_checks.json'
            item.update(before_left_index_mm=[.09,.09],after_left_index_mm=[.091,.081],
                        before_full_rms_rad_s3=[80.,80.],after_full_rms_rad_s3=[70.,70.])
            transfer.write_text(json.dumps([item]))
            movie.verify_badges(root,'trial',True)
            item['after_full_rms_rad_s3'][0] += .1
            transfer.write_text(json.dumps([item]))
            with self.assertRaisesRegex(ValueError,'RMS table'):
                movie.verify_badges(root,'trial',True)

    def test_badge_width(self):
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
        self.assertIn('70.000',lines)
        self.assertIn('14000',lines)

    def test_focus_keeps_both_rms_clocks(self):
        info = dict(full_rms_hz=500, full_rms_window_s=[0.,32.],
                    grids=[dict(full_rms_change_pct=-12.5,before=dict(full_rms_rad_s3=80.),
                                after=dict(full_rms_rad_s3=70.)) for _ in range(2)])
        focus.rms_row(Mock(),info)
        with self.assertRaisesRegex(ValueError,'clock'):
            focus.rms_row(Mock(),dict(info,full_rms_hz=4000))
        info['grids'][1]['after']['full_rms_rad_s3'] += .05
        with self.assertRaisesRegex(ValueError,'comparison'):
            focus.rms_row(Mock(),info)


class Recovery(unittest.TestCase):
    def test_pitch_interval_bound_to_both_trajectories(self):
        tables={'key_birch':dict(case='key',baseline=movie.BASE,passed=True,pairs=[
            None,dict(before=dict(sha256='A'),after=dict(sha256='B'))])}
        with TemporaryDirectory() as folder:
            root=Path(folder)
            for key,angle,digest in ((movie.BASE,0.,'A'),('key',.8,'B')):
                q=np.zeros((16001,len(posture.Q)))
                q[:,3]=1.
                q[posture.HIGH,21]=np.deg2rad(angle)
                file=root/(key+'_body.npz')
                case=key+'Half'
                np.savez(file,**{case+'_q':q,case+'_sha256':digest})
                row=dict(case=case,dt_ms=.25,sha256=digest)
                tables[key+'_body']=dict(case=key,passed=True,sample_hz=500,
                                          sha256=posture.digest(file),pairs=[None,row])
            def span(value):
                return dict(start_s=22.9,end_s=23.45,waist_yaw_roll_pitch_range_deg=[0.,0.,value])
            row['before_follow']=dict(sha256='A',setdown=span(0.))
            row['follow']=dict(start_s=20.5,end_s=31.5,pelvis_roll_range_deg=0.,
                               knee_range_deg_LR=[0.,0.],waist_yaw_roll_pitch_range_deg=[0.,0.,.8],
                               setdown=span(.8))
            with patch.object(posture,'ROOT',root), patch.object(posture,'read',tables.__getitem__):
                info,_=posture.records('key')
                self.assertEqual(info['setdown_s'],[22.9,23.45])
                self.assertAlmostEqual(info['records'][1]['setdown_pitch_deg'],.8)
                row['before_follow']['setdown']=span(.04)
                with self.assertRaises(AssertionError):
                    posture.records('key')

    def test_follow_checks_every_window_and_endpoints(self):
        series,ref = follow_data()
        received = body.follow_trace(series,ref)
        self.assertEqual((received['first_tick'],received['last_tick']),(10250,15750))
        self.assertEqual(received['windows'],5351)
        for k in (10250,15750):
            bad=series.copy()
            bad[k,6]-=1.
            with self.assertRaises(AssertionError):
                body.follow_trace(bad,ref)
        series[12000:12160,7]=series[12000,7]
        with self.assertRaises(AssertionError):
            body.follow_trace(series,ref)

    def test_posture_half_speed_all_ticks_and_full_resolution_graph(self):
        ticks=posture.TICKS
        self.assertEqual(len(ticks),550)
        np.testing.assert_array_equal(ticks,np.arange(10250,15750,10))
        q=np.zeros((16001,len(posture.Q)))
        q[:,3]=1.
        q[10251,21]=np.deg2rad(2.)
        q[15750,10]=np.deg2rad(24.)
        a=posture.angles_deg(q)
        g=posture.pitch_graph(a,2.)
        self.assertEqual((g[0],g[1],g[-1]),((0,0),(0,-30),(310,0)))
        self.assertAlmostEqual(a[15750,1],24.)
        with self.assertRaisesRegex(ValueError,'clipped'):
            posture.pitch_graph(a,1.)
        panels=[Image.new('RGB',(posture.W,posture.H),c) for c in ('gold','teal')]
        for k in ticks[[0,-1]]:
            frame=posture.draw_frame(k,panels,[(a,None)]*2,[g,g],2.)
            self.assertEqual(frame.size,(1920,1080))
            for x,panel in zip(posture.LEFT,panels):
                region=frame.crop((x,posture.TOP,x+panel.width,posture.TOP+panel.height))
                self.assertEqual(region.tobytes(),panel.tobytes())
        q[100,3]=0.
        with self.assertRaisesRegex(ValueError,'posture samples'):
            posture.angles_deg(q)


if __name__ == '__main__':
    unittest.main()
