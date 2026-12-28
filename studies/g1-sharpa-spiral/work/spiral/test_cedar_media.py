"""Regression checks for native impulses, unsampled slip and body/human alignment."""
from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw

import cedar_body_movie as body
import cedar_focus as focus
import cedar_movie as movie
from hemlock_evidence import contact_events
from iris_motion import onset
from test_iris_media import sample
from test_larch_media import report as previous


def contact(hz,first,load):
    trace,i = sample(hz,first)
    trace[i:,3] = -.001
    trace[i+1:,1] = load
    summary = contact_events(trace,hz)
    return trace,summary,onset(trace,hz,summary)


def report():
    data = dict(previous(),baseline=movie.BASE)
    for pair,hz in zip(data['pairs'],movie.RATES,strict=True):
        for role,load in zip(movie.ROLES,(.24,.23),strict=True):
            _,summary,entry = contact(hz,.15,load)
            pair[role+'_touchdown'] = summary
            pair[role+'_index_onset'] = entry
        pair['after']['path_mm'][1] = 4.01  # independent right-index change
        pair['before']['gap_mm'] = .0653
        pair['after']['gap_mm'] = .0652
        pair['after_solver_gap_mm'] = .06517
        pair['hold_limits'] = dict(lrck2_gap_mm=.0651,lrck2_solver_gap_mm=.0651,
                                   lrck2_impulse_10ms_mNs=2.6,lrck2_impulse_20ms_mNs=5.2)
    return data


class CedarMedia(unittest.TestCase):
    def test_impulses_are_not_first_force_or_sampled_at_500_hz(self):
        data = movie.deltas(report())
        self.assertEqual(data['index_slip_window_s'],[5.6,13.56])
        self.assertEqual(data['left_index_slip'][1]['after_mm'],.081)
        self.assertEqual(data['index_touchdown'][1]['change_pct'],0.)
        for hz,row in zip(movie.RATES,data['left_index_impulse'],strict=True):
            for ms in (10,20):
                k = f'impulse_{ms}ms_mNs'
                n = ms*hz//1000
                self.assertLess(row['after'][k],row['before'][k])
                self.assertEqual(row['after'][f'samples_{ms}ms'],n)
                self.assertAlmostEqual(row['after'][k],(.15+.23*(n-1))*1000./hz)

    def test_historical_clearance_and_fine_limits(self):
        data = report()
        pair = data['pairs'][1]
        # Current vs mpm2 can be negative. The prior floor must still hold.
        self.assertLess(movie.deltas(data)['solver_gap_change_um'][1],0.)
        pair['after_index_onset']['impulse_20ms_mNs'] = 5.
        movie.deltas(data)
        pair['after_index_onset']['impulse_20ms_mNs'] = 5.2
        with self.assertRaises(ValueError):
            movie.deltas(data)
        data = report()
        data['pairs'][0]['after']['gap_mm'] = .0651
        with self.assertRaises(ValueError):
            movie.deltas(data)

    def test_window_ends_are_exclusive(self):
        for hz in movie.RATES:
            trace,touch,event = contact(hz,.13,.24)
            t,wave = focus.prior.waveform(trace,hz,touch)
            wave[t==20.] += 1.
            focus.check_impulses(t,wave,event,hz)
            wave[t==10.] += 1.
            with self.assertRaises(ValueError):
                focus.check_impulses(t,wave,event,hz)
            with self.assertRaises(AssertionError):
                focus.check_impulses(t[::2],wave[::2],event,hz)

    def test_reject_false_improvements_and_wrong_clock(self):
        for field in ('impulse_10ms_mNs','impulse_20ms_mNs'):
            data = report()
            p = data['pairs'][0]
            p['after_index_onset'][field] = p['before_index_onset'][field]
            with self.assertRaises(ValueError):
                movie.deltas(data)
        for key,value in (('samples_10ms',20),('samples_20ms',81),('hz',2000),
                          ('start_s',11.90),('first_N',.1),('impulse_10ms_mNs',np.nan)):
            data = report()
            data['pairs'][1]['after_index_onset'][key] = value
            with self.assertRaises(ValueError):
                movie.deltas(data)
        data = report()
        data['pairs'][1]['after']['path_mm'][4] = .09
        with self.assertRaises(ValueError):
            movie.deltas(data)
        for i in range(2):
            data = report()
            p = data['pairs'][i]
            p['after_solver_gap_mm'] = p['hold_limits']['lrck2_solver_gap_mm']
            with self.assertRaises(ValueError):
                movie.deltas(data)

    def test_left_index_native_increment_not_other_digit(self):
        for hz,suffix,pair in zip(movie.RATES,movie.VERSIONS,report()['pairs'],strict=True):
            with TemporaryDirectory() as folder:
                root = Path(folder)
                name = 'test'+suffix
                count = round(7.96*hz)
                log = np.zeros((count,2,6))
                log[1,0] = pair['after']['path_mm']
                np.savez(root/(name+'.npz'),dt=1./hz,slip_log=log,
                         force_stats=(5.6+np.arange(count)/hz)[:,None])
                archive = root/'test_glide.npz'
                np.savez(archive,**{name+'_path':log[:,0]})
                row = movie.native_slip(root,'test',suffix,pair,'after',hz)
                self.assertEqual(row['slip_mm'],pair['after']['path_mm'][4])
                self.assertEqual(row['slip_sha256'],body.fingerprint(log[:,0,4]))
                log[[1,2]] = log[[2,1]]
                np.savez(archive,**{name+'_path':log[:,0]})
                with self.assertRaises(AssertionError):
                    movie.native_slip(root,'test',suffix,pair,'after',hz)

    def test_transfer_and_grip_numbers(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            data = report()
            (root/'trial_cedar.json').write_text(json.dumps(data))
            dest = root/'trial_verified'
            dest.mkdir()
            item = dict(trial='trial',baseline=movie.BASE,displayed_dt_ms=.50,**movie.deltas(data))
            (dest/'grip_checks.json').write_text(json.dumps(item))
            transfer = dest/'transfer_checks.json'
            item.update(before_left_index_mm=[.09,.09],after_left_index_mm=[.091,.081])
            transfer.write_text(json.dumps([item]))
            movie.verify_badges(root,'trial',True)
            item['after_left_index_mm'].reverse()
            transfer.write_text(json.dumps([item]))
            with self.assertRaises(ValueError):
                movie.verify_badges(root,'trial',True)

    def test_badge_does_not_cover_other_labels(self):
        draw = Mock()
        movie.badge(draw,report(),324,53)
        right = 300
        for call in draw.text.call_args_list:
            (x,y),text = call.args
            a,b,c,d = call.kwargs['font'].getbbox(text,anchor=call.kwargs['anchor'])
            self.assertGreaterEqual(x+a-right,2,text)
            self.assertGreater(y+b,26)
            self.assertLess(y+d,82)
            right = x+c
        self.assertLess(right,1110)
        self.assertIn('0.50 ms',draw.text.call_args_list[0].args[1])


class BodyMedia(unittest.TestCase):
    def test_angles_and_arm_match_between_frames(self):
        q = np.zeros((16001,80))
        q[:,3] = 1.
        q[2,21] = .2
        q[20,10] = .3
        q[20,16] = -.1
        q[20,3:5] = (np.cos(.01),np.sin(.01))
        q[20,2] = -.008
        data = dict(body_q=q,q=q[:,body.qidx],body_wrench=np.ones((16001,2,6)),
                    t=np.arange(16001)/500.-5.6)
        values = body.body_signals(data)
        self.assertEqual(values[2,0],np.rad2deg(.2))
        np.testing.assert_array_equal(values[20,1:3],np.rad2deg([.3,-.1]))
        self.assertAlmostEqual(values[20,7],np.rad2deg(.02))
        self.assertEqual(values[20,8],-8.)
        q[3,22] += .1
        with self.assertRaises(AssertionError):
            body.body_signals(data)
        q[3,22] = 0.
        data['body_wrench'][1,1,2] = 0.
        with self.assertRaises(ValueError):
            body.body_signals(data)

    def test_each_two_second_motion_span_includes_500_hz_extrema(self):
        series = np.zeros((16001,len(body.COLUMNS)))
        for i in range(4):
            series[2801+1000*i,7] = i+1.
        series[6800,7] = 999.
        info = body.motion_summary(series)
        self.assertEqual([p['max'][7] for p in info['spans']],[1.,2.,3.,4.])
        self.assertEqual(sum(p['samples'] for p in info['spans']),4000)
        self.assertEqual(info['range_s'],[5.6,13.6])

    def test_exact_human_window_with_sim_views_elsewhere(self):
        np.testing.assert_array_equal(body.TICKS[body.HUMAN],body.archive.WIND_TICKS)
        self.assertEqual(len(body.HUMAN),200)
        self.assertEqual(body.TICKS[-1],15980)
        raw = dict(body_q=np.broadcast_to(body.d.qpos,(16001,80)))
        img = Image.new('RGB',body.SIZE)
        source = iter(range(200))
        with patch.object(body,'view',return_value=img) as render:
            for i in range(body.COUNT):
                panels = body.panels_for_frame(i,raw,body.PORTRAIT,(1,2))
                local = body.local_panels(i,panels,source)
                self.assertEqual(local[0],i-140 if 140<=i<340 else img)
                self.assertIs(panels[0],img)
                self.assertIs(panels[1],local[1])
                self.assertIs(panels[2],local[2])
                self.assertEqual(render.call_args.args[2],20*i)
            self.assertEqual(render.call_count,2400)
            self.assertIsNone(next(source,None))

    def test_no_post_render_pose_substitution(self):
        raw = dict(body_q=np.zeros((1,80)))
        raw['body_q'][0,21] = body.d.qpos[21]+.1
        with patch.object(body,'view',return_value=None),self.assertRaises(AssertionError):
            body.panels_for_frame(0,raw,body.PORTRAIT,(1,2))


    def test_robot_only_is_independent_of_source_and_byte_identical(self):
        def panel(size,color):
            im = Image.new('RGB',size,color)
            ImageDraw.Draw(im).rectangle((0,0,size[0]//2,size[1]),fill=(220,220,220))
            return im
        camera_views = tuple(panel(size,(55,150,105)) for size in body.SIZES)
        reference = panel(body.SIZE,(207,50,51))
        def frames():
            yield reference
        data = dict(file=body.ROBOT_FILE,panel_order=list(body.ROBOT_PANELS),hidden_table_frames=[],
                    stages=['test']*3,winding=dict(frame_turns=[.1],frame_tension_N=[.3]))
        prepared = {},data,np.zeros((16001,9)),np.zeros((3,6))
        with TemporaryDirectory() as folder, \
                patch.multiple(body,ROOT=Path(folder),COUNT=3,HUMAN=range(1,2),STILLS=()), \
                patch.multiple(body.archive,SOURCES=Path(folder)/'source',COUNT=3,HUMAN=range(1,2)), \
                patch.object(body,'prepare',return_value=prepared), \
                patch.object(body,'source_frames',side_effect=frames) as read, \
                patch.object(body.mj,'Renderer',side_effect=lambda *a,**k:nullcontext()), \
                patch.object(body,'panels_for_frame',return_value=camera_views) as render:
            body.archive.SOURCES.write_bytes(b'test reference')
            dest = body.ROOT/'trial_verified'
            dest.mkdir()
            body.run('trial',compare=None)
            robot, = json.loads((dest/body.ROBOT_CHECKS).read_text(encoding='utf-8'))
            local, = json.loads((dest/body.CHECKS).read_text(encoding='utf-8'))
            self.assertEqual(robot['source_matches'],0)
            self.assertEqual(robot['robot_matches'],9)
            self.assertEqual(local['source_matches'],1)
            self.assertNotIn('source_sha256',robot)
            self.assertNotEqual(robot['sha256'],local['sha256'])
            self.assertEqual(render.call_count,3)
            self.assertEqual(read.call_count,1)
            body.archive.SOURCES.unlink()
            body.run('trial',compare=None,robot_only=True)
            body.verify('trial',compare=None,robot_only=True)
            self.assertEqual(read.call_count,1)
            self.assertEqual(body.archive.digest(dest/body.ROBOT_FILE),robot['sha256'])
            self.assertEqual(body.archive.digest(dest/body.FILE),local['sha256'])
            # A private movie cannot pass the check by being renamed.
            (dest/body.ROBOT_FILE).write_bytes((dest/body.FILE).read_bytes())
            with self.assertRaises(ValueError):
                body.verify('trial',compare=None,robot_only=True)


if __name__ == '__main__':
    unittest.main()
