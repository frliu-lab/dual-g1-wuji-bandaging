"""Local human/simulation transfer replay. Keep all human frames out of published media."""
import json
import sys

import numpy as np

from catch_evidence import fourth
from cedron_movie import HZ, MIDDLE, PRECUT_START, STEPS, VIOLET, validate_trial
from bower_evidence import surface
from ash_movie import LEFT_INDEX, RELEASES, unload_camera, unload_metrics
from ash_sync import UNLOAD_CLIPS, reference_frames, unload_layout
from bay_movie import (BASE, ImageDraw, bg, comparison, differences, fine_badge,
                       gold, label, muted, teal, white)
from hemlock_sync import layout as transfer_layout
from hemlock_sync import (START, END, ROOT, WIND, WINDOW, camera, check, digest, ff,
                          human, load_pair, m, mj, minimum, native_rms,
                          require, video, view)


def layout(frame, before, after, report, badge=fine_badge, *, highlight_index=False,
           show_index_slip=False):
    """Retain both native measurements and the complete 500 Hz trajectory RMS."""
    draw = ImageDraw.Draw(frame)
    draw.rectangle((350, 28, 1340, 82), fill=bg)
    badge(draw, report, 365, 56)
    draw.rectangle((1215, 95, 1919, 157), fill=bg)
    digit = '食指' if highlight_index else '中指'
    label(draw, 1880, 125, f'画面步长 0.50 ms    ·    紫色为左{digit}，绿色表示指腹受力',
          23, muted, False, 'rm')
    draw.rounded_rectangle((983, 178, 1665, 374), 10, fill='#102433')
    label(draw, 998, 197, '调整前', 20, gold, True)
    label(draw, 1067, 197, '→', 20, muted)
    label(draw, 1096, 197, '调整后', 20, teal, True)
    items = [('拇指与掌面最小间距 μm', 'solver_gap_mm', 1000., 5),
             ('全程左手 RMS  rad/s³', 'full_rms_rad_s3', 1., 3),
             ('剪断前最低张力 mN', 'precut_minima_N', 1000., 3),
             ('绕带右食指滑移 mm', 'right_mm', 1., 4),
             ('第四次左中指滑移 mm', 'middle_mm', 1., 4)]
    if show_index_slip:
        items[-1] = ('绕带左食指滑移 mm', 'left_index_mm', 1., 5)
    for j, step in enumerate(STEPS):
        x = 1323 + 222*j
        label(draw, x, 197, f'{step:.2f} ms', 21, white, True, 'mm')
        for i, (title, field, scale, precision) in enumerate(items):
            y = 231 + 31*i
            if j == 0:
                label(draw, 998, y, title, 19, white)
            label(draw, x-11, y, f'{before[field][j]*scale:.{precision}f}', 19, gold, True, 'rm')
            label(draw, x, y, '→', 17, muted, False, 'mm')
            label(draw, x+11, y, f'{after[field][j]*scale:.{precision}f}', 19, teal, True)
    return frame


def unload_movie(key, path, report, main, z, before, after):
    ref = reference_frames(path.parents[2]/'forearm_spiral_75s_83s.mp4')
    loads = z['fn'].reshape(-1,2,3).sum(axis=2)
    require(loads.shape == (16001,2) and np.isfinite(loads).all() and loads.min() >= 0.,
            'unload force history')
    times = np.concatenate([np.arange(a,b) for a,b in UNLOAD_CLIPS])
    np.testing.assert_allclose(z['t'][times*5]+5.6, times/100, atol=1.e-9, rtol=0.)
    load_times = (times-560)*20
    np.testing.assert_allclose(z['force_stats'][load_times,0], times/100, atol=1.e-9, rtol=0.)
    np.testing.assert_array_equal(z['force_stats'][load_times,1], z['tension'][times*5])
    overlaps = [main['overlaps_s'][i] for i in (0,2)]
    writer = ff.write_frames(str(path),(1920,1080),fps=25,codec='libx264',macro_block_size=1,
                             output_params=['-crf','15','-preset','fast','-threads','4',
                                            '-movflags','+faststart'],ffmpeg_log_level='error')
    writer.send(None)
    colors = m.geom_rgba[LEFT_INDEX].copy()
    try:
        m.geom_rgba[LEFT_INDEX,:3] = VIOLET
        with mj.Renderer(m,height=672,width=912,max_geom=3000) as renderer:
            for event, limits in enumerate(UNLOAD_CLIPS):
                for k in range(*limits):
                    j = k*5
                    sim = view(renderer,z,j,unload_camera(z,j,wide=True))
                    frame = unload_layout(event,k,ref[(k-560)//4],sim,loads,overlaps[event],
                                          before,after,z['tension'][j])
                    if k in (588,615,633,643,646,655,678,707,988,1010,1043,1046,1058,1107):
                        frame.resize((1152,648)).save(path.parent/f'unload{k}.jpg',quality=95)
                    writer.send(frame.tobytes())
    finally:
        m.geom_rgba[LEFT_INDEX] = colors
        writer.close()
    record = video(path,240)
    frames = ff.read_frames(str(path),pix_fmt='rgb24')
    err = []
    try:
        next(frames)
        for k, data in zip(times,frames,strict=True):
            actual = np.frombuffer(data,np.uint8).reshape(1080,1920,3)[163:835:5,40:952:5]
            expected = np.asarray(ref[(k-560)//4])[::5,::5]
            err.append(float(np.abs(expected.astype(float)-actual).mean()))
    finally:
        frames.close()
    require(len(err)==240 and max(err)<9 and record['sha256']==digest(path)
            and record['min_panel_mean']>40. and record['min_panel_std']>10., 'unload panels')
    record.update(baseline=report['baseline'],trial=key,before=before,after=after,
                  simulation_sha256=main['sha256'],fine_sha256=report['pairs'][1]['after']['sha256'],
                  speed=.25,source_matches=len(err),worst_source_frame_mae=max(err),distinct_reference_frames=60,
                  displayed_dt_ms=.50,steps_ms=STEPS,unload_hz=500,unload_windows_s=RELEASES,
                  transfer_numbers=[1,3],shared_load_s=overlaps,
                  reference_frame_ranges=[[(v-560)//4 for v in clip] for clip in UNLOAD_CLIPS],
                  source_ranges_s=[[(v-560+7500)/100 for v in clip] for clip in UNLOAD_CLIPS],
                  simulation_ranges_s=[[v/100 for v in clip] for clip in UNLOAD_CLIPS])
    (path.parent/'unload_checks.json').write_text(json.dumps([record],indent=2,allow_nan=False)+'\n')
    print(path, '240 frames and 60 source frames verified')


def run(key, *, compare=comparison, badge=fine_badge, deltas=differences, highlight_index=False,
        show_index_slip=False):
    report = compare(ROOT, key)
    baseline = report['baseline']
    dest, a, z = load_pair(key)
    rms, minima, peaks = [], [], []
    unloads = {'before': [], 'after': []}
    before, after = (dict(middle_mm=[], right_mm=[], precut_minima_N=[],
                          full_rms_rad_s3=[], solver_gap_mm=[]) for _ in range(2))
    if show_index_slip:
        before['left_index_mm'], after['left_index_mm'] = [], []
    for i, pair in enumerate(report['pairs']):
        hz, suffix = HZ[i], ('', 'Half')[i]
        require(pair['gates'] and all(pair['gates'].values()) and pair['dt_ms'] == STEPS[i],
                'failed validation')
        check(key+suffix, pair['after']['sha256'])
        for name, role, values in ((baseline, 'before', before), (key, 'after', after)):
            path = ROOT/(name+suffix+'.npz')
            require(digest(path) == pair[role]['sha256'], 'movie fingerprint')
            with np.load(path, allow_pickle=False) as data:
                row = validate_trial(data, pair, role, hz)
                raw_q = data['q'][:,36:58]
                with np.load(ROOT/(name+'_left'+suffix+'.npz')) as replay:
                    np.testing.assert_array_equal(raw_q,replay[name+suffix])
                events, _ = unload_metrics(raw_q)
                unloads[role].append(events)
                values['middle_mm'].append(row['middle']['path_mm'])
                values['right_mm'].append(row['right_mm'])
                if show_index_slip:
                    values['left_index_mm'].append(pair[role]['path_mm'][4])
                values['precut_minima_N'].append(row['precut_minima_N'])
                values['full_rms_rad_s3'].append(row['full_rms_rad_s3'])
                gap = surface(name + suffix, hz, data['cmc_history'], pair[role])
                require(gap == pair[role + '_solver_gap_mm'], 'solver-rate thumb clearance')
                values['solver_gap_mm'].append(gap)
                summary = fourth(data['fourth_left'], hz)
                require(summary == pair[role+'_native'], 'peak, joint, time or RMS mismatch')
                if role == 'after':
                    rms.append(native_rms(data, pair, hz))
                    minima.append(minimum(data, pair, hz))
                    peaks.append(summary['peak'])
    require(a['main']['sha256'] == report['pairs'][0]['after']['sha256'], 'current clip')
    ref = human(dest.parents[1]/'forearm_spiral_75s_83s.mp4')
    path = dest/'Human_G1_Sharpa_transfer.mp4'
    bounds = a['main']['overlaps_s'][3]
    require(START/100 <= bounds[0] < bounds[1] <= END/100, 'fourth overlap')
    force = z['force_stats'][(START-560)*20:(END-560)*20:20]
    np.testing.assert_allclose(force[:, 0], np.arange(START, END)/100, atol=1.e-9, rtol=0.)
    loads = z['fn'].reshape(-1, 2, 3).sum(2)
    writer = ff.write_frames(str(path), (1920, 1080), fps=25, codec='libx264', macro_block_size=1,
                             output_params=['-crf', '15', '-preset', 'fast', '-threads', '4',
                                            '-movflags', '+faststart'], ffmpeg_log_level='error')
    writer.send(None)
    links = LEFT_INDEX if highlight_index else MIDDLE
    colors = m.geom_rgba[links].copy()
    try:
        m.geom_rgba[links, :3] = VIOLET
        with mj.Renderer(m, height=672, width=912, max_geom=3000) as renderer:
            for k in range(START, END):
                j = k*5
                center = z['logkey'][j, 3:6]+.026*z['axis'][j]+[0., 0., .003]
                sim = view(renderer, z, j, camera(222, 41, .456, center))
                frame = transfer_layout(k, ref[(k-START)//4], sim, loads, force[k-START, 1],
                                        bounds, rms, minima, peaks)
                layout(frame, before, after, report, badge, highlight_index=highlight_index,
                       show_index_slip=show_index_slip)
                if k in (1168, 1177, 1189, 1191, 1192, 1195, 1197, 1214, 1251):
                    frame.resize((1152, 648)).save(dest/f'transfer{k}.jpg', quality=95)
                writer.send(frame.tobytes())
    finally:
        m.geom_rgba[links] = colors
        writer.close()
    record = video(path, END-START)
    refs = ff.read_frames(str(path), pix_fmt='rgb24')
    next(refs)
    err = []
    for j, data in enumerate(refs):
        actual = np.frombuffer(data, np.uint8).reshape(1080, 1920, 3)[163:835:5, 40:952:5]
        expected = np.asarray(ref[j//4])[::5, ::5]
        err.append(float(np.abs(expected.astype(float)-actual).mean()))
    require(len(err) == 160 and max(err) < 9 and record['sha256'] == digest(path), 'sync mismatch')
    record.update(**deltas(report), baseline=baseline, trial=key, full_rms_hz=500,
                  full_rms_window_s=[0., 32.], solver_gap_hz=HZ,
                  source_matches=len(err), worst_source_frame_mae=max(err), distinct_reference_frames=40,
                  source_range_s=[80.84, 82.44], simulation_range_s=[11.44, 13.04], speed=.25,
                  reference_frame_range=[146, 186], transfer_number=4,
                  simulation_sha256=a['main']['sha256'], shared_load_s=bounds,
                  fine_sha256=report['pairs'][1]['after']['sha256'], tension_window_s=WIND,
                  tension_hz=HZ, winding_minima_N=minima, slip_window_s=WIND, slip_hz=HZ,
                  precut_start_s=PRECUT_START, precut_hz=HZ, precut_display_unit='mN',
                  jerk_window_s=WINDOW, jerk_hz=HZ, left_finger_rms_rad_s3=rms,
                  left_finger_peak_rad_s3=peaks, middle_window_s=WINDOW, middle_hz=HZ)
    for role, values in (('before', before), ('after', after)):
        record.update({role+'_'+field: series for field, series in values.items()})
    if 'badge_dt_ms' in record:
        record['displayed_dt_ms'] = 1000. * float(z['dt'])
        require(record['displayed_dt_ms'] == record['badge_dt_ms']
                and record['simulation_sha256'] == report['pairs'][0]['after']['sha256'],
                'wrong displayed solver rate')
    print(record)
    unload_movie(key, dest/'Human_G1_Sharpa_unload.mp4', report, a['main'], z, unloads['before'], unloads['after'])
    (dest/'transfer_checks.json').write_text(json.dumps([record], indent=2, allow_nan=False))


if __name__ == '__main__':
    run(sys.argv[1])
