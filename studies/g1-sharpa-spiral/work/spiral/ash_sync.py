"""Local human/simulation transfer replay. Keep all human frames out of published media."""
import json
import sys

import numpy as np

from catch_evidence import fourth
from cedron_movie import HZ, MIDDLE, PRECUT_START, STEPS, VIOLET, validate_trial
from bower_evidence import surface
from ash_movie import (BASE, ImageDraw, bg, comparison, differences, gold, label,
                       muted, teal, white)
from hemlock_sync import layout as transfer_layout
from hemlock_sync import (START, END, ROOT, WIND, WINDOW, camera, check, digest, ff,
                          human, load_pair, m, mj, minimum, native_rms,
                          require, video, view)


def layout(frame, before, after):
    """Keep the 11.70–12.70 s contact metrics separate from the whole-trial RMS."""
    draw = ImageDraw.Draw(frame)
    draw.rectangle((350, 28, 1340, 82), fill=bg)
    label(draw, 359, 57, '左手全程 RMS · 500 Hz', 23, white, True)
    for j, step in enumerate(STEPS):
        x = 843 + 306*j
        label(draw, x-172, 57, f'{step:.2f} ms', 21, muted)
        label(draw, x-16, 57, f"{before['full_rms_rad_s3'][j]:.2f}", 23, gold, True, 'rm')
        label(draw, x, 57, '→', 21, white, False, 'mm')
        label(draw, x+16, 57, f"{after['full_rms_rad_s3'][j]:.2f}", 23, teal, True)
    label(draw, 1250, 57, 'rad/s³', 22, muted)
    draw.rectangle((1215, 95, 1919, 157), fill=bg)
    label(draw, 1880, 125, '画面步长 0.50 ms    ·    紫色为左中指，绿色表示指腹受力',
          23, muted, False, 'rm')
    draw.rounded_rectangle((983, 178, 1598, 345), 10, fill='#102433')
    label(draw, 998, 197, '调整前', 20, gold, True)
    label(draw, 1067, 197, '→', 20, muted)
    label(draw, 1096, 197, '调整后', 20, teal, True)
    items = [('左拇指与掌面最小值 μm', 'solver_gap_mm', 1000., 3),
             ('剪断前最低张力 mN', 'precut_minima_N', 1000., 3),
             ('绕带右食指滑移 mm', 'right_mm', 1., 4),
             ('第四次左中指滑移 mm', 'middle_mm', 1., 4)]
    for j, step in enumerate(STEPS):
        x = 1294 + 195*j
        label(draw, x, 197, f'{step:.2f} ms', 21, white, True, 'mm')
        for i, (title, field, scale, precision) in enumerate(items):
            y = 231 + 32*i
            if j == 0:
                label(draw, 998, y, title, 19, white)
            label(draw, x-11, y, f'{before[field][j]*scale:.{precision}f}', 20, gold, True, 'rm')
            label(draw, x, y, '→', 17, muted, False, 'mm')
            label(draw, x+11, y, f'{after[field][j]*scale:.{precision}f}', 20, teal, True)
    return frame


# These centisecond endpoints coincide with 25 Hz reference frame boundaries.
# Each 1.20 s shot yields 120 robot samples and 30 source frames held four times.
UNLOAD_CLIPS = ((588, 708), (988, 1108))


def reference_frames(path):
    from canopy_sync import source
    stream = ff.read_frames(str(path), pix_fmt='rgb24')
    try:
        meta = next(stream)
        require(meta['fps']==25 and meta['size']==(1280,720), 'human reference format')
        frames = {i:source(buf) for i, buf in enumerate(stream)
                  if any(start <= 560+4*i < stop for start, stop in UNLOAD_CLIPS)}
    finally:
        stream.close()
    require(len(frames)==60 and all((limit-560)%4 == 0 for limits in UNLOAD_CLIPS for limit in limits),
            'reference frames')
    return frames


def unload_layout(event, k, ref, sim, loads, bounds, before, after, tension):
    from PIL import Image
    from ash_movie import RELEASES
    frame = Image.new('RGB', (1920, 1080), bg)
    draw = ImageDraw.Draw(frame)
    lo, hi = RELEASES[event]
    a, b = UNLOAD_CLIPS[event]
    start, stop = a/100, b/100
    require(a <= k < b and start <= bounds[0] < bounds[1] <= stop, 'transfer timing')
    draw.rectangle((40, 30, 47, 80), fill=teal)
    label(draw, 68, 51, ('第一次交接','第三次交接')[event], 43, white, True)
    label(draw, 356, 53, '左手送卷    /    双手共同持卷    /    左手卸力', 28, muted)
    label(draw, 1880, 52, f'仿真时间   {k/100:.2f} s        /        0.25 倍速', 29, white, False, 'rm')
    label(draw, 40, 124, '真人示范', 31, white, True)
    label(draw, 952, 125, '有来医生    ·    原片 25 帧/秒', 23, muted, False, 'rm')
    label(draw, 968, 124, 'G1  ×  Sharpa', 31, teal, True)
    label(draw, 1880, 125, '画面步长 0.50 ms    ·    紫色为左食指，绿色表示指腹受力',
          23, muted, False, 'rm')
    frame.paste(ref,(40,163))
    frame.paste(sim,(968,163))
    label(draw, 40, 869, '三指法向力之和', 24, white, True)
    label(draw, 953, 869, f'卷端张力   {tension:.3f} N', 22, white, False, 'rm')
    x0, x1 = 324, 942
    def xp(t):
        return x0+round((t-start)/(stop-start)*(x1-x0))
    xs = np.arange(a*5,b*5)
    ceiling = 5.*max(4., float(np.ceil(loads[xs].max()/5.)))
    draw.rectangle((xp(bounds[0]),898,xp(bounds[1]),1000),fill='#304b62')
    for i in (0,1,2):
        y = 1000-i*51
        draw.line((x0,y,x1,y),fill='#405165')
        label(draw, x0-12, y, f'{i*ceiling/2:g}', 18, muted, False, 'rm')
    for column, text, color in ((1,'左手',gold),(0,'右手',teal)):
        y = 976-53*column
        label(draw, 40, y, text, 25, color, True)
        label(draw, 248, y, f'{loads[k*5,column]:.2f} N', 29, color, True, 'rm')
        pts = [(xp(j/500), 1000-round(loads[j,column]/ceiling*102)) for j in xs]
        draw.line(pts,fill=color,width=4)
    draw.line((xp(k/100),889,xp(k/100),1006),fill=white,width=3)
    for t in (start,start+.3,start+.6,start+.9,stop):
        label(draw, xp(t), 1021, f'{t:.2f} s', 17, muted, False, 'mm')
    label(draw, 40, 1053, '阴影表示双手共同持卷。真人按原帧慢放，仿真取每秒 100 个时刻。', 20, muted)
    draw.rounded_rectangle((990,851,1880,1069), 12, fill='#152939')
    label(draw, 1012, 879, '左手角加加速度    rad/s³', 24, white, True)
    label(draw, 1858, 879, f'{lo:.2f}–{hi:.2f} s    ·    500 Hz', 21,
          white if lo <= k/100 < hi else muted, False, 'rm')
    for x, text in ((1011,'步长'), (1325,'22 关节 RMS'), (1678,'单关节峰值')):
        label(draw, x, 923, text, 21, muted, False, 'lm' if x == 1011 else 'mm')
    for i, step in enumerate(STEPS):
        y = 963 + 43*i
        label(draw, 1011, y, f'{step:.2f} ms', 23, white)
        for x, field, d in ((1325,'rms',2), (1678,'peak',1)):
            label(draw, x-24, y, f'{before[i][event][field]:,.{d}f}', 26, gold, True, 'rm')
            label(draw, x, y, '→', 22, white, False, 'mm')
            label(draw, x+24, y, f'{after[i][event][field]:,.{d}f}', 26, teal, True)
    label(draw, 1012, 1045, '金色为调整前，青色为调整后。峰值取所有关节的最大绝对值。', 18, muted)
    return frame


def unload_movie(key, path, report, main, z, before, after):
    from ash_movie import LEFT_INDEX, RELEASES, unload_camera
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
    record.update(baseline=BASE,trial=key,before=before,after=after,
                  simulation_sha256=main['sha256'],fine_sha256=report['pairs'][1]['after']['sha256'],
                  speed=.25,source_matches=len(err),worst_source_frame_mae=max(err),distinct_reference_frames=60,
                  displayed_dt_ms=.50,steps_ms=STEPS,unload_hz=500,unload_windows_s=RELEASES,
                  transfer_numbers=[1,3],shared_load_s=overlaps,
                  reference_frame_ranges=[[(v-560)//4 for v in clip] for clip in UNLOAD_CLIPS],
                  source_ranges_s=[[(v-560+7500)/100 for v in clip] for clip in UNLOAD_CLIPS],
                  simulation_ranges_s=[[v/100 for v in clip] for clip in UNLOAD_CLIPS])
    (path.parent/'unload_checks.json').write_text(json.dumps([record],indent=2,allow_nan=False)+'\n')
    print(path, '240 frames and 60 source frames verified')


def run(key):
    from ash_movie import unload_metrics
    report = comparison(ROOT, key)
    dest, a, z = load_pair(key)
    rms, minima, peaks = [], [], []
    unloads = {'before': [], 'after': []}
    before, after = (dict(middle_mm=[], right_mm=[], precut_minima_N=[],
                          full_rms_rad_s3=[], solver_gap_mm=[]) for _ in range(2))
    for i, pair in enumerate(report['pairs']):
        hz, suffix = HZ[i], ('', 'Half')[i]
        require(pair['gates'] and all(pair['gates'].values()) and pair['dt_ms'] == STEPS[i],
                'failed validation')
        check(key+suffix, pair['after']['sha256'])
        for name, role, values in ((BASE, 'before', before), (key, 'after', after)):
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
    colors = m.geom_rgba[MIDDLE].copy()
    try:
        m.geom_rgba[MIDDLE, :3] = VIOLET
        with mj.Renderer(m, height=672, width=912, max_geom=3000) as renderer:
            for k in range(START, END):
                j = k*5
                center = z['logkey'][j, 3:6]+.026*z['axis'][j]+[0., 0., .003]
                sim = view(renderer, z, j, camera(222, 41, .456, center))
                frame = transfer_layout(k, ref[(k-START)//4], sim, loads, force[k-START, 1],
                                        bounds, rms, minima, peaks)
                layout(frame, before, after)
                if k in (1168, 1177, 1189, 1191, 1192, 1195, 1197, 1214, 1251):
                    frame.resize((1152, 648)).save(dest/f'transfer{k}.jpg', quality=95)
                writer.send(frame.tobytes())
    finally:
        m.geom_rgba[MIDDLE] = colors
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
    record.update(**differences(report), baseline=BASE, trial=key, full_rms_hz=500,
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
    print(record)
    unload_movie(key, dest/'Human_G1_Sharpa_unload.mp4', report, a['main'], z, unloads['before'], unloads['after'])
    (dest/'transfer_checks.json').write_text(json.dumps([record], indent=2, allow_nan=False))


if __name__ == '__main__':
    run(sys.argv[1])
