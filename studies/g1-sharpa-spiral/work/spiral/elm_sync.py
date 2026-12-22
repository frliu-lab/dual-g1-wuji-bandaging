"""Local human/simulation transfer replay. Keep all human frames out of published media."""
import json
import sys

import numpy as np

from catch_evidence import fourth
from cedron_movie import HZ, MIDDLE, PRECUT_START, STEPS, VIOLET, validate_trial
from bower_evidence import surface
from elm_movie import (BASE, ImageDraw, bg, comparison, differences, gold, label,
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


def run(key):
    report = comparison(ROOT, key)
    dest, a, z = load_pair(key)
    rms, minima, peaks = [], [], []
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
    (dest/'transfer_checks.json').write_text(json.dumps([record], indent=2, allow_nan=False))


if __name__ == '__main__':
    run(sys.argv[1])
