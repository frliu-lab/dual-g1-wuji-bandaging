"""Local fourth-transfer comparison with the measured left middle finger slip."""
import json
import sys

import numpy as np

from catch_evidence import fourth
from hemlock_sync import (START, END, ROOT, WIND, WINDOW, camera, check, digest, ff,
                          human, layout as transfer, load_pair, m, mj, minimum, native_rms,
                          require, video, view, ImageDraw, bg, label, muted, teal, white)
from juniper_movie import BASE, MIDDLE, STEPS, VIOLET, gold, validate_middle


def layout(k, reference, sim, loads, tension, bounds, rms, minima, peaks, before, after):
    frame = transfer(k, reference, sim, loads, tension, bounds, rms, minima, peaks)
    draw = ImageDraw.Draw(frame)
    draw.rectangle((1215, 95, 1919, 157), fill=bg)
    label(draw, 1880, 125, '画面步长 0.50 ms    ·    紫色为左中指，绿色表示指腹受力',
          23, muted, False, 'rm')
    draw.rounded_rectangle((983, 178, 1387, 338), 10, fill='#102433')
    label(draw, 1000, 202, '左中指累计滑移', 22, white, True)
    label(draw, 1370, 202, '11.70–12.70 s', 20, muted, False, 'rm')
    label(draw, 1000, 236, '步长', 19, muted)
    for x, text in ((1228, '调整前 mm'), (1370, '调整后 mm')):
        label(draw, x, 236, text, 19, muted, False, 'rm')
    for j, step in enumerate(STEPS):
        y = 273 + j*39
        label(draw, 1000, y, f'{step:.2f} ms', 21, white)
        label(draw, 1228, y, f'{before[j]:.4f}', 25, gold, True, 'rm')
        label(draw, 1370, y, f'{after[j]:.4f}', 25, teal, True, 'rm')
    return frame


def run(key):
    report = json.loads((ROOT/(key+'_juniper.json')).read_text(encoding='utf-8'))
    require(key != BASE and report['baseline'] == BASE and report['case'] == key and
            report['passed'] is True and len(report['pairs']) == 2, 'paired release')
    dest, a, z = load_pair(key)
    rms, minima, peaks, before, after = [], [], [], [], []
    for i, pair in enumerate(report['pairs']):
        hz = (2000, 4000)[i]
        suffix = ('', 'Half')[i]
        require(pair['gates'] and all(pair['gates'].values()) and pair['dt_ms'] == STEPS[i],
                'failed validation')
        check(key+suffix, pair['after']['sha256'])
        for name, role, values in ((BASE, 'before', before), (key, 'after', after)):
            path = ROOT/(name+suffix+'.npz')
            require(digest(path) == pair[role]['sha256'], 'movie fingerprint')
            with np.load(path, allow_pickle=False) as data:
                values.append(validate_middle(data, pair, role, hz)['path_mm'])
                if role == 'after':
                    rms.append(native_rms(data, pair, hz))
                    minima.append(minimum(data, pair, hz))
                    summary = fourth(data['fourth_left'], hz)
                    require(summary == pair['after_native'], 'peak, joint, time or RMS mismatch')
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
                frame = layout(k, ref[(k-START)//4], sim, loads, force[k-START, 1],
                               bounds, rms, minima, peaks, before, after)
                if k in (1168, 1177, 1189, 1191, 1195, 1197, 1214, 1251):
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
    record.update(source_matches=len(err), worst_source_frame_mae=max(err), distinct_reference_frames=40,
                  source_range_s=[80.84, 82.44], simulation_range_s=[11.44, 13.04], speed=.25,
                  reference_frame_range=[146, 186], transfer_number=4,
                  simulation_sha256=a['main']['sha256'], shared_load_s=bounds,
                  fine_sha256=report['pairs'][1]['after']['sha256'], tension_window_s=WIND,
                  tension_hz=[2000, 4000], winding_minima_N=minima,
                  jerk_window_s=WINDOW, jerk_hz=[2000, 4000], left_finger_rms_rad_s3=rms,
                  left_finger_peak_rad_s3=peaks, middle_window_s=WINDOW, middle_hz=[2000, 4000],
                  before_middle_mm=before, after_middle_mm=after)
    print(record)
    (dest/'transfer_checks.json').write_text(json.dumps([record], indent=2, allow_nan=False))


if __name__ == '__main__':
    run(sys.argv[1])
