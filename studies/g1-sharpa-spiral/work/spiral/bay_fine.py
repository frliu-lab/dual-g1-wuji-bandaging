"""Local-only slow motion from the actual fine run with both native jerk traces."""
import json
import sys

import numpy as np
from PIL import Image, ImageDraw

from bay_movie import BASE, bg, comparison, fine_badge, gold, label, muted, teal, white
from catch_evidence import SAMPLES, WINDOW, fourth
from hemlock_sync import (START, END, ROOT, camera, check, digest, ff, human, load_pair,
                          m, mj, minimum, native_rms, require, video, view)

HZ = 4000
FPS = 25
TICKS = np.arange(START, END)
FILE = 'Human_G1_Sharpa_fine.mp4'


def envelope(z, row):
    q = z['fourth_left']
    require(float(z['dt']) == 1/HZ and fourth(q, HZ) == row, 'native fourth measurements')
    np.testing.assert_array_equal(q[::8], z['q'][5840:6360, 36:58])
    j = np.diff(q, n=3, axis=0) * float(HZ)**3
    time = SAMPLES[0] + (np.arange(len(j)) + 1.5)/HZ
    keep = (time >= WINDOW[0]) & (time < WINDOW[1])
    t, peak = time[keep], np.abs(j[keep]).max(axis=1)
    require(len(t) == HZ and peak.max() == row['peak'] and
            t[peak.argmax()] == row['time_s'], 'jerk trace')
    return t, peak


def inputs(key, report):
    # load_pair authenticates the raw logs on both grids. Discard its coarse frames.
    dest, details, coarse = load_pair(key)
    del coarse
    require(details['main']['sha256'] == report['pairs'][0]['after']['sha256'], 'coarse trial')
    pair = report['pairs'][1]
    waves = []
    for name, role in ((BASE, 'before'), (key, 'after')):
        path = ROOT/(name+'Half.npz')
        sha = pair[role]['sha256']
        require(digest(path) == sha, 'fine trial fingerprint')
        check(name+'Half', sha)
        with np.load(path, allow_pickle=False) as raw:
            waves.append(envelope(raw, pair[role+'_native']))
            if role == 'after':
                z = dict(raw)
    audit = json.loads((ROOT/(key+'Half_audit.json')).read_text(encoding='utf-8'))
    require(audit['sha256'] == pair['after']['sha256'] and audit['pass']
            and all(audit['gates'].values()), 'fine run not accepted')
    bounds = audit['overlaps_s'][3]
    require(START/100 <= bounds[0] < bounds[1] <= END/100, 'fourth overlap')
    minimum(z, pair, HZ)
    native_rms(z, pair, HZ)
    np.testing.assert_allclose(z['t'][5*TICKS]+5.6, TICKS/100, atol=1.e-9, rtol=0.)
    force = z['force_stats'][(TICKS-560)*40]
    np.testing.assert_allclose(force[:, 0], TICKS/100, atol=1.e-9, rtol=0.)
    np.testing.assert_array_equal(force[:, 1], z['tension'][5*TICKS])
    loads = z['fn'].reshape(-1, 2, 3).sum(axis=2)
    require(loads.shape == (16001, 2) and np.isfinite(loads).all() and loads.min() >= 0.,
            'fine hand loads')
    return dest, z, loads, bounds, waves


def xp(t):
    return 531 + (100*t-START)*1329/(END-START)


def chart(waves, top):
    # All 4,000 samples per row reach the plot, including between movie frames.
    strip = Image.new('RGB', (1920, 245), bg)
    draw = ImageDraw.Draw(strip)
    label(draw, 40, 29, '左手 22 关节最大绝对值    rad/s³', 23, white, True)
    label(draw, 531, 29, '积分步 4,000 Hz     /     11.70–12.70 s', 21, muted)
    label(draw, 1860, 29, '圆点为峰值，竖线为当前时刻', 21, muted, False, 'rm')
    for i, ((ts, amp), title, color) in enumerate(zip(waves, ('调整前', '调整后'), (gold, teal), strict=True)):
        y = 87+78*i
        label(draw, 40, y, title, 25, color, True)
        label(draw, 293, y, f'{amp.max():,.1f}', 29, color, True, 'rm')
        label(draw, 437, y, f'{ts[amp.argmax()]:.5f} s', 20, white, False, 'rm')
        for yy, v in ((y-29, top), (y+29, 0)):
            label(draw, 519, yy, f'{v:g}', 16, muted, False, 'rm')
            draw.line((531, yy, 1860, yy), fill='#38485d')
        require(amp.max() <= top, 'plot clipping')
        points = np.rint(np.column_stack((xp(ts), y+29-58*amp/top))).astype(int)
        draw.line([tuple(pt) for pt in points.tolist()], fill=color, width=2)
        u, v = map(int, points[amp.argmax()])
        draw.ellipse((u-5, v-5, u+5, v+5), fill=white)
    for t in (START/100, WINDOW[0], 11.95, 12.2, 12.45, WINDOW[1], END/100):
        label(draw, round(xp(t)), 221, f'{t:.2f} s', 18, muted, False, 'mm')
    label(draw, 40, 221, '两条曲线均取 0.25 ms 步长的试验', 19, muted)
    return strip


def layout(k, ref, sim, strip, loads, tension, bounds, report):
    frame = Image.new('RGB', (1920, 1080), bg)
    frame.paste(ref, (40, 163))
    frame.paste(sim, (968, 163))
    frame.paste(strip, (0, 835))
    draw = ImageDraw.Draw(frame)
    draw.rectangle((40, 34, 47, 81), fill=teal)
    label(draw, 70, 55, '第四次交接', 43, white, True)
    fine_badge(draw, report, 365, 56)
    label(draw, 1880, 56, f'仿真时间   {k/100:.2f} s       /       0.25 倍速', 29, white, False, 'rm')
    label(draw, 40, 125, '真人示范', 31, white, True)
    label(draw, 952, 125, '有来医生    ·    原片 25 帧/秒', 23, muted, False, 'rm')
    label(draw, 968, 125, 'G1  ×  Sharpa', 31, teal, True)
    label(draw, 1880, 125, '调整后    ·    0.25 ms 步长    ·    每秒 100 个仿真时刻', 23, muted, False, 'rm')
    draw.rounded_rectangle((984, 178, 1482, 311), 10, fill='#102433')
    phase = '右手持卷' if k/100 < bounds[0] else ('双手共同持卷' if k/100 < bounds[1] else '左手持卷')
    label(draw, 1003, 204, phase, 23, white, True)
    label(draw, 1463, 204, f'卷端张力  {tension:.3f} N', 21, white, False, 'rm')
    label(draw, 1003, 246, f'右手  {loads[0]:.2f} N       左手  {loads[1]:.2f} N', 23, teal, True)
    label(draw, 1003, 285, '力值取各手拇指、食指和中指的法向力之和', 19, muted)
    u = round(xp(k/100))
    draw.line((u, 888, u, 1034), fill=white, width=2)
    return frame


def run(key):
    report = comparison(ROOT, key)
    dest, z, loads, bounds, waves = inputs(key, report)
    source = dest.parents[1]/'forearm_spiral_75s_83s.mp4'
    source_sha = digest(source)
    ref = human(source)
    top = 5000.*max(1., float(np.ceil(max(a.max() for _, a in waves)/5000.)))
    strip = chart(waves, top)
    path = dest/FILE
    writer = ff.write_frames(str(path), (1920, 1080), fps=FPS, codec='libx264',
                             macro_block_size=1, ffmpeg_log_level='error',
                             output_params=['-crf','15','-preset','fast','-threads','4',
                                            '-movflags','+faststart'])
    writer.send(None)
    robot_samples = []
    try:
        with mj.Renderer(m, height=672, width=912, max_geom=3000) as renderer:
            for k in range(START, END):
                j = k*5
                center = z['logkey'][j, 3:6]+.026*z['axis'][j]+[0., 0., .003]
                sim = view(renderer, z, j, camera(222, 41, .456, center))
                frame = layout(k, ref[(k-START)//4], sim, strip, loads[j],
                               z['tension'][j], bounds, report)
                robot_samples.append(np.asarray(frame)[163:835:5,968:1880:5].copy())
                if k in (1144, 1177, 1189, 1190, 1192, 1195, 1198, 1200, 1214, 1251, 1303):
                    frame.resize((1152, 648)).save(dest/f'fine{k}.jpg', quality=95)
                writer.send(frame.tobytes())
    finally:
        writer.close()
    item = video(path, END-START)
    stream = ff.read_frames(str(path), pix_fmt='rgb24')
    errors = []
    try:
        next(stream)
        for i, data in enumerate(stream):
            rgb = np.frombuffer(data, np.uint8).reshape(1080, 1920, 3)
            left = rgb[163:835:5, 40:952:5]
            right = rgb[163:835:5, 968:1880:5]
            errors.append((float(np.abs(np.asarray(ref[i//4])[::5,::5].astype(float)-left).mean()),
                           float(np.abs(robot_samples[i].astype(float)-right).mean())))
    finally:
        stream.close()
    require(len(errors) == END-START == 160 and np.max(errors) < 9
            and item['min_panel_mean'] > 40. and item['min_panel_std'] > 10.
            and digest(source) == source_sha and digest(path) == item['sha256'], 'panel QA')
    pair = report['pairs'][1]
    item.update(baseline=BASE, trial=key, transfer_number=4, displayed_dt_ms=.25,
                speed=.25, source_matches=160, distinct_reference_frames=40,
                worst_source_frame_mae=max(e[0] for e in errors),
                worst_robot_frame_mae=max(e[1] for e in errors), robot_matches=160,
                reference_frame_range=[146,186], source_range_s=[80.84,82.44],
                simulation_range_s=[11.44,13.04], shared_load_s=bounds,
                source_sha256=source_sha, simulation_sha256=pair['after']['sha256'],
                fine_sha256=pair['after']['sha256'], baseline_sha256=pair['before']['sha256'],
                jerk_hz=HZ, jerk_window_s=WINDOW, jerk_samples=HZ, jerk_limit_rad_s3=top,
                before_native=pair['before_native'], after_native=pair['after_native'],
                fine_peak_change_pct=report['fine_peak_change_pct'])
    (dest/'fine_checks.json').write_text(json.dumps([item], indent=2, allow_nan=False)+'\n')
    print(path, '160 fine simulation frames and 40 reference frames verified')


if __name__ == '__main__':
    run(sys.argv[1])
