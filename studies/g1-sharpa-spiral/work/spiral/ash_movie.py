"""Matched 0.25x hand shots with the full left-hand jerk record at 500 Hz."""
import json
import subprocess
import sys

import numpy as np

from cedron_movie import (CLIPS, HZ, IDS, INDEX, MIDDLE, ORDER, PRECUT_START, SPAN_MS,
                          STEPS, STILLS, TAIL_MS, VIOLET, WIND, WINDOW, ImageDraw,
                          bg, camera, ff, gold, label, layout as grip_layout,
                          load_pair, m, macro_centers, measurements, mj, muted, prepare,
                          render_views, require, teal, video, view, white)

BASE = 'elmd0'
BIN_SECONDS = .5
RELEASES = ((6.40, 6.60), (10.40, 10.60))
LEFT_INDEX = [m.geom('left_index_'+link+'_visual').id for link in ('PP', 'MP', 'DP')]


def unload_metrics(q):
    """One chart point per 500 Hz sample. Max across all 22 joints at each time."""
    require(q.shape == (16001, 22) and np.isfinite(q).all(), 'whole left hand')
    j = np.diff(q, n=3, axis=0)*500**3
    time = (np.arange(len(j))+1.5)/500
    rows, waves = [], []
    for lo, hi in RELEASES:
        window = (lo <= time) & (time < hi)
        v = j[window]
        require(v.shape == (100, 22), 'incomplete unload')
        i, joint = np.unravel_index(np.argmax(np.abs(v)), v.shape)
        envelope = np.abs(v).max(axis=1)
        rows.append(dict(start_s=lo, end_s=hi, rms=float(np.sqrt(np.mean(v**2))),
                         peak=float(envelope[i]), peak_s=float(time[window][i]),
                         joint=int(joint)+36))
        waves.append((time[window], envelope))
    return rows, waves


def unload_camera(z, j, wide=False):
    """Show contact at the left index, looking from the outer end of the roll."""
    center = z['logkey'][j, 3:6] + .025*z['axis'][j] + [0., 0., -.010]
    return camera(288 if wide else 268, -15 if wide else -20, .385 if wide else .354, center)


def unload_panel(c, event, color, top):
    from PIL import Image
    layer = Image.new('RGB', (912, 248), bg)
    draw = ImageDraw.Draw(layer)
    draw.rounded_rectangle((0, 0, 911, 247), 9, fill='#152939')
    lo, hi = RELEASES[event]
    label(draw, 18, 28, '左手角加加速度   rad/s³', 22, white, True)
    label(draw, 896, 28, f'{lo:.2f}–{hi:.2f} s     ·     500 Hz', 21, muted, False, 'rm')
    for x, txt in ((18, '步长'), (300, 'RMS'), (455, '单关节峰值')):
        label(draw, x, 79, txt, 20, muted, False, 'lm' if x==18 else 'rm')
    for i, step in enumerate(STEPS):
        y = 133 + 66*i
        row = c['metrics']['unload'][i][event]
        label(draw, 18, y, f'{step:.2f} ms', 24, muted)
        label(draw, 300, y, f"{row['rms']:,.2f}", 28, color, True, 'rm')
        label(draw, 455, y, f"{row['peak']:,.1f}", 28, color, True, 'rm')
        for h, value in ((y-26, top), (y+26, 0)):
            label(draw, 544, h, f'{value:g}', 15, muted, False, 'rm')
            draw.line((553, h, 892, h), fill='#425564')
        times, amp = c['unload_waves'][i][event]
        require(0 <= amp.min() <= amp.max() <= top, 'unload chart clipped')
        xs = 553 + np.rint((times-lo)*339/(hi-lo))
        ys = y + 26 - np.rint(52*amp/top)
        pts = [tuple(p) for p in np.c_[xs, ys].astype(int).tolist()]
        draw.line(pts, fill=color, width=2)
        x, h = pts[int(amp.argmax())]
        draw.ellipse((x-3, h-3, x+3, h+3), fill=white)
    label(draw, 553, 79, f'{lo:.2f} s', 18, muted)
    label(draw, 892, 79, f'{hi:.2f} s', 18, muted, False, 'rm')
    return layer


def highlight_unload(frame, i, k, curves):
    lo, hi = RELEASES[i]
    draw = ImageDraw.Draw(frame)
    draw.rectangle((300, 24, 1090, 85), fill=bg)
    label(draw, 319, 54, '紫色标记左食指，右手接稳后左手卸力', 27, muted)
    for x, c in zip((40, 968), curves, strict=True):
        draw.rectangle((x+290, 91, x+912, 150), fill=bg)
        label(draw, x+912, 120, '左手 22 个关节    ·    200 ms 卸力窗口', 21, muted, False, 'rm')
        frame.paste(c['unload_panels'][i], (x, 706))
        if lo <= k/100 < hi:
            u = x + 553 + round((k/100-lo)*339/(hi-lo))
            draw.line((u, 810, u, 934), fill=white, width=2)
    draw.rectangle((40,1041,936,1079), fill=bg)
    label(draw, 40, 1060, '曲线表示每个时刻 22 个关节中的最大绝对值。白点标出峰值，白线跟随仿真时刻。', 19, muted)



def comparison(folder, key):
    report = json.loads((folder / (key + '_ash.json')).read_text(encoding='utf-8'))
    require(key != BASE and report['case'] == key and report['baseline'] == BASE and
            report['passed'] is True and len(report['pairs']) == 2 and
            tuple(report['window_s']) == WINDOW, 'ash comparison')
    for p, step in zip(report['pairs'], STEPS, strict=True):
        require(p['dt_ms'] == step and p['gates'] and all(p['gates'].values()),
                'paired validation')
    return report


def differences(report):
    """Signed changes. Preserve the previous fine-grid peak field even if it rose."""
    from dawn_evidence import fine_peak_change
    rows = report['pairs']
    info = dict(fine_peak_change_pct=fine_peak_change(report),
                full_rms_change_pct=[], precut_change_mN=[], solver_gap_change_um=[])
    for p in rows:
        old, new = [p[k]['left_stats']['full'] for k in ('before', 'after')]
        require(0 < old and 0 <= new, 'full RMS')
        info['full_rms_change_pct'].append(100. * (new / old - 1.))
        info['precut_change_mN'].append(1000. * (p['after_precut']['min_N'] - p['before_precut']['min_N']))
        info['solver_gap_change_um'].append(1000. * (p['after_solver_gap_mm'] - p['before_solver_gap_mm']))
    return info


def bins(q, full):
    """Bin third differences by their center times, including partial edge bins."""
    require(q.shape == (16001, 22) and np.isfinite(q).all(), 'full finger angles')
    j = np.diff(q, n=3, axis=0) * 500**3
    index = ((np.arange(len(j)) + 1.5) / (500 * BIN_SECONDS)).astype(int)
    count = np.bincount(index)
    require(len(count) == 64 and np.all(count > 0), 'RMS support')
    means = np.bincount(index, weights=np.mean(j*j, axis=1)) / count
    np.testing.assert_allclose(np.sqrt(np.average(means, weights=count)), full, rtol=1.e-10, atol=0.)
    return np.sqrt(means).tolist()


def full_record(folder, name, c):
    # Use the public replay arrays, and compare every angle to the simulation.
    traces, entries, waves = [], [], []
    for suffix, full in zip(('', 'Half'), c['metrics']['full_rms_rad_s3'], strict=True):
        with np.load(folder / (name + '_left' + suffix + '.npz')) as replay, \
             np.load(folder / (name + suffix + '.npz')) as raw:
            q = replay[name + suffix]
            np.testing.assert_array_equal(q, raw['q'][:, 36:58])
            traces.append(bins(q, full))
            rows, trace = unload_metrics(q)
            entries.append(rows)
            waves.append(trace)
    c['metrics']['unload'] = entries
    c['unload_waves'] = waves
    c['metrics']['full_rms_bins_rad_s3'] = traces


def profile(c, top, color):
    from PIL import Image
    layer = Image.new('RGB', (912, 80), bg)
    draw = ImageDraw.Draw(layer)
    draw.rounded_rectangle((0, 0, 911, 79), 7, fill='#152939')
    label(draw, 14, 22, '左手全程 RMS', 20, white)
    label(draw, 14, 58, '0–32 s   rad/s³', 18, muted)
    for j, step in enumerate(STEPS):
        y = 22 + 36*j
        info = c['metrics']
        label(draw, 187, y, f'{step:.2f} ms', 18, muted)
        label(draw, 381, y, f"{info['full_rms_rad_s3'][j]:.3f}", 23, color, True, 'rm')
        for h, v in ((y-13, top), (y+13, 0)):
            label(draw, 429, h, f'{v:g}', 13, muted, False, 'rm')
            draw.line((437, h, 895, h), fill='#3a5060')
        for idx, value in enumerate(info['full_rms_bins_rad_s3'][j]):
            require(0 <= value <= top, 'full RMS chart clipped')
            x = 437 + round(458 * idx / 64)
            height = round(value * 26 / top)
            if height:
                draw.rectangle((x, y+13-height, x+5, y+12), fill=color)
    return layer


def annotate(frame, i, k, curves):
    """Retain native transfer plots during the close-up. Other shots show 32 s."""
    draw = ImageDraw.Draw(frame)
    if i == 3:
        draw.rectangle((300, 26, 1110, 82), fill=bg)
        label(draw, 319, 54, '紫色为左中指。下图为交接期间的角加加速度', 27, muted)
        draw.rectangle((40, 1041, 936, 1079), fill=bg)
        label(draw, 40, 1060, '上方为全程 RMS（500 Hz）。左中指滑移与下方峰值、RMS 取 11.70–12.70 s。', 19, muted)
    else:
        for x, c in zip((40, 968), curves, strict=True):
            draw.rectangle((x+10, 753, x+177, 787), fill='#152939')
            label(draw, x+14, 765, '500 Hz 全程最小值', 17, muted)
            if i in (2, 4):
                draw.rectangle((x+10, 919, x+177, 950), fill='#152939')
                label(draw, x+14, 933, '11.70–12.70 s', 18, muted)
            frame.paste(c['full_profile'], (x, 960))
            u = x + 437 + round(458 * k / 3200)
            draw.line((u, 964, u, 1036), fill=white, width=2)
        draw.rectangle((938, 1041, 1919, 1079), fill=bg)
        label(draw, 1880, 1060, '末行是左手 22 关节角加加速度 RMS（500 Hz）。每柱 0.5 s，白线表示当前时刻。',
              19, muted, False, 'rm')
        if i == 4:
            draw.rectangle((40, 1041, 936, 1079), fill=bg)
            label(draw, 40, 1060, '逐步统计 13.56 s 至剪断前的最小卷端张力。若最低点在末 20 ms 内，以白点标记。', 19, muted)
    if i in (0,1):
        highlight_unload(frame, i, k, curves)
    return frame


def run(key):
    root, _, new = load_pair(key)
    _, _, old = load_pair(BASE)
    report = comparison(root.parent, key)
    changes = differences(report)
    curves = [measurements(root, BASE, 'before', old, report),
              measurements(root, key, 'after', new, report)]
    for name, c in zip((BASE, key), curves, strict=True):
        full_record(root.parent, name, c)
    high = max(max(row) for c in curves for row in c['metrics']['full_rms_bins_rad_s3'])
    top = 50. * max(1., float(np.ceil(high / 50.)))
    impact = max(row['peak'] for c in curves for pair in c['metrics']['unload'] for row in pair)
    ceiling = 1000.*max(1., float(np.ceil(impact/1000.)))
    for c, color in zip(curves, (gold, teal), strict=True):
        c['unload_panels'] = [unload_panel(c, i, color, ceiling) for i in range(2)]
        c['full_profile'] = profile(c, top, color)
    centers = macro_centers(old, curves[0]['faces'])
    limits, axes = prepare(curves)
    dest = root/'Sharpa_grip_release.mp4'
    writer = ff.write_frames(str(dest), (1920, 1080), fps=25, codec='libx264',
        macro_block_size=1, output_params=['-crf', '16', '-preset', 'fast',
        '-movflags', '+faststart', '-threads', '4'], ffmpeg_log_level='error')
    writer.send(None)
    colors = m.geom_rgba[IDS+INDEX+MIDDLE+LEFT_INDEX].copy()
    try:
        m.geom_rgba[IDS, :3] = [[.91, .58, .30], [.27, .61, .67]]
        cut_cam = camera(183, 60, .395, [.32, -.089, .91])
        with mj.Renderer(m, height=546, width=912, max_geom=3000) as renderer:
            for i in ORDER:
                m.geom_rgba[INDEX+MIDDLE+LEFT_INDEX] = colors[len(IDS):]
                if i in (0, 1):
                    m.geom_rgba[LEFT_INDEX, :3] = VIOLET
                elif i in (3, 5):
                    m.geom_rgba[MIDDLE if i == 3 else INDEX, :3] = VIOLET
                for k in range(*CLIPS[i]):
                    if i in (0, 1):
                        cam = unload_camera(old, k*5)
                        views = [view(renderer, z, k*5, cam) for z in (old, new)]
                    elif i == 4:
                        views = [view(renderer, z, k*5, cut_cam) for z in (old, new)]
                    elif i == 5:
                        center = old['logkey'][k*5, 3:6] - .018*old['axis'][k*5]
                        cam = camera(222, 37, .415, center)
                        views = [view(renderer, z, k*5, cam) for z in (old, new)]
                    else:
                        views = render_views(renderer, (old, new), k, i, centers)
                    frame = grip_layout(k, i, views, curves, axes['middle'])
                    annotate(frame, i, k, curves)
                    if k in STILLS[i] or k in (1177, 1189, 1191, 1192, 1196, 1197, 1214):
                        frame.resize((1152, 648)).save(root/f'grip{k}.jpg', quality=95)
                    writer.send(frame.tobytes())
    finally:
        m.geom_rgba[IDS+INDEX+MIDDLE+LEFT_INDEX] = colors
        writer.close()
    small = root/'Grip.mp4'
    subprocess.run([ff.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-i', str(dest),
        '-an', '-vf', 'scale=960:540:flags=lanczos', '-crf', '22', '-pix_fmt', 'yuv420p',
        '-vcodec', 'libx264', '-preset', 'fast', '-threads', '4',
        '-movflags', '+faststart', str(small)], check=True)
    count = sum(CLIPS[i][1]-CLIPS[i][0] for i in ORDER)
    evidence = dict(clips=[[v/100 for v in CLIPS[i]] for i in ORDER], baseline=BASE, trial=key,
                    unload_hz=500, unload_windows_s=RELEASES, unload_limit_rad_s3=ceiling,
                    **changes, full_rms_bin_s=BIN_SECONDS, full_rms_limit_rad_s3=top,
                    gap_window_s=[0., 32.], gap_hz=500, tension_window_s=WIND,
                    trough_half_span_ms=SPAN_MS, trough_limits_N=limits,
                    fourth_window_s=WINDOW, steps_ms=STEPS, native_samples=HZ,
                    jerk_window_s=WINDOW, jerk_plot_axis='linear', jerk_measure='peak_and_rms_left_22',
                    peak_limit_rad_s3=axes['envelope'], rms_limit_rad_s3=axes['jerk'],
                    slip_window_s=WIND, slip_hz=HZ, slip_pad='right_index', right_limit_mm=axes['right'],
                    middle_window_s=WINDOW, middle_hz=HZ, middle_pad='left_middle',
                    middle_display_hz=100, middle_limit_mm=axes['middle'],
                    precut_hz=HZ, precut_start_s=PRECUT_START, precut_tail_ms=TAIL_MS,
                    precut_limit_N=axes['cut'], full_rms_hz=500, full_rms_window_s=[0., 32.],
                    jerk_hz=HZ, tension_hz=HZ, displayed_dt_ms=.5,
                    before=curves[0]['metrics'], after=curves[1]['metrics'],
                    files=[video(dest, count), video(small, count, 960, 540)])
    (root/'grip_checks.json').write_text(json.dumps(evidence, indent=2, allow_nan=False))
    print(dest, small, count, 'frames checked')


if __name__ == '__main__':
    run(sys.argv[1])
