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

BASE = 'oakk1'
BIN_SECONDS = .5


def comparison(folder, key):
    report = json.loads((folder / (key + '_elm.json')).read_text(encoding='utf-8'))
    require(key != BASE and report['case'] == key and report['baseline'] == BASE and
            report['passed'] is True and len(report['pairs']) == 2 and
            tuple(report['window_s']) == WINDOW, 'elm comparison')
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
    traces = []
    for suffix, full in zip(('', 'Half'), c['metrics']['full_rms_rad_s3'], strict=True):
        with np.load(folder / (name + '_left' + suffix + '.npz')) as replay, \
             np.load(folder / (name + suffix + '.npz')) as raw:
            q = replay[name + suffix]
            np.testing.assert_array_equal(q, raw['q'][:, 36:58])
            traces.append(bins(q, full))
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
    for c, color in zip(curves, (gold, teal), strict=True):
        c['full_profile'] = profile(c, top, color)
    centers = macro_centers(old, curves[0]['faces'])
    limits, axes = prepare(curves)
    dest = root/'Sharpa_grip_release.mp4'
    writer = ff.write_frames(str(dest), (1920, 1080), fps=25, codec='libx264',
        macro_block_size=1, output_params=['-crf', '16', '-preset', 'fast',
        '-movflags', '+faststart', '-threads', '4'], ffmpeg_log_level='error')
    writer.send(None)
    colors = m.geom_rgba[IDS+INDEX+MIDDLE].copy()
    try:
        m.geom_rgba[IDS, :3] = [[.91, .58, .30], [.27, .61, .67]]
        cut_cam = camera(183, 60, .395, [.32, -.089, .91])
        with mj.Renderer(m, height=546, width=912, max_geom=3000) as renderer:
            for i in ORDER:
                m.geom_rgba[INDEX+MIDDLE] = colors[len(IDS):]
                if i in (0, 1, 3, 5):
                    m.geom_rgba[MIDDLE if i == 3 else INDEX, :3] = VIOLET
                for k in range(*CLIPS[i]):
                    if i == 4:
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
        m.geom_rgba[IDS+INDEX+MIDDLE] = colors
        writer.close()
    small = root/'Grip.mp4'
    subprocess.run([ff.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-i', str(dest),
        '-an', '-vf', 'scale=960:540:flags=lanczos', '-crf', '22', '-pix_fmt', 'yuv420p',
        '-vcodec', 'libx264', '-preset', 'fast', '-threads', '4',
        '-movflags', '+faststart', str(small)], check=True)
    count = sum(CLIPS[i][1]-CLIPS[i][0] for i in ORDER)
    evidence = dict(clips=[[v/100 for v in CLIPS[i]] for i in ORDER], baseline=BASE, trial=key,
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
