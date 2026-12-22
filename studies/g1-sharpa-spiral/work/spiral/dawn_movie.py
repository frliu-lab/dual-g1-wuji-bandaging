"""Six matched shots with a native 0.25 ms fourth-transfer peak comparison."""
import json
import subprocess
import sys

import numpy as np

from cedron_movie import (CLIPS, HZ, IDS, INDEX, MIDDLE, ORDER, PRECUT_START, SPAN_MS,
                          STEPS, STILLS, TAIL_MS, VIOLET, WIND, WINDOW, ImageDraw,
                          bg, camera, ff, font, gold, label, layout as grip_layout,
                          load_pair, m, macro_centers, measurements, mj, muted, prepare,
                          render_views, require, teal, video, view, white)

BASE = 'pinec0'


def peak_caption(report):
    """Use the native fine trial, independent of the displayed coarse simulation."""
    from dawn_evidence import fine_peak_change
    require(tuple(report['window_s']) == WINDOW and len(report['pairs']) == 2,
            'fourth transfer interval')
    for pair, step in zip(report['pairs'], STEPS, strict=True):
        require(pair['dt_ms'] == step and pair['gates'] and all(pair['gates'].values()),
                'paired validation')
    fine = report['pairs'][1]
    before = fine['before_native']['peak']
    after = fine['after_native']['peak']
    change = fine_peak_change(report)
    require(0 <= after < before and np.isfinite(before)
            and change == report['fine_peak_change_pct'], 'fine peak change')
    return before, after, change


def caption_parts(peaks, synced=False):
    before, after, change = peaks
    title = '0.25 ms  左手角加加速度峰值' if synced else '0.25 ms   左手峰值'
    return [(title, muted, False),
            (f'{before:,.1f}', gold, True),
            ('→', white, False),
            (f'{after:,.1f}', teal, True),
            ('rad/s³', muted, False),
            (f'下降 {-change:.2f}%', teal, True)]


def annotate(frame, peaks, synced=False):
    """Keep the original film, charts and right-aligned simulation clock untouched."""
    draw = ImageDraw.Draw(frame)
    x, y = (359, 57) if synced else (319, 54)
    draw.rectangle((x-4, 28, 900, 82), fill=bg)
    limit = 1340 if synced else 1120
    for value, color, bold in caption_parts(peaks, synced):
        width = round(font(26, bold).getlength(value))
        require(x + width < limit, 'fine peak caption exceeds header')
        label(draw, x, y, value, 26, color, bold)
        x += width + 14
    if not synced:
        draw.rectangle((40, 1042, 936, 1079), fill=bg)
        label(draw, 40, 1060, '紫色为左中指。滑移和单关节峰值取 11.70–12.70 s，全程 RMS 按 500 Hz 计算。',
              19, muted)
    return frame


def run(key):
    root, _, new = load_pair(key)
    _, _, old = load_pair(BASE)
    report = json.loads((root.parent/(key+'_dawn.json')).read_text(encoding='utf-8'))
    require(key != BASE and report['case'] == key and report['baseline'] == BASE and
            report['passed'] is True and len(report['pairs']) == 2, 'dawn comparison')
    peaks = peak_caption(report)
    curves = [measurements(root, BASE, 'before', old, report),
              measurements(root, key, 'after', new, report)]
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
                    if i == 3:
                        annotate(frame, peaks)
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
                    fine_peak_change_pct=peaks[2],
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
