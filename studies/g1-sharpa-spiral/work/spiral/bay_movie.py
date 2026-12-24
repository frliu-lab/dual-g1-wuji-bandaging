"""Matched robot-only views of the native fourth handoff and thumb clearance."""
import json
import subprocess
import sys

import numpy as np

from ash_movie import (BIN_SECONDS, CLIPS, HZ, IDS, INDEX, LEFT_INDEX, MIDDLE, ORDER,
                       PRECUT_START, RELEASES, SPAN_MS, STEPS, STILLS, TAIL_MS, VIOLET,
                       WIND, WINDOW, ImageDraw, annotate as base_annotate, bg, camera,
                       differences, ff, full_record, gold, grip_layout, label, load_pair,
                       m, macro_centers, measurements, mj, muted, prepare, profile,
                       render_views, require, teal, unload_camera, unload_panel, video,
                       view, white)

BASE = 'ashu2'


def comparison(folder, key):
    report = json.loads((folder / (key + '_bay.json')).read_text(encoding='utf-8'))
    require(key != BASE and report['case'] == key and report['baseline'] == BASE and
            report['passed'] is True and len(report['pairs']) == 2 and
            tuple(report['window_s']) == WINDOW, 'bay comparison')
    for p, step in zip(report['pairs'], STEPS, strict=True):
        require(p['dt_ms'] == step and p['gates'] and all(p['gates'].values()),
                'paired validation')
    require(differences(report)['fine_peak_change_pct'] == report['fine_peak_change_pct'],
            'fine peak label changed')
    return report


def fine_badge(draw, report, x, y):
    """The video is the coarse run. Read both fine-rate peaks from the report."""
    pair = report['pairs'][1]
    change = report['fine_peak_change_pct']
    label(draw, x, y, '0.25 ms  角加加速度峰值', 20, white, True)
    label(draw, x+359, y, f"{pair['before_native']['peak']:,.1f}", 27, gold, True, 'rm')
    label(draw, x+383, y, '→', 24, white, False, 'mm')
    label(draw, x+407, y, f"{pair['after_native']['peak']:,.1f}", 27, teal, True)
    label(draw, x+546, y, 'rad/s³', 21, muted)
    label(draw, x+761, y, f'{change:+.2f}%', 25, white, True, 'rm')


def annotate(frame, i, k, curves, report, badge=fine_badge):
    base_annotate(frame, i, k, curves)
    draw = ImageDraw.Draw(frame)
    if i == 3:
        draw.rectangle((300, 26, 1110, 82), fill=bg)
        badge(draw, report, 324, 53)
        draw.rectangle((40, 1041, 940, 1079), fill=bg)
        label(draw, 40, 1060, '紫色为左中指。全程 RMS 按 500 Hz 计算。第四次交接的峰值与 RMS 取 11.70–12.70 s。', 19, muted)
    if i == 2:
        for x, c, color in zip((40, 968), curves, (gold, teal), strict=True):
            # The panel below shows the sampled gap. Keep the native minimum distinct.
            draw.rectangle((x+226, 90, x+912, 150), fill=bg)
            label(draw, x+246, 120, '积分步最小间距 μm', 21, white)
            for j, step in enumerate(STEPS):
                anchor = x + 670 + j*233
                gap = c['metrics']['solver_gap_mm'][j]
                label(draw, anchor-127, 120, f'{step:.2f} ms', 19, muted, False, 'rm')
                label(draw, anchor, 120, f'{1000.*gap:.5f}', 23, color, True, 'rm')
    return frame


def run(key, *, compare=comparison, badge=fine_badge, deltas=differences, overlay=annotate,
        highlight_index=False):
    root, _, new = load_pair(key)
    report = compare(root.parent, key)
    baseline = report['baseline']
    _, _, old = load_pair(baseline)
    changes = deltas(report)
    curves = [measurements(root, baseline, 'before', old, report),
              measurements(root, key, 'after', new, report)]
    for name, c in zip((baseline, key), curves, strict=True):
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
                if i in (0, 1) or (i == 3 and highlight_index):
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
                    overlay(frame, i, k, curves, report, badge)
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
    evidence = dict(clips=[[v/100 for v in CLIPS[i]] for i in ORDER], baseline=baseline, trial=key,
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
