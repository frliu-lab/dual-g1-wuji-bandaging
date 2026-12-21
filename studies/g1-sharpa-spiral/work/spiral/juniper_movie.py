"""Fourth handover: left middle finger travel at two rates, with matched cameras."""
import json
import subprocess
import sys

import numpy as np

from hemlock_movie import (IDS, INDEX, SPAN_MS, STEPS, WIND, WINDOW, ImageDraw,
                           bg, charts, ff, gold, label, layout as previous_layout,
                           load_pair, m, macro_centers, mj, muted, native_curves,
                           render_views, require, shots, stills, teal, video, white)

BASE = 'fogrise1'
ORDER = (3, 2, 0, 1)
MIDDLE = [m.geom('left_middle_'+link+'_visual').id for link in ('PP', 'MP', 'DP')]
VIOLET = [.69, .54, .95]


def validate_middle(z, pair, role, hz):
    """Integrate every saturated axial increment, including those between frames."""
    increments = z['slip_log'][:, 0, 5]
    require(pair['dt_ms'] == 1000 / hz and float(z['dt']) == 1 / hz and
            increments.shape == (round((WIND[1]-WIND[0])*hz),) and
            np.isfinite(increments).all() and (increments >= 0.).all(), 'middle slip log')
    a, b = (round((t-WIND[0])*hz) for t in WINDOW)
    profile = np.r_[0., np.cumsum(increments[a:b])][::hz//1000]
    row = pair[role+'_middle']
    require(len(profile) == len(row['profile_mm']) == 1001, 'middle profile length')
    np.testing.assert_allclose(profile, row['profile_mm'], rtol=0., atol=1.e-10)
    np.testing.assert_allclose([profile[-1], increments.sum(), increments.sum()],
                               [row['path_mm'], row['whole_mm'], pair[role]['path_mm'][5]],
                               rtol=0., atol=1.e-10)
    return row


def slip_card(draw, x, y, k, rows, top, color):
    """All bars use the same full scale; the two figures are elapsed and final travel."""
    draw.rounded_rectangle((x, y, x+411, y+128), 10, fill='#102433')
    label(draw, x+15, y+23, '左中指滑移  mm', 22, white, True)
    label(draw, x+281, y+23, '当前', 20, muted, False, 'rm')
    label(draw, x+394, y+23, '终值', 20, muted, False, 'rm')
    tick = min(1000, max(0, 10*k-round(1000*WINDOW[0])))
    for j, row in enumerate(rows):
        v = row['profile_mm'][tick]
        h = y+64+j*40
        label(draw, x+15, h, f'{STEPS[j]:.2f} ms', 19, muted)
        draw.line((x+105, h, x+185, h), fill='#41596a', width=9)
        length = round(80*v/top)
        if length:
            draw.line((x+105, h, x+105+length, h), fill=color, width=9)
        label(draw, x+281, h, f'{v:.4f}', 23, white, True, 'rm')
        label(draw, x+394, h, f"{row['path_mm']:.4f}", 25, color, True, 'rm')


def layout(k, i, views, curves, top):
    frame = previous_layout(k, i, views, curves)
    if i == 3:
        draw = ImageDraw.Draw(frame)
        draw.rectangle((309, 20, 1100, 84), fill=bg)
        label(draw, 319, 54, '紫色为左中指，观察接卷时的轴向滑移', 28, muted)
        for x, c, color in zip((40, 968), curves, (gold, teal), strict=True):
            a, b = (v['free_after_onset_ms'] for v in c['metrics']['touchdown'])
            draw.rectangle((x+338, 92, x+912, 148), fill=bg)
            label(draw, x+910, 120, f'左食指初触后失压    0.50 ms   {a:.2f} ms     0.25 ms   {b:.2f} ms',
                  20, white, False, 'rm')
            slip_card(draw, x+14, 169, k, c['metrics']['middle'], top, color)
        draw.rectangle((0, 1042, 855, 1079), fill=bg)
        label(draw, 40, 1060, f'滑移累计区间  11.70–12.70 s     两侧量程  0–{top:.2f} mm     掌面间距按 500 Hz 核查。',
              19, muted)
    return frame


def run(key):
    root, _, new = load_pair(key)
    _, _, old = load_pair(BASE)
    report = json.loads((root.parent/(key+'_juniper.json')).read_text(encoding='utf-8'))
    require(key != BASE and report['case'] == key and report['baseline'] == BASE and
            report['passed'] is True and len(report['pairs']) == 2, 'juniper comparison')
    curves = []
    for name, role, z in ((BASE, 'before', old), (key, 'after', new)):
        c = native_curves(root, name, role, z, report)
        with np.load(root.parent/(name+'Half.npz'), allow_pickle=False) as fine:
            c['metrics']['middle'] = [validate_middle(log, pair, role, hz)
                                      for log, pair, hz in zip((z, fine), report['pairs'],
                                                               (2000, 4000), strict=True)]
        curves.append(c)
    high = max(row['path_mm'] for c in curves for row in c['metrics']['middle'])
    top = .02*max(1., float(np.ceil(high/.02)))
    centers = macro_centers(old, curves[0]['faces'])
    limits, axes = charts(curves)
    dest = root/'Sharpa_grip_release.mp4'
    writer = ff.write_frames(str(dest), (1920, 1080), fps=25, codec='libx264',
        macro_block_size=1, output_params=['-crf', '16', '-preset', 'fast',
        '-movflags', '+faststart', '-threads', '4'], ffmpeg_log_level='error')
    writer.send(None)
    colors = m.geom_rgba[IDS+INDEX+MIDDLE].copy()
    try:
        m.geom_rgba[IDS, :3] = [[.91, .58, .30], [.27, .61, .67]]
        with mj.Renderer(m, height=546, width=912, max_geom=3000) as renderer:
            for i in ORDER:
                m.geom_rgba[INDEX+MIDDLE] = colors[len(IDS):]
                m.geom_rgba[MIDDLE if i == 3 else INDEX, :3] = VIOLET
                for k in range(*shots[i][:2]):
                    views = render_views(renderer, (old, new), k, i, centers)
                    frame = layout(k, i, views, curves, top)
                    if k in stills[i] or k in (1177, 1189, 1191, 1196, 1197, 1214):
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
    count = sum(b-a for a, b, *_ in shots)
    evidence = dict(clips=[[v/100 for v in shots[i][:2]] for i in ORDER], baseline=BASE, trial=key,
                    gap_window_s=[0., 32.], gap_hz=500, tension_window_s=WIND,
                    trough_half_span_ms=SPAN_MS, trough_limits_N=limits,
                    fourth_window_s=WINDOW, steps_ms=STEPS, native_samples=[2000,4000],
                    jerk_window_s=WINDOW, jerk_plot_axis='linear', jerk_measure='peak_and_rms_left_22',
                    peak_limit_rad_s3=axes['envelope'], rms_limit_rad_s3=axes['jerk'],
                    slip_window_s=WIND, slip_hz=[2000,4000], slip_pad='right_index',
                    middle_window_s=WINDOW, middle_hz=[2000,4000], middle_pad='left_middle',
                    middle_display_hz=100, middle_limit_mm=top,
                    jerk_hz=[2000,4000], tension_hz=[2000,4000], displayed_dt_ms=.5,
                    before=curves[0]['metrics'], after=curves[1]['metrics'],
                    files=[video(dest, count), video(small, count, 960, 540)])
    (root/'grip_checks.json').write_text(json.dumps(evidence, indent=2, allow_nan=False))
    print(dest, small, count, 'frames checked')


if __name__ == '__main__':
    run(sys.argv[1])
