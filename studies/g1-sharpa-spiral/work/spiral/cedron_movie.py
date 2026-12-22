"""Matched before/after replay with native slip and pre-separation force traces."""
import json
import subprocess
import sys

import numpy as np

from bower_evidence import cut_projection, surface
from juniper_movie import (IDS, INDEX, MIDDLE, SPAN_MS, STEPS, VIOLET,
                           WIND, WINDOW, ImageDraw, bg, charts, ff, gold, label, load_pair,
                           m, macro_centers, mj, muted, native_curves, render_views, require,
                           shots, slip_card, stills, teal, validate_middle, video, white)
from canopy_movie import Image, camera, heading, view
from compare import font

BASE = 'hollyj1'
HZ = (2000, 4000)
ORDER = (2, 0, 5, 1, 3, 4)
CLIPS = [s[:2] for s in shots] + [(2020, 2090), (772, 832)]
STILLS = [*stills, (2020, 2045, 2059, 2060, 2062, 2089), (774, 804, 819, 822, 831)]
PRECUT_START = WIND[1]
TAIL_MS = 20


def validate_trial(z, pair, role, hz):
    """Validate chart inputs independently of the 100 Hz video sampling."""
    middle = validate_middle(z, pair, role, hz)
    inc = z['slip_log'][:, 0, 1]
    require(np.isfinite(inc).all() and np.all(inc >= 0.), 'right index slip')
    right = pair[role]['path_mm'][1]
    np.testing.assert_allclose(inc.sum(), right, rtol=0., atol=1.e-10)
    q = z['q'][:, 36:58]
    require(q.shape == (16001, 22) and np.isfinite(q).all(), 'full left finger record')
    jerk = np.diff(q, n=3, axis=0)*500**3
    full = pair[role]['left_stats']['full']
    np.testing.assert_allclose(np.sqrt(np.mean(jerk**2)), full, rtol=1.e-10)
    projection = z['uncut_projection']
    cut = pair[role+'_precut']
    require(cut_projection(projection, hz, cut['end_exclusive_s']) == cut and
            not cut['nonpositive_steps'], 'pre-separation trace')
    opened = np.flatnonzero(z['logkey'][:, 2] == 11)
    require(len(opened) and CLIPS[4][0] < cut['end_exclusive_s']*100 < CLIPS[4][1],
            'cut outside replay')
    np.testing.assert_array_equal(projection[::hz//500],
                                  z['tension'][round(PRECUT_START*500):opened[0]])
    n = hz*TAIL_MS//1000
    return dict(middle=middle, right_mm=right, full_rms_rad_s3=full,
                precut_minima_N=cut['min_N'], precut_time_s=cut['time_s'],
                cut_s=cut['end_exclusive_s'], precut_tail_N=projection[-n:].tolist())


def measurements(root, name, role, z, report):
    c = native_curves(root, name, role, z, report)
    with np.load(root.parent/(name+'Half.npz'), allow_pickle=False) as fine:
        rows = [validate_trial(run, pair, role, hz)
                for run, pair, hz in zip((z, fine), report['pairs'], HZ, strict=True)]
        for suffix, run, pair, hz, row in zip(('', 'Half'), (z, fine), report['pairs'], HZ, rows, strict=True):
            row['solver_gap_mm'] = surface(name+suffix, hz, run['cmc_history'], pair[role])
            require(row['solver_gap_mm'] == pair[role+'_solver_gap_mm'], 'solver-rate gap')
    c['metrics'].update({field: [row[field] for row in rows] for field in rows[0]})
    c['metrics']['retreat_mm'] = [p[role+'_retreat']['travel_mm'] for p in report['pairs']]
    return c


def trace_panel(c, color, ceiling, cut=False):
    """Use the same linear axes for both trials and both integration rates."""
    layer = Image.new('RGB', (912, 80), bg)
    draw = ImageDraw.Draw(layer)
    draw.rounded_rectangle((0, 0, 911, 79), 7, fill='#152939')
    title = '剪断前最低值 N' if cut else '右食指滑移 mm'
    interval = f'末 {TAIL_MS} ms 波形' if cut else '5.60–13.56 s'
    label(draw, 14, 23, title, 20, white)
    label(draw, 14, 57, interval, 18, muted)
    for j, trial in enumerate(c['trials']):
        y = 22+36*j
        label(draw, 187, y, f'{STEPS[j]:.2f} ms', 18, muted)
        if cut:
            values = np.asarray(c['metrics']['precut_tail_N'][j])
            value = f"{c['metrics']['precut_minima_N'][j]:.6f}"
            label(draw, 381, y, value, 23, color, True, 'rm')
            label(draw, 531, y, f"{c['metrics']['precut_time_s'][j]:.5f} s", 18, white, False, 'rm')
            # The first interval begins 20 ms before release. No sample at or
            # after the release instant is counted as tension on an intact web.
            x0 = 593
            xs = np.linspace(x0, 897, len(values), endpoint=False)
        else:
            clock, values = trial['slip']
            x0 = 437
            xs = x0+(clock-WIND[0])*458/(WIND[1]-WIND[0])
        require(0. <= values.min() <= values.max() <= ceiling, 'trace clipped')
        for h, bound in ((y-12, ceiling), (y+12, 0.)):
            draw.line((x0, h, 897, h), fill='#3a5060')
            label(draw, x0-8, h, f'{bound:g}', 13, muted, False, 'rm')
        ys = y+12-24*values/ceiling
        points = np.rint(np.column_stack((xs, ys))).astype(int).tolist()
        draw.line([tuple(p) for p in points], fill=color, width=2)
        if cut and values.min() == c['metrics']['precut_minima_N'][j]:
            x, h = points[values.argmin()]
            draw.ellipse((x-4, h-4, x+4, h+4), fill=white)
    return layer


def prepare(curves):
    limits, axes = charts(curves)
    middle = max(row['path_mm'] for c in curves for row in c['metrics']['middle'])
    axes['middle'] = .02*max(1., float(np.ceil(middle/.02)))
    right = max(max(c['metrics']['right_mm']) for c in curves)
    axes['right'] = .5*max(1., float(np.ceil(right/.5)))
    tail = max(max(row) for c in curves for row in c['metrics']['precut_tail_N'])
    axes['cut'] = max(1., float(np.ceil(tail*20)))/20
    for c, color in zip(curves, (gold, teal), strict=True):
        c['right'] = trace_panel(c, color, axes['right'])
        c['cut'] = trace_panel(c, color, axes['cut'], cut=True)
    return limits, axes


def header(i, c):
    info = c['metrics']
    if i in (0, 1):
        title, values, decimals = '右食指总滑移 mm', info['right_mm'], 5
    elif i == 5:
        title, values, decimals = '卸力时右食指行程 mm', info['retreat_mm'], 5
    elif i == 2:
        title, values, decimals = '逐步最小间距 mm', info['solver_gap_mm'], 6
    elif i == 3:
        title, values, decimals = '全程左手 RMS rad/s³', info['full_rms_rad_s3'], 3
    else:
        title, values, decimals = '剪断前最低张力 N', info['precut_minima_N'], 6
    return f'{title}     0.50 ms   {values[0]:.{decimals}f}     0.25 ms   {values[1]:.{decimals}f}'


def layout(k, i, views, curves, top):
    frame = Image.new('RGB', (1920, 1080), bg)
    draw = ImageDraw.Draw(frame)
    title, action = heading[i] if i < 4 else ('剪断前后', '下方视角隐藏桌面，蓝线标出剪开的带尾')
    if i == 3:
        action = '紫色为左中指，观察接卷时的轴向滑移'
    if i == 5:
        title, action = '第二次交接', '紫色为右食指，左手接稳后右手卸力'
    draw.rectangle((40, 31, 47, 76), fill=teal)
    label(draw, 67, 51, title, 40, white, True)
    label(draw, 319, 54, action, 28, muted)
    label(draw, 1880, 54, f'仿真时间  {k/100:.2f} s     /     画面步长 0.50 ms     /     0.25 倍速',
          27, white, False, 'rm')
    for side, (im, c, color) in enumerate(zip(views, curves, (gold, teal), strict=True)):
        x = 40+side*928
        label(draw, x, 120, ('调整前', '调整后')[side], 31, color, True)
        text = header(i, c)
        if font(21).getlength(c['name']) + font(20).getlength(text) <= 770:
            label(draw, x+120, 120, c['name'], 21, muted)
        label(draw, x+910, 120, text, 20, white, False, 'rm')
        frame.paste(im, (x, 155))
        frame.paste(c['charts'], (x, 706))
        if i == 2:
            cx, cy = x+456, 428
            draw.ellipse((cx-35, cy-35, cx+35, cy+35), outline=bg, width=5)
            draw.ellipse((cx-34, cy-34, cx+34, cy+34), outline=white, width=3)
        elif i == 3:
            slip_card(draw, x+14, 169, k, c['metrics']['middle'], top, color)
            u = x+437+round((k/100-WINDOW[0])*458/(WINDOW[1]-WINDOW[0]))
            for y in (916, 1000):
                draw.line((u, y-35, u, y+35), fill=white, width=2)
        elif i == 4:
            frame.paste(c['cut'], (x, 792))
        else:
            frame.paste(c['right'], (x, 876))
            u = x+437+round((k/100-WIND[0])*458/(WIND[1]-WIND[0]))
            draw.line((u, 881, u, 951), fill=white, width=2)
            for j, trial in enumerate(c['trials']):
                idx = round((k/100-WIND[0])*trial['hz'])
                val = trial['slip'][1][idx]
                y = 898+36*j
                label(draw, x+381, y, f'{val:.5f}', 23, color, True, 'rm')
    if i in (0, 1):
        left = '第三行显示右食指滑移累计值，白线标记当前时刻。上方给出绕带全程的累计值。'
    elif i == 5:
        left = '上方行程取 8.16–8.22 s 的全部轴向位移绝对值之和。第三行为右食指累计滑移。'
    elif i == 2:
        left = '白圈为掌根跟踪区。上方逐步核查全程最小间距，剖面取自 0.50 ms 组的 500 Hz 采样。'
    elif i == 3:
        left = f'左中指滑移累计区间  11.70–12.70 s    量程  0–{top:.2f} mm    全程 RMS 按 500 Hz 计算。'
    else:
        left = '张力为卷端沿布带方向的反力。最低值从 13.56 s 统计至剪断前，白点标记最低值。'
    label(draw, 40, 1060, left, 19, muted)
    label(draw, 1880, 1060, '首行间距按 500 Hz 核查。下方左手角加加速度取第四次交接时的 22 个关节。', 19,
          muted, False, 'rm')
    return frame


def run(key):
    root, _, new = load_pair(key)
    _, _, old = load_pair(BASE)
    report = json.loads((root.parent/(key+'_cedron.json')).read_text(encoding='utf-8'))
    require(key != BASE and report['case'] == key and report['baseline'] == BASE and
            report['passed'] is True and len(report['pairs']) == 2, 'cedron comparison')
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
                    frame = layout(k, i, views, curves, axes['middle'])
                    if k in STILLS[i] or k in (1177, 1189, 1191, 1196, 1197, 1214):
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
