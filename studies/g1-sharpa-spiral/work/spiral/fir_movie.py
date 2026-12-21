"""Matched 0.25x handoff clips with the actual native-rate tension troughs."""
import json
import subprocess
import sys

import numpy as np
from canopy_movie import (IDS, INDEX, ORDER, STEPS, WIND, WINDOW, Image, ImageDraw,
                          bg, ff, gold, heading, label, load_pair, m, macro_centers,
                          measurements, mj, muted, render_views, require,
                          shots, stills, teal, video, white)
from reserve_movie import diagram

BASE = 'torcan0'
SPAN_MS = 10


def trough(z, trial):
    """Keep the real samples around each run's own minimum, including the minimum."""
    force = z['force_stats']
    i = int(force[:, 1].argmin())
    hz = trial['hz']
    np.testing.assert_allclose(force[i, :2], [trial['tension_s'], trial['min_N']],
                               rtol=0., atol=1.e-12)
    n = SPAN_MS*hz//1000
    ix = np.arange(-n, n+1)
    require(0 <= i-n and i+n < len(force), 'minimum near winding boundary')
    np.testing.assert_allclose(force[i+ix, 0]-force[i, 0], ix/hz, rtol=0., atol=1.e-9)
    return force[i+ix, 1].copy()


def prepare(root, name, role, z, report):
    c = measurements(root, name, role, z, report)
    with np.load(root.parent/(name+'Half.npz'), allow_pickle=False) as fine:
        c['troughs'] = [trough(log, trial) for log, trial in zip((z, fine), c['trials'], strict=True)]
    c['metrics']['troughs_N'] = [a.tolist() for a in c['troughs']]
    return c


def plots(curves):
    """Use common upper limits and shared time axes for both solver rates and trials."""
    scale = min(1., .060/max(c['metrics']['gap_mm'] for c in curves))
    for c in curves:
        c['layers'] = []
        c['inset'] = diagram(c, scale)
    for key, (lo, hi), unit in (('slip', WIND, .5), ('jerk', WINDOW, 2000.)):
        peak = max(t[key][1].max() for c in curves for t in c['trials'])
        top = unit*max(1., np.ceil(peak/unit))
        for c, color in zip(curves, (gold, teal)):
            graph = Image.new('RGB', (510, 78), '#152939')
            dr = ImageDraw.Draw(graph)
            for j, trial in enumerate(c['trials']):
                clock, values = trial[key]
                h = 21+36*j
                for tick, val in ((h-11, top), (h+11, 0.)):
                    dr.line((47, tick, 505, tick), fill='#3a5060')
                    label(dr, 42, tick, f'{val:g}', 13, muted, False, 'rm')
                xs = 47+(clock-lo)*458/(hi-lo)
                ys = h+11-22*values/top
                pts = np.rint(np.column_stack((xs, ys))).astype(np.int32).tolist()
                dr.line([tuple(p) for p in pts], fill=color, width=2)
                x, y = pts[values.argmax() if key == 'jerk' else -1]
                dr.ellipse((x-4, y-4, x+4, y+4), fill=white)
            c['layers'].append((graph, lo, hi))
    return scale


def base_panel(c, color, scale, limits):
    """Pre-render the static charts. Keep rows and scales aligned across both sides."""
    layer = Image.new('RGB', (912, 336), bg)
    dr = ImageDraw.Draw(layer)
    low, high = limits
    for row, (name, note) in enumerate((
        ('左拇指与掌面 mm', '全程最小间距'),
        ('绕带最低张力 N', f'低谷前后 {SPAN_MS} ms'),
        ('右食指滑移 mm', f'{WIND[0]:.2f}–{WIND[1]:.2f} s'),
        ('左手 RMS rad/s³', f'{WINDOW[0]:.2f}–{WINDOW[1]:.2f} s'),
    )):
        y = 42+84*row
        dr.rounded_rectangle((0, y-40, 911, y+39), 7, fill='#152939')
        label(dr, 14, y-17, name, 20, white)
        label(dr, 14, y+17, note, 18, muted)
        for j, trial in enumerate(c['trials']):
            h = y-18+36*j
            value = (f"{trial['gap_mm']:.5f}", f"{trial['min_N']:.5f}",
                     f"{trial['right_index_mm']:.5f}", f"{trial['peak']['rms']:.2f}")[row]
            label(dr, 187, h, f'{STEPS[j]:.2f} ms', 18, muted)
            label(dr, 381, h, value, 23, color, True, 'rm')
            if row == 1:
                label(dr, 520, h, f"{trial['tension_s']:.5f} s", 18, white, False, 'rm')
                v = c['troughs'][j]
                xs = np.linspace(593, 897, len(v))
                ys = h+12-24*(v-low)/(high-low)
                for tick, val in ((h-12, high), (h+12, low)):
                    dr.line((593, tick, 897, tick), fill='#3a5060')
                    label(dr, 582, tick, f'{val:.2f}', 13, muted, False, 'rm')
                dr.line(list(zip(xs, ys)), fill=color, width=2)
                x0, y0 = 745, ys[len(v)//2]
                dr.ellipse((x0-4, y0-4, x0+4, y0+4), fill=white)
        if row == 0:
            layer.paste(c['inset'].crop((0, 4, 270, 82)), (403, y-39))
            label(dr, 689, y-17, f"最近面片  {c['metrics']['full_gap_s']:.3f} s", 18, white)
            bar = round(100*scale)
            dr.line((689, y+17, 689+bar, y+17), fill=white, width=3)
            label(dr, 700+bar, y+16, '100 μm', 18, white)
        elif row >= 2:
            layer.paste(c['layers'][row-2][0], (390, y-39))
    return layer


def panel(k, i, views, curves):
    title, action = heading[i]
    img = Image.new('RGB', (1920, 1080), bg)
    dr = ImageDraw.Draw(img)
    dr.rectangle((40, 31, 47, 76), fill=teal)
    label(dr, 67, 51, title, 40, white, True)
    label(dr, 319, 54, action, 28, muted)
    label(dr, 1880, 54, f'仿真时间  {k/100:.2f} s     /     画面步长 0.50 ms     /     0.25 倍速',
          27, white, False, 'rm')
    for side, (im, color, c) in enumerate(zip(views, (gold, teal), curves, strict=True)):
        x = 40 + side*928
        label(dr, x, 120, ['调整前', '调整后'][side], 31, color, True)
        label(dr, x+125, 120, c['name'], 22, muted)
        right, left = c['load'][k*5]
        force = c['index_N'][k*5]
        text = f'右食指 {force:.2f} N     三指合计   右 {right:.2f} N    左 {left:.2f} N'
        label(dr, x+910, 120, text, 24, white, False, 'rm')
        img.paste(im, (x, 155))
        if i == 2:
            cx, cy = x+456, 428
            dr.ellipse((cx-35, cy-35, cx+35, cy+35), outline=bg, width=5)
            dr.ellipse((cx-34, cy-34, cx+34, cy+34), outline=white, width=3)
        img.paste(c['charts'], (x, 706))
        for j, (_, lo, hi) in enumerate(c['layers']):
            if lo <= k/100 < hi:
                u = x+437+round((k/100-lo)*458/(hi-lo))
                y = 706+42+84*(2+j)
                dr.line((u, y-35, u, y+35), fill=white, width=2)
    label(dr, 40, 1060, '拇指与掌面间距按 500 Hz 测量。张力图以各次最低点为中心，白点表示最低值。', 19, muted)
    label(dr, 1880, 1060, '白线跟随播放进度。下两行显示承载期累计轴向滑移与第四次交接左手 22 关节角加加速度均方根。',
          19, muted, False, 'rm')
    return img


def run(key):
    root, _, new = load_pair(key)
    _, _, old = load_pair(BASE)
    report = json.loads((root.parent/(key+'_fir.json')).read_text(encoding='utf-8'))
    require(key != BASE and report['case'] == key and report['baseline'] == BASE and
            report['passed'] is True and len(report['pairs']) == 2, 'fir comparison')
    curves = [prepare(root, BASE, 'before', old, report), prepare(root, key, 'after', new, report)]
    centers = macro_centers(old, curves[0]['faces'])
    scale = plots(curves)
    lo = min(v.min() for c in curves for v in c['troughs'])
    hi = max(v.max() for c in curves for v in c['troughs'])
    limits = (float(np.floor(10*lo)/10), float(np.ceil(10*hi)/10))
    require(limits[1] > limits[0], 'trough chart scale')
    for c, color in zip(curves, (gold, teal), strict=True):
        c['charts'] = base_panel(c, color, scale, limits)
    dest = root/'Sharpa_grip_release.mp4'
    writer = ff.write_frames(str(dest), (1920, 1080), fps=25, codec='libx264',
        macro_block_size=1, output_params=['-crf', '16', '-preset', 'fast',
        '-movflags', '+faststart', '-threads', '4'], ffmpeg_log_level='error')
    writer.send(None)
    colors = m.geom_rgba[IDS+INDEX].copy()
    try:
        m.geom_rgba[INDEX, :3] = [.69, .54, .95]
        m.geom_rgba[IDS, :3] = [[.91, .58, .30], [.27, .61, .67]]
        with mj.Renderer(m, height=546, width=912, max_geom=3000) as renderer:
            for i in ORDER:
                a, b = shots[i][:2]
                for k in range(a, b):
                    images = render_views(renderer, (old, new), k, i, centers)
                    frame = panel(k, i, images, curves)
                    if k in stills[i] or k == 1177:
                        frame.resize((1152, 648)).save(root/f'grip{k}.jpg', quality=95)
                    writer.send(frame.tobytes())
    finally:
        m.geom_rgba[IDS+INDEX] = colors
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
                    jerk_window_s=WINDOW, jerk_plot_axis='linear', jerk_measure='rms_left_22',
                    slip_window_s=WIND, slip_hz=[2000,4000], slip_pad='right_index',
                    jerk_hz=[2000,4000], tension_hz=[2000,4000], displayed_dt_ms=.5,
                    before=curves[0]['metrics'], after=curves[1]['metrics'],
                    files=[video(dest, count), video(small, count, 960, 540)])
    (root/'grip_checks.json').write_text(json.dumps(evidence, indent=2, allow_nan=False))
    print(dest, small, count, 'frames checked')


if __name__ == '__main__':
    run(sys.argv[1])
