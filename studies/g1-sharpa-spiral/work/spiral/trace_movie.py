"""First handover at 0.25x with matched solver-rate slip curves.

Video poses come from the 0.50 ms run at 100 Hz. The second slip chart
uses the independent 0.25 ms run at the same elapsed time.
"""
import json
import os
import subprocess
import sys

os.environ['NIP_VIEW_SUBDIVISIONS'] = '4'
import numpy as np
from wbc_view import (Image, ImageDraw, bg, ff, gold, label, m, mj, muted,
                      teal, white)
from nip_release import load_pair, require
from nip_media import video
from reserve_movie import IDS, diagram, shots, stills
from poise_movie import signals, render_views, FULL, WIND
from settle_gap import check as check_local
from reserve_gap import check as check_global
from handoff_evidence import FIXED

BASE = 'airway3'
FIRST = (5.60, 7.00)
STEPS = (.5, .25)
INDEX = [m.geom('right_index_'+link+'_visual').id for link in ('PP', 'MP', 'DP')]
heading = [('第一次交接', '观察紫色右食指在左手松开后与卷面的相对滑移'),
           ('第三次交接', '右手再次接稳，左手卸力并离开卷边'),
           ('左拇指特写', '橙色为左拇指掌骨，青色为掌面，白圈标出测量区域'),
           ('第四次交接', '左手接回绷带卷，右手松开')]


def first_path(z, pair, role, step):
    """Integrate every loaded increment in [5.60, 7.00) independently."""
    dt = step*.001
    require(pair['dt_ms'] == step and float(z['dt']) == dt, 'solver step')
    n = round((WIND[1]-WIND[0])/dt)
    clock = z['force_stats'][:, 0]
    inc = z['slip_log'][:, 0, 1]
    require(clock.shape == inc.shape == (n,) and np.isfinite(inc).all() and
            (inc >= 0.).all() and np.allclose(clock, WIND[0]+np.arange(n)*dt,
                                                rtol=0., atol=1.e-9), 'right index trace')
    end = round((FIRST[1]-FIRST[0])/dt)
    # Store values at interval ends. The first sample at 5.60 s is zero.
    path = np.r_[0., np.cumsum(inc[:end])]
    require(abs(path[-1]-pair[role+'_right_mm'][0]) < 1.e-8 and
            abs(inc.sum()-pair[role]['path_mm'][1]) < 1.e-8, 'right index summary')
    return path


def measurements(root, name, role, z, report):
    rec = json.loads((root.parent/(name+'_record.json')).read_text())
    paths = []
    for j, pair in enumerate(report['pairs']):
        trace = name+('Half' if j else '')
        sha = rec['cases'][j]['sha256']
        row = pair[role]
        require(pair['gates'] and all(pair['gates'].values()) and row['sha256'] == sha,
                'paired trace mismatch')
        local = check_local(trace, sha)
        whole = check_global(trace, sha)
        require(abs(whole['window_check']['min_mm']-local['min_mm']) < 1.e-8,
                'thumb gap window')
        for field, value in (('gap_mm', whole['min_mm']), ('gap_s', whole['time_s']),
                             ('window_mm', local['min_mm'])):
            require(abs(row[field]-value) < 1.e-8, 'gap summary '+field)
        if j == 0:
            curve = signals(z, local, whole, row)
            paths.append(first_path(z, pair, role, STEPS[j]))
        else:
            with np.load(root.parent/(trace+'.npz'), allow_pickle=False) as fine:
                paths.append(first_path(fine, pair, role, STEPS[j]))
    curve['first'] = paths
    curve['index_N'] = z['fn'][:, 1]
    curve['metrics'].update(first_right_mm=float(paths[0][-1]),
                            first_right_half_mm=float(paths[1][-1]),
                            right_index_loaded_half_mm=report['pairs'][1][role]['path_mm'][1])
    return curve


def plots(curves):
    """Two stacked slip traces with the same axes for both steps and both runs."""
    scale = min(1., .060/max(c['metrics']['gap_mm'] for c in curves))
    slip_max = max(p[-1] for c in curves for p in c['first'])
    slip_top = .1*max(1., np.ceil(slip_max/.1))
    jerk_top = 100.*max(1., np.ceil(max(c['rows'][1][1].max() for c in curves)/100.))
    for c, color in zip(curves, (gold, teal)):
        layers = []
        for n, (lo, hi) in enumerate((FIRST, FULL)):
            img = Image.new('RGB', (510, 78), '#152939')
            dr = ImageDraw.Draw(img)
            def xp(s):
                return 47+np.rint((s-lo)*458/(hi-lo))
            if n == 0:
                # Separate rows prevent one time step from obscuring the other.
                for j, path in enumerate(c['first']):
                    y = 34+j*36
                    for v in (0., slip_top):
                        h = int(y-round(27*v/slip_top))
                        dr.line((47, h, 505, h), fill='#3a5060')
                        label(dr, 42, h, f'{v:g}', 13, muted, False, 'rm')
                    xx = xp(np.linspace(lo, hi, len(path)))
                    pts = np.column_stack((xx, y-np.rint(27*path/slip_top))).astype(np.int32)
                    dr.line([tuple(p) for p in pts.tolist()], fill=color, width=3)
            else:
                clock, values = c['rows'][1]
                # Mark the first handover on the full-record high-band plot.
                dr.rectangle((xp(FIRST[0]), 5, xp(FIRST[1]), 73), fill='#30495c')
                def yp(v):
                    return 68-np.rint(58*np.sqrt(v/jerk_top))
                for tick in (0., jerk_top/4., jerk_top):
                    y = int(yp(tick))
                    dr.line((47, y, 505, y), fill='#3a5060')
                    label(dr, 42, y, f'{tick:g}', 15, muted, False, 'rm')
                pts = np.column_stack((xp(clock), yp(values))).astype(np.int32)
                dr.line([tuple(p) for p in pts.tolist()], fill=color, width=2)
            layers.append((img, lo, hi))
        c['layers'] = layers
        c['inset'] = diagram(c, scale)
    return scale


def panel(k, i, views, curves, scale):
    title, action = heading[i]
    img = Image.new('RGB', (1920, 1080), bg)
    dr = ImageDraw.Draw(img)
    dr.rectangle((40, 31, 47, 76), fill=teal)
    label(dr, 67, 51, title, 40, white, True)
    label(dr, 319, 54, action, 28, muted)
    label(dr, 1880, 54, f'仿真时间  {k/100:.2f} s     /     画面步长 0.50 ms     /     0.25 倍速',
          27, white, False, 'rm')
    for side, (im, color, c) in enumerate(zip(views, (gold, teal), curves)):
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
        a = c['metrics']
        for row in range(3):
            y = 756+96*row
            dr.rounded_rectangle((x, y-44, x+912, y+44), 7, fill='#152939')
            if row == 0:
                label(dr, x+14, y-18, '首次右食指滑移', 21, white)
                label(dr, x+14, y+17, '5.60–7.00 s', 19, muted)
                for j, step in enumerate(STEPS):
                    h = y-19+38*j
                    label(dr, x+177, h, f'{step:.2f} ms', 18, muted)
                    label(dr, x+381, h, f"{c['first'][j][-1]:.4f} mm", 21, color, True, 'rm')
            if row == 1:
                label(dr, x+14, y-18, '左手加加速度均方根（>25 Hz）', 21, muted)
                label(dr, x+14, y+16, f"{a['left_above25hz_rad_s3']:.2f} rad/s³", 25, color, True)
                label(dr, x+379, y+16, '0–32 s · 纵轴开方', 19, white, False, 'rm')
            if row < 2:
                graph, lo, hi = c['layers'][row]
                img.paste(graph, (x+390, y-39))
                if lo <= k/100 < hi:
                    u = x+437+round((k/100-lo)*458/(hi-lo))
                    dr.line((u, y-35, u, y+35), fill=white, width=2)
            else:
                label(dr, x+14, y-18, '第三次交接 · 左拇指与掌面最小间距', 21, muted)
                label(dr, x+14, y+16, f"{a['gap_mm']:.4f} mm", 25, color, True)
                label(dr, x+379, y+16, '10.15–10.86 s', 19, white, False, 'rm')
                img.paste(c['inset'], (x+403, y-43))
                label(dr, x+689, y-20, f"投影定格  {a['gap_s']:.3f} s", 18, white)
                bar = round(100*scale)
                dr.line((x+689, y+17, x+689+bar, y+17), fill=white, width=3)
                label(dr, x+700+bar, y+16, '100 μm', 18, white)
        label(dr, x+14, 1018, '32 秒全程 · 左拇指掌骨与掌面最小间距', 21, white)
        label(dr, x+560, 1018, f"{a['full_gap_mm']:.4f} mm", 24, color, True, 'rm')
        label(dr, x+892, 1018, f"出现时刻  {a['full_gap_s']:.3f} s", 21, white, False, 'rm')
    label(dr, 40, 1057, '滑移按各自步长累计受力时的轴向滑动。白线标出当前时刻，色块对应首次交接区间。', 20, muted)
    label(dr, 1880, 1057, '左手 22 个指关节与间距按 500 Hz 统计。投影对应第三次交接的局部最小间距。', 20, muted, False, 'rm')
    return img


def run(key):
    root, _, new = load_pair(key)
    _, _, old = load_pair(BASE)
    report = json.loads((root.parent/(key+'_trace.json')).read_text(encoding='utf-8'))
    require(key != BASE and report['case'] == key and report['baseline'] == BASE and
            report['passed'] is True and len(report['pairs']) == 2, 'trace comparison')
    curves = [measurements(root, BASE, 'before', old, report),
              measurements(root, key, 'after', new, report)]
    scale = plots(curves)
    dest = root/'Sharpa_grip_release.mp4'
    writer = ff.write_frames(str(dest), (1920, 1080), fps=25, codec='libx264',
        macro_block_size=1, output_params=['-crf', '16', '-preset', 'fast',
        '-movflags', '+faststart', '-threads', '4'], ffmpeg_log_level='error')
    writer.send(None)
    colors = m.geom_rgba[IDS+INDEX].copy()
    try:
        # Tint the three right index links, keeping tactile pad coloring live.
        m.geom_rgba[INDEX, :3] = [.69, .54, .95]
        m.geom_rgba[IDS, :3] = [[.91, .58, .30], [.27, .61, .67]]
        with mj.Renderer(m, height=546, width=912, max_geom=3000) as renderer:
            for i, (a, b, *_) in enumerate(shots):
                for k in range(a, b):
                    images = render_views(renderer, (old, new), k, i, curves)
                    frame = panel(k, i, images, curves, scale)
                    if k in stills[i]:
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
    evidence = dict(clips=[[a/100, b/100] for a, b, *_ in shots], baseline=BASE, trial=key,
                    gap_window_s=[10.15, 10.86], fixed_window_s=FIXED, slip_window_s=WIND,
                    first_window_s=FIRST, first_steps_ms=STEPS, first_samples=[len(p)-1 for p in curves[0]['first']],
                    jerk_window_s=FULL, jerk_above_hz=25., jerk_plot_axis='sqrt',
                    joint_hz=500, displayed_dt_ms=.5,
                    before=curves[0]['metrics'], after=curves[1]['metrics'],
                    files=[video(dest, count), video(small, count, 960, 540)])
    (root/'grip_checks.json').write_text(json.dumps(evidence, indent=2, allow_nan=False))
    print(evidence)


if __name__ == '__main__':
    run(sys.argv[1])
