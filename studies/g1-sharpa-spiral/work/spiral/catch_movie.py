"""Fourth handover at 0.25x, paired jerk and slip on their measured clocks.

The camera uses 100 Hz samples of the 0.50 ms simulation. Both jerk curves
come from independent raw 500 Hz joint histories. Left index slip is
integrated per solver step.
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
from poise_movie import signals, render_views, WIND
from settle_gap import check as check_local
from reserve_gap import check as check_global
from handoff_evidence import FIXED

BASE = 'latch2'
FOURTH = (11.70, 12.70)
ORDER = (3, 0, 1, 2)
STEPS = (.5, .25)
INDEX = [m.geom('left_index_'+link+'_visual').id for link in ('PP', 'MP', 'DP')]
heading = [('第一次交接', '回看左手卸力，紫色为左食指'),
           ('第三次交接', '右手再次接稳，左手卸力并离开卷边'),
           ('左拇指特写', '橙色为左拇指掌骨，青色为掌面，白圈标出测量区域'),
           ('第四次交接', '左手接回绷带卷，观察左食指和左手关节的加加速度峰值')]


def fourth(z, pair, role, step):
    """Recompute the peak across all 22 finger joints and the full slip path."""
    dt = step*.001
    require(pair['dt_ms'] == step and float(z['dt']) == dt, 'solver step')
    q = z['q']
    require(q.shape == (16001, 58) and np.isfinite(q).all() and
            np.allclose(z['t'], np.arange(16001)/500-WIND[0], rtol=0., atol=1.e-9),
            'joint history')
    # Difference the complete trajectory, then mask by the center of each
    # four-sample stencil. Do not estimate peaks at video frame rate.
    jerk = np.abs(np.diff(q[:, 36:58], n=3, axis=0))*500**3
    t = (np.arange(len(jerk))+1.5)/500
    take = (t >= FOURTH[0]) & (t < FOURTH[1])
    values = jerk[take]
    clock = t[take]
    require(values.shape == (500, 22), 'fourth handover samples')
    i, k = np.unravel_index(values.argmax(), values.shape)
    peak = dict(peak=float(values[i,k]), time_s=float(clock[i]), joint=int(36+k))
    expected = pair[role+'_fourth']
    require(abs(peak['peak']-expected['peak']) < 1.e-7 and
            abs(peak['time_s']-expected['time_s']) < 1.e-9 and
            peak['joint']==expected['joint'], 'left jerk peak')
    n = round((WIND[1]-WIND[0])/dt)
    elapsed = z['force_stats'][:, 0]
    inc = z['slip_log'][:, 0, 4]
    require(elapsed.shape == inc.shape == (n,) and np.isfinite(inc).all() and
            (inc >= 0.).all() and np.allclose(elapsed, WIND[0]+np.arange(n)*dt,
                                               rtol=0., atol=1.e-9), 'left index trace')
    path = np.r_[0., np.cumsum(inc)]
    require(abs(path[-1]-pair[role]['path_mm'][4]) < 1.e-8, 'left index slip summary')
    return dict(peak=peak, jerk=(clock, values.max(axis=1)),
                slip=(np.linspace(*WIND, n+1), path))


def measurements(root, name, role, z, report):
    rec = json.loads((root.parent/(name+'_record.json')).read_text())
    trials = []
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
            trials.append(fourth(z, pair, role, STEPS[j]))
        else:
            with np.load(root.parent/(trace+'.npz'), allow_pickle=False) as fine:
                trials.append(fourth(fine, pair, role, STEPS[j]))
    curve['trials'] = trials
    curve['index_N'] = z['fn'][:, 4]
    curve['metrics'].update(fourth=trials[0]['peak'], fourth_half=trials[1]['peak'],
                            left_index_loaded_mm=float(trials[0]['slip'][1][-1]),
                            left_index_loaded_half_mm=float(trials[1]['slip'][1][-1]),
                            full_gap_half_mm=whole['min_mm'])
    return curve


def plots(curves):
    """Use the same vertical axes in all four comparisons. Keep every sample."""
    scale = min(1., .060/max(c['metrics']['gap_mm'] for c in curves))
    for c in curves:
        c['layers'] = []
        c['inset'] = diagram(c, scale)
    for key, (lo, hi), unit in (('jerk', FOURTH, 500.), ('slip', WIND, .05)):
        peak = max(t[key][1].max() for c in curves for t in c['trials'])
        top = unit*max(1., np.ceil(peak/unit))
        for c, color in zip(curves, (gold, teal)):
            img = Image.new('RGB', (510, 78), '#152939')
            dr = ImageDraw.Draw(img)
            for j, trial in enumerate(c['trials']):
                clock, values = trial[key]
                y = 34+j*36
                for v in (0., top):
                    h = int(y-round(27*v/top))
                    dr.line((47, h, 505, h), fill='#3a5060')
                    label(dr, 42, h, f'{v:g}', 13, muted, False, 'rm')
                x = 47+np.rint((clock-lo)*458/(hi-lo))
                points = np.column_stack((x, y-np.rint(27*values/top))).astype(np.int32)
                dr.line([tuple(p) for p in points.tolist()], fill=color, width=2)
                if key == 'jerk':
                    px, py = points[values.argmax()]
                    dr.ellipse((px-4, py-4, px+4, py+4), fill=white)
            c['layers'].append((img, lo, hi))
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
        text = f'左食指 {force:.2f} N     三指合计   右 {right:.2f} N    左 {left:.2f} N'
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
            if row < 2:
                name = ('左手峰值 rad/s³', '左食指滑移 mm')[row]
                lo, hi = (FOURTH, WIND)[row]
                label(dr, x+14, y-18, name, 20, white)
                label(dr, x+14, y+17, f'{lo:.2f}–{hi:.2f} s', 18, muted)
                for j, step in enumerate(STEPS):
                    h = y-19+38*j
                    trial = c['trials'][j]
                    value = f"{trial['peak']['peak']:.1f}" if row == 0 else f"{trial['slip'][1][-1]:.5f}"
                    label(dr, x+187, h, f'{step:.2f} ms', 18, muted)
                    label(dr, x+381, h, value, 23, color, True, 'rm')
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
        label(dr, x+14, 1018, '左拇指与掌面全程最小间距', 21, white)
        for j, key in enumerate(('full_gap_mm', 'full_gap_half_mm')):
            label(dr, x+600+292*j, 1018, f"{STEPS[j]:.2f} ms    {a[key]:.5f} mm",
                  22, color, True, 'rm')
    label(dr, 40, 1057, '上图为左手 22 个指关节中最大的加加速度绝对值，按 500 Hz 计算。白点标出第四次交接峰值。', 19, muted)
    label(dr, 1880, 1057, '中图按各自步长累计受力时的轴向滑移。白线为当前时刻。投影为第三次交接局部间距。', 19, muted, False, 'rm')
    return img


def run(key):
    root, _, new = load_pair(key)
    _, _, old = load_pair(BASE)
    report = json.loads((root.parent/(key+'_catch.json')).read_text(encoding='utf-8'))
    require(key != BASE and report['case'] == key and report['baseline'] == BASE and
            report['passed'] is True and len(report['pairs']) == 2, 'catch comparison')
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
        # Tint the three left index links, keeping tactile pad coloring live.
        m.geom_rgba[INDEX, :3] = [.69, .54, .95]
        m.geom_rgba[IDS, :3] = [[.91, .58, .30], [.27, .61, .67]]
        with mj.Renderer(m, height=546, width=912, max_geom=3000) as renderer:
            for i in ORDER:
                a, b = shots[i][:2]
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
    evidence = dict(clips=[[v/100 for v in shots[i][:2]] for i in ORDER], baseline=BASE, trial=key,
                    gap_window_s=[10.15, 10.86], fixed_window_s=FIXED, slip_window_s=WIND,
                    fourth_window_s=FOURTH, steps_ms=STEPS, fourth_samples=500,
                    jerk_window_s=FOURTH, jerk_plot_axis='linear', jerk_measure='max_abs_left_22',
                    joint_hz=500, displayed_dt_ms=.5,
                    before=curves[0]['metrics'], after=curves[1]['metrics'],
                    files=[video(dest, count), video(small, count, 960, 540)])
    (root/'grip_checks.json').write_text(json.dumps(evidence, indent=2, allow_nan=False))
    print(evidence)


if __name__ == '__main__':
    run(sys.argv[1])
