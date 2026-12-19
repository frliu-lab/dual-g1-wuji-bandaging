"""Left-hand comparison at 0.25x with common timestamps and camera angles.

The first shot shows how the left index receives the reel. The next two
show the release in handoff three and the closest thumb/palm region.
"""
import json
import os
import subprocess
import sys

os.environ['NIP_VIEW_SUBDIVISIONS'] = '4'
import numpy as np
from wbc_view import (Image, ImageDraw, bg, camera, ff, gold, label, m, mj,
                      muted, teal, view, white)
from nip_release import load_pair, require
from nip_media import video
from reserve_movie import IDS, diagram, facets, shots as reserve_shots
from settle_gap import check as check_local
from reserve_gap import check as check_global
from handoff_evidence import energy, jerk

BASE = 'restpad0'
FIXED = (9.798, 10.676)
WIND = (5.60, 13.56)
# Keep the audited macro shot in position 2 so facets tracks the exact same
# 100 Hz frame range. Both clips at each time use the baseline camera.
shots = [(753, 843, 255, 29, .315, .043, (0., 0., 0.)), *reserve_shots[1:]]
heading = [('第二次交接', '左食指接触卷边，左手接住绷带卷'),
           ('第三次交接', '右手接稳，左手卸力并离开卷边'),
           ('左拇指特写', '回看第三次交接，白圈标出测量区域'),
           ('第四次交接', '左手接回绷带卷，右手松开')]
stills = [(778, 788, 814), (1009, 1041, 1070), (1023, 1044, 1068), (1198, 1228, 1247)]


def signals(z, local, whole, row):
    """Derive both curves from native rates and verify their summary values."""
    fn = z['fn']
    require(fn.shape == (16001, 6) and np.isfinite(fn).all() and
            np.allclose(z['t'], np.arange(16001)/500-WIND[0], rtol=0., atol=1.e-9),
            '500 Hz clock')
    # Difference the complete trajectory first. The third finite difference
    # at i is centered at i+1.5, as in silk_stats and handoff_evidence.
    q = z['q']
    require(q.shape == (16001, 58) and np.isfinite(q).all(), 'joint trace')
    delta = np.diff(q[:, 36:58], n=3, axis=0)*500**3
    time = (np.arange(len(delta))+1.5)/500
    use = (FIXED[0] <= time) & (time < FIXED[1])
    rms = float(np.sqrt(np.mean(delta[use]**2)))
    ref = jerk(energy(q[:, np.r_[7:29, 36:58]], 500), 500, FIXED)[1]
    require(np.isclose(rms, ref, atol=1.e-8, rtol=0.), 'fixed 500 Hz left hand RMS')
    if 'fixed_500' in row:
        require(abs(row['fixed_500'][1]-rms) < 1.e-8, 'fixed window summary')

    # slip_log axis 0 stores loaded axial increments in mm. Pad 4 is the
    # left index. Do not mix the 500 Hz light-contact proxy into this sum.
    clock = z['force_stats'][:, 0]
    inc = z['slip_log'][:, 0, 4]
    require(float(z['dt']) == .0005 and len(clock) == 15920 and
            np.allclose(clock, WIND[0]+np.arange(len(clock))*.0005, rtol=0., atol=1.e-9)
            and inc.shape == clock.shape and np.isfinite(inc).all() and (inc >= 0.).all(),
            'loaded axial slip samples')
    path = np.cumsum(inc)
    if 'path_mm' in row:
        require(abs(path[-1]-row['path_mm'][4]) < 1.e-8, 'left index slip summary')
    metrics = dict(left_third_500hz_rad_s3=rms, left_index_loaded_mm=float(path[-1]),
                   gap_mm=local['min_mm'], gap_s=local['time_s'],
                   full_gap_mm=whole['min_mm'], full_gap_s=whole['time_s'])
    projection, centers = facets(z, local)
    return dict(metrics=metrics, name=local['name'], centers=centers, projection=projection,
                load=fn.reshape(-1, 2, 3).sum(axis=2),
                rows=[(time[use], np.sqrt(np.mean(delta[use]**2, axis=1))), (clock, path)])


def plots(curves):
    """Both plots share scales across trials. Keep every unsmoothed sample."""
    scale = min(1., .060/max(c['metrics']['gap_mm'] for c in curves))
    for c, color in zip(curves, (gold, teal)):
        layers = []
        for n, (clock, values) in enumerate(c['rows']):
            lo, hi = (FIXED, WIND)[n]
            unit = 100. if n == 0 else .1
            top = unit*max(1., np.ceil(max(a['rows'][n][1].max() for a in curves)/unit))
            img = Image.new('RGB', (510, 78), '#152939')
            dr = ImageDraw.Draw(img)
            def xp(s):
                return 47+np.rint((s-lo)*458/(hi-lo))
            def yp(v):
                return 68-np.rint(v*58/top)
            if n == 1:
                dr.rectangle((xp(FIXED[0]), 5, xp(FIXED[1]), 73), fill='#30495c')
            for tick in (0., top):
                y = int(yp(tick))
                dr.line((47, y, 505, y), fill='#3a5060')
                label(dr, 42, y, f'{tick:g}', 15, muted, False, 'rm')
            pts = np.column_stack((xp(clock), yp(values))).astype(np.int32)
            dr.line([tuple(p) for p in pts.tolist()], fill=color, width=2 if n == 0 else 3)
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
    label(dr, 1880, 54, f'仿真时间  {k/100:.2f} s      /      0.25 倍速', 27, white, False, 'rm')
    for side, (im, color, c) in enumerate(zip(views, (gold, teal), curves)):
        x = 40 + side*928
        label(dr, x, 120, ['调整前', '调整后'][side], 31, color, True)
        label(dr, x+125, 120, c['name'], 22, muted)
        right, left = c['load'][k*5]
        load = f'三指法向力之和     右手  {right:.2f} N      左手  {left:.2f} N'
        label(dr, x+910, 120, load, 24, white, False, 'rm')
        img.paste(im, (x, 155))
        if i == 2:
            cx, cy = x+456, 428
            dr.ellipse((cx-35, cy-35, cx+35, cy+35), outline=bg, width=5)
            dr.ellipse((cx-34, cy-34, cx+34, cy+34), outline=white, width=3)
        a = c['metrics']
        texts = [('第三次交接 · 左手加加速度均方根', f"{a['left_third_500hz_rad_s3']:.2f} rad/s³"),
                 ('绕带全程 · 左食指受力轴向滑移', f"{a['left_index_loaded_mm']:.3f} mm"),
                 ('第三次交接 · 拇指掌骨与掌面最小间距', f"{a['gap_mm']:.4f} mm")]
        for row, (metric, value) in enumerate(texts):
            y = 756+96*row
            dr.rounded_rectangle((x, y-44, x+912, y+44), 7, fill='#152939')
            label(dr, x+14, y-18, metric, 21, muted)
            label(dr, x+14, y+16, value, 25, color, True)
            if row < 2:
                graph, lo, hi = c['layers'][row]
                img.paste(graph, (x+390, y-39))
                if lo <= k/100 < hi:
                    u = x+437+round((k/100-lo)*458/(hi-lo))
                    dr.line((u, y-35, u, y+35), fill=white, width=2)
                interval = f'{lo:.3f}–{hi:.3f} s' if row == 0 else f'{lo:.2f}–{hi:.2f} s'
                label(dr, x+379, y+16, interval, 19, white, False, 'rm')
            else:
                label(dr, x+379, y+16, '10.15–10.86 s', 19, white, False, 'rm')
                img.paste(c['inset'], (x+403, y-43))
                label(dr, x+689, y-20, f"投影定格  {a['gap_s']:.3f} s", 18, white)
                bar = round(100*scale)
                dr.line((x+689, y+17, x+689+bar, y+17), fill=white, width=3)
                label(dr, x+700+bar, y+16, '100 μm', 18, white)
        label(dr, x+14, 1018, '32 秒全程 · 左拇指掌骨与掌面最小间距', 21, white)
        label(dr, x+560, 1018, f"{a['full_gap_mm']:.4f} mm", 24, color, True, 'rm')
        label(dr, x+892, 1018, f"出现时刻  {a['full_gap_s']:.3f} s", 21, white, False, 'rm')
    label(dr, 40, 1057, '橙色为左拇指掌骨，青色为掌面。面片投影仅对应第三次交接的局部最小间距。', 20, muted)
    label(dr, 1880, 1057, '左手 22 个指关节与间距按 500 Hz 统计，滑移每 0.50 ms 累加。色块对应第三次交接。', 20, muted, False, 'rm')
    return img


def render_views(renderer, logs, k, shot, curves):
    _, _, az, el, dist, offset, shift = shots[shot]
    j = k*5
    # Even in the macro view use one shared world-space camera. Follow the
    # midpoint of the two corresponding measurement regions.
    center = (np.mean([c['centers'][k] for c in curves], axis=0) if offset is None
              else logs[0]['logkey'][j, 3:6]+offset*logs[0]['axis'][j]+shift)
    cam = camera(az, el, dist, center)
    return [view(renderer, z, j, cam) for z in logs]


def run(key):
    root, _, new = load_pair(key)
    _, _, old = load_pair(BASE)
    def read(name):
        return json.loads((root.parent/name).read_text(encoding='utf-8'))
    report = read(key+'_shift.json')
    require(key != BASE and report['case'] == key and report['baseline'] == BASE and
            report['passed'] is True and len(report['pairs']) == 2, 'shift comparison')
    curves = []
    for name, role, z in ((BASE, 'before', old), (key, 'after', new)):
        rec = read(name+'_record.json')
        for j, pair in enumerate(report['pairs']):
            trace = name+('Half' if j else '')
            sha = rec['cases'][j]['sha256']
            row = pair[role]
            require(row['sha256'] == sha, 'shift trace mismatch')
            local = check_local(trace, sha)
            whole = check_global(trace, sha)
            require(abs(whole['window_check']['min_mm']-local['min_mm']) < 1.e-8,
                    'thumb gap window')
            for field, value in (('gap_mm', whole['min_mm']), ('gap_s', whole['time_s']),
                                 ('window_mm', local['min_mm'])):
                if field in row:
                    require(abs(row[field]-value) < 1.e-8, 'gap summary '+field)
            if j == 0:
                curves.append(signals(z, local, whole, row))
    scale = plots(curves)
    dest = root/'Sharpa_grip_release.mp4'
    writer = ff.write_frames(str(dest), (1920, 1080), fps=25, codec='libx264',
        macro_block_size=1, output_params=['-crf', '16', '-preset', 'fast',
        '-movflags', '+faststart', '-threads', '4'], ffmpeg_log_level='error')
    writer.send(None)
    colors = m.geom_rgba[IDS].copy()
    try:
        # Highlight only the two audited visual meshes. Keep all geometry,
        # contacts, poses and cloth visible, including the neighboring links.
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
        m.geom_rgba[IDS] = colors
        writer.close()
    small = root/'Grip.mp4'
    subprocess.run([ff.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-i', str(dest),
        '-an', '-vf', 'scale=960:540:flags=lanczos', '-crf', '22', '-pix_fmt', 'yuv420p',
        '-vcodec', 'libx264', '-preset', 'fast', '-threads', '4',
        '-movflags', '+faststart', str(small)], check=True)
    count = sum(b-a for a, b, *_ in shots)
    evidence = dict(clips=[[a/100, b/100] for a, b, *_ in shots], baseline=BASE, trial=key,
                    gap_window_s=[10.15, 10.86], fixed_window_s=FIXED, slip_window_s=WIND, displayed_dt_ms=.5,
                    before=curves[0]['metrics'], after=curves[1]['metrics'],
                    files=[video(dest, count), video(small, count, 960, 540)])
    (root/'grip_checks.json').write_text(json.dumps(evidence, indent=2))
    print(evidence)


if __name__ == '__main__':
    run(sys.argv[1])

