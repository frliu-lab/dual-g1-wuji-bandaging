"""Matched 0.25x replay, with a calibrated projection of the closest facets.

The measurement panel uses the actual 500 Hz sample from the surface audit.
No gap is inferred from pixels or temporally interpolated 100 Hz footage.
"""
import json
import os
import subprocess
import sys

os.environ['NIP_VIEW_SUBDIVISIONS'] = '4'
import numpy as np
from scipy.optimize import minimize
from wbc_view import (Image, ImageDraw, bg, camera, ff, gold, label, m, mj,
                      muted, teal, view, white)
from nip_release import load_pair, require
from nip_media import video
from settle_gap import GEOMS, check as check_gap
from settle_palm import mesh

BASE = 'reliefline3'
START, END = 5.60, 13.56
DIGITS = ('右拇指', '右食指', '右中指', '左拇指', '左食指', '左中指')
THUMB, PALM = '#ffae62', '#62d9df'
IDS = [m.geom(name).id for name in GEOMS]
shots = [(600, 690, 201, -43, .335, -.030, (0., 0., .017)),
         (982, 1090, 266, -26, .371, .025, (-.035, 0., -.018)),
         (1015, 1087, 264, -23, .122, None, None),
         (1170, 1270, 222, 41, .380, .026, (0., 0., .003))]
heading = [('第一次交接', '右手夹住绷带卷，观察承载时的轴向偏移'),
           ('第三次交接', '右手接稳，左手松开并离开卷边'),
           ('左拇指特写', '回看第三次交接，白圈跟随各自的测量区域'),
           ('第四次交接', '左手接回绷带卷，右手松开')]
stills = [(617, 643, 663), (1009, 1041, 1070), (1023, 1044, 1068), (1198, 1228, 1247)]


def facets(z, gap):
    """Register the audited face pair in rendered coordinates.

    Project onto a plane containing the separation vector. The closest
    segment keeps its full length even if a triangle appears edge-on.
    """
    tris = []
    for g, i, count in zip(IDS, gap['faces'], gap['triangles'], strict=True):
        v, f = mesh(m, g)
        require(len(f) == count and 0 <= i < count, 'audited face ID')
        tris.append(v[f[i]])
    data = mj.MjData(m)

    def world(j):
        data.qpos[:] = z['body_q'][j]
        mj.mj_fwdPosition(m, data)
        return np.array([tri @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
                         for tri, g in zip(tris, IDS)])

    pair = world(gap['frame'])
    X, Y = (pair-pair[0, 0])*1000.  # mm, centered for numerical precision
    fit = minimize(lambda w: np.sum((w[:3]@X-w[3:]@Y)**2), np.full(6, 1./3.),
                   bounds=[(0., 1.)]*6, method='SLSQP', options=dict(ftol=1.e-14),
                   constraints=dict(type='eq', fun=lambda w: [w[:3].sum()-1., w[3:].sum()-1.]))
    u, v = fit.x[:3]@X, fit.x[3:]@Y
    length = np.linalg.norm(u-v)
    require(fit.success and abs(length-gap['min_mm']) < 1.e-6, 'closest facets do not match audit')
    normal = (u-v)/length
    # Resolve the other axis along the largest tangential spread of the pair.
    pts = np.vstack((X, Y))
    tangent = pts-pts.mean(axis=0)
    tangent -= (tangent@normal)[:, None]*normal
    axis = np.linalg.svd(tangent, full_matrices=False)[2][0]
    projection = ((pts-(u+v)*.5) @ np.column_stack((axis, normal))).reshape(2, 3, 2)*1000.
    # Follow the same material points, without claiming they remain nearest.
    centers = {}
    for k in range(*shots[2][:2]):
        a, b = world(5*k)
        centers[k] = .5*(fit.x[:3]@a+fit.x[3:]@b)
    return projection, centers


def signals(z, motion, gap):
    fn = z['fn']
    require(fn.shape == (16001, 6) and np.isfinite(fn).all() and
            np.allclose(z['t'], np.arange(16001)/500-START, rtol=0., atol=1.e-9),
            '500 Hz clock')
    q = z['q'][:, 36:58]
    require(q.shape == (16001, 22) and np.isfinite(q).all(), 'left hand angles')
    jerk = np.diff(q, n=3, axis=0)*500**3
    rms = float(np.sqrt(np.mean(jerk**2)))
    require(np.isclose(rms, motion['phases']['all']['left']['raw']['jerk_rad_s3']['rms'],
                       atol=1.e-8, rtol=0.), 'raw 500 Hz jerk mismatch')
    ix = slice(2800, 6780)
    targets = np.array([-38., -29., -47., 38., 47., 29.])
    error = abs(z['h'][ix]*1000.-targets)
    trace = np.max(error*(fn[ix] > .5), axis=1)
    peak = float(z['max_loaded_axial_mm'])
    when, digit, force, value = z['slip_event']
    require(float(z['dt']) == .0005 and START <= when < END and
            digit in range(6) and force > .5 and abs(value-peak) < 1.e-9 and
            trace.max() <= peak+1.e-8, 'full-rate axial peak')
    metrics = dict(left_raw_500hz_rad_s3=rms, max_loaded_axial_mm=peak, peak_s=float(when),
                   peak_digit=int(digit), gap_mm=gap['min_mm'], gap_s=gap['time_s'])
    projection, centers = facets(z, gap)
    return dict(metrics=metrics, pad=DIGITS[int(digit)], name=gap['name'],
                centers=centers, projection=projection, load=fn.reshape(-1, 2, 3).sum(axis=2),
                rows=[((np.arange(len(jerk))+1.5)/500, np.sqrt(np.mean(jerk**2, axis=1))),
                      (np.arange(2800, 6780)/500, trace)])


def diagram(c, scale):
    """Static closest-facet inset, same pixels per micrometre in both panels."""
    img = Image.new('RGB', (270, 86), '#0a1723')
    dr = ImageDraw.Draw(img)
    for tri, color in zip(c['projection'], (THUMB, PALM)):
        xy = tri*np.array([scale, -scale])+[135, 43]
        pts = [tuple(p) for p in xy.tolist()]
        dr.polygon(pts, fill=color)
        dr.line(pts+[pts[0]], fill=color, width=2)
    delta = c['metrics']['gap_mm']*500.*scale
    dr.line((135, 43-delta, 135, 43+delta), fill=white, width=2)
    for y in (43-delta, 43+delta):
        dr.ellipse((132, y-3, 138, y+3), fill=white)
    return img


def plots(curves):
    """Cache unfiltered polylines. Both panels use identical axes."""
    scale = min(1., .060/max(c['metrics']['gap_mm'] for c in curves))
    for c, color in zip(curves, (gold, teal)):
        layers = []
        for n, (clock, values) in enumerate(c['rows']):
            lo, hi = ((0., 32.), (START, END))[n]
            top = (100.*np.ceil(max(a['rows'][0][1].max() for a in curves)/100.)
                   if n == 0 else np.ceil(max(a['metrics']['max_loaded_axial_mm'] for a in curves)))
            top = max(1., top)
            img = Image.new('RGB', (510, 78), '#152939')
            dr = ImageDraw.Draw(img)
            def xp(s):
                return 47+np.rint((s-lo)*458/(hi-lo))
            def yp(v):
                return 68-np.rint(v*58/top)
            for tick in (0., top):
                y = int(yp(tick))
                dr.line((47, y, 505, y), fill='#3a5060')
                label(dr, 42, y, f'{tick:g}', 15, muted, False, 'rm')
            pts = np.column_stack((xp(clock), yp(values))).astype(np.int32)
            dr.line([tuple(p) for p in pts.tolist()], fill=color, width=2)
            if n == 1:
                u, v = int(xp(c['metrics']['peak_s'])), int(yp(c['metrics']['max_loaded_axial_mm']))
                dr.ellipse((u-6, v-6, u+6, v+6), fill='#ff9378', outline=bg, width=1)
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
        texts = [('左手 22 个指关节加加速度均方根', f"{a['left_raw_500hz_rad_s3']:.2f} rad/s³"),
                 ('最大受力轴向偏移', f"{a['max_loaded_axial_mm']:.3f} mm"),
                 ('第三次交接 · 拇指掌骨与掌面最小间距', f"{a['gap_mm']:.4f} mm")]
        for row, (metric, value) in enumerate(texts):
            y = 756+96*row
            dr.rounded_rectangle((x, y-44, x+912, y+44), 7, fill='#152939')
            label(dr, x+14, y-18, metric, 21, muted)
            label(dr, x+14, y+16, value, 25, color, True)
            if row < 2:
                graph, lo, hi = c['layers'][row]
                img.paste(graph, (x+390, y-39))
                u = x+437+round((k/100-lo)*458/(hi-lo))
                dr.line((u, y-35, u, y+35), fill=white, width=2)
                label(dr, x+379, y+16, f'{lo:.2f}–{hi:.2f} s', 19, white, False, 'rm')
                if row == 1:
                    label(dr, x+379, y-18, f"{c['pad']}  {a['peak_s']:.4f} s", 18, white, False, 'rm')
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
    label(dr, 1880, 1057, '曲线与间距取自 500 Hz 记录，红点为 0.50 ms 求解步下的偏移峰值。', 20, muted, False, 'rm')
    return img


def render_views(renderer, logs, k, shot, curves):
    _, _, az, el, dist, offset, shift = shots[shot]
    j = k*5
    common = None if offset is None else logs[0]['logkey'][j, 3:6]+offset*logs[0]['axis'][j]+shift
    return [view(renderer, z, j, camera(az, el, dist, c['centers'][k] if common is None else common))
            for z, c in zip(logs, curves)]


def run(key):
    root, _, new = load_pair(key)
    _, _, old = load_pair(BASE)
    def read(name):
        return json.loads((root.parent/name).read_text(encoding='utf-8'))
    report = read(key+'_reserve.json')
    require(key != BASE and report['case'] == key and report['baseline'] == BASE and
            report['passed'] is True and len(report['pairs']) == 2, 'reserve comparison')
    curves = []
    for name, role, z in ((BASE, 'before', old), (key, 'after', new)):
        rec = read(name+'_record.json')
        motion = read(name+'_motion.json')
        require(motion['sha256'] == rec['cases'][0]['sha256'], 'motion trace mismatch')
        for j, pair in enumerate(report['pairs']):
            sha = rec['cases'][j]['sha256']
            row = pair[role]
            require(row['sha256'] == sha, 'reserve trace mismatch')
            gap = check_gap(name+('Half' if j else ''), sha)
            require(abs(row['window_mm']-gap['min_mm']) < 1.e-8 and
                    0. < row['gap_mm'] <= row['window_mm']+1.e-8 and
                    0. <= row['gap_s'] <= 32., 'full-run and third-transfer gap mismatch')
            if j == 0:
                curve = signals(z, motion, gap)
                curve['metrics'].update(full_gap_mm=row['gap_mm'], full_gap_s=row['gap_s'])
                curves.append(curve)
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
                    gap_window_s=[10.15, 10.86], displayed_dt_ms=.5,
                    before=curves[0]['metrics'], after=curves[1]['metrics'],
                    files=[video(dest, count), video(small, count, 960, 540)])
    (root/'grip_checks.json').write_text(json.dumps(evidence, indent=2))
    print(evidence)


if __name__ == '__main__':
    run(sys.argv[1])

