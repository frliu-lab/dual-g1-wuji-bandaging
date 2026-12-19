"""Matched slow motion of two left releases and the last handoff.

Read the original solver tension and 500 Hz pad logs. The plotted paths
include compliant motion and rolling, and do not measure friction slip.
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
from feather_drag import drag


BASE = 'velvet2'
# Frame ranges are half-open at 100 Hz. Look across the edge of the reel
# from the left index side. Both panels use exactly the same camera path.
shots = [(632, 672, 330, 0, .133, .061),
         (1032, 1072, 330, 0, .133, .061),
         (1170, 1270, 176, 42, .340, .008)]
BINS = (5.60, 7., 9., 11., 12.25, 13.56)


def release(z, i):
    """Cumulative paths credited at the end of each contiguous 2 ms step."""
    event = drag(z)['events'][2*i]
    a, b = shots[i][:2]
    start, stop = 5*a, 5*b
    # Match feather_drag's midpoint split, including the step into zero
    # command. Never integrate across even a single zero-force endpoint.
    free = z['grip'][2800:6780, 1] == 0.
    gaps = np.flatnonzero(np.diff(np.r_[False, free, False])).reshape(-1, 2)
    begin, end = gaps[i]+2800
    mid = (begin+end)//2
    require(event['phase'] == 'release' and start < begin < stop, 'release clock')
    h = z['h'][begin-1:mid+1, 4]*1000
    f = z['fn'][begin-1:mid+1, 4]
    low = np.minimum(f[:-1], f[1:])
    hit = low > 0.
    weak = hit & (low <= .5)
    steps = np.arange(begin, mid+1)
    move = np.abs(np.diff(h))
    require(not hit.any() or steps[hit].max() < stop, 'release extends beyond shot')
    require(2*hit.sum() == event['contact_ms'], 'contact time')
    paths = []
    for mask, name in ((hit, 'path_mm'), (weak, 'weak_mm')):
        path = np.zeros(stop-start)
        path[steps[mask]-start] = move[mask]
        path = np.cumsum(path)
        require(np.isclose(path[-1], event[name], atol=1.e-10, rtol=0.), name)
        paths.append(path)
    t = np.arange(start, stop)/500
    title = f"卸力后接触    {event['contact_ms']} ms       累计轴向移动    {paths[0][-1]:.3f} mm"
    rows = [('轻触累计移动', 'mm', t, paths[1], 12.),
            ('左食指法向力', 'N', t, z['fn'][start:stop, 4], 4.)]
    return title, rows, None


def winding(z):
    f = z['force_stats']
    t, tension = f[:, 0], f[:, 1]
    require(len(t) == 15920 and np.allclose(t, 5.6+np.arange(len(t))*.0005,
            rtol=0., atol=1.e-9), 'winding clock')
    require(np.isfinite(tension).all() and tension.min() > 0., 'invalid tension')
    # Expose every interval minimum alongside the entire raw series. Only the
    # second row is zoomed in. No interpolation or filtering of the minima.
    windows = np.split(np.arange(len(f)), np.searchsorted(t, BINS[1:-1]))
    minima = [p[tension[p].argmin()] for p in windows]
    k = tension.argmin()
    a, b = shots[2][:2]
    span = (t >= a/100) & (t < b/100)
    title = f'最低点    {t[k]:.4f} s       绕带峰值    {tension.max():.4f} N'
    rows = [('全程最低张力', 'N', t, tension, .9),
            ('当前卷端张力', 'N', t[span], tension[span], .9)]
    return title, rows, minima


def panel(t, i, views, curves):
    a, b = shots[i][:2]
    title = ('第一次交接', '第三次交接', '第四次交接')[i]
    action = '左食指卸力，指腹离开卷边' if i < 2 else '左手接稳卷轴，右手逐渐松开'
    img = Image.new('RGB', (1920, 1080), bg)
    dr = ImageDraw.Draw(img)
    dr.rectangle((40, 31, 47, 76), fill=teal)
    label(dr, 67, 51, title, 40, white, True)
    label(dr, 319, 54, action, 28, muted)
    label(dr, 1880, 54, f'仿真时间  {t:.2f} s      /      0.25 倍速', 27, white, False, 'rm')
    for side, (im, color, (summary, rows, minima)) in enumerate(zip(views, (gold, teal), curves)):
        x = 40 + side*928
        label(dr, x, 120, ['调整前', '调整后'][side], 31, color, True)
        label(dr, x+910, 120, summary, 25, white, False, 'rm')
        img.paste(im, (x, 155))
        for n, (metric, unit, clock, series, scale) in enumerate(rows):
            y = 826 + n*106
            full = i == 2 and n == 0
            lo, hi = (BINS[0], BINS[-1]) if full else (a/100, b/100)
            top = max(scale, np.ceil(10*max(c[1][n][3].max() for c in curves))/10.)
            v = float(np.interp(t, clock, series))
            value = f'{series.min():.4f}' if full else f'{v:.3f}'
            dr.rounded_rectangle((x, y-46, x+912, y+46), 7, fill='#152939')
            label(dr, x+16, y, metric, 23, muted)
            label(dr, x+360, y, f'{value} {unit}', 26, color, True, 'rm')
            left, right = x+423, x+895
            def xp(sec):
                return left + round((sec-lo)*(right-left)/(hi-lo))
            def yp(val):
                return y+36-round(val*72/top)
            if full:
                dr.rectangle((xp(a/100), y-40, xp(b/100), y+40), fill='#30465b')
            for val in (0., top):
                py = yp(val)
                dr.line((left, py, right, py), fill='#557182' if val == 0 else '#283f51')
                label(dr, left-8, py, f'{val:g}', 16, muted, False, 'rm')
            if i < 2 and n == 1:
                dr.line((left, yp(.5), right, yp(.5)), fill='#e79988', width=2)
            # Rasterize the full polyline, retaining even single solver-step troughs.
            xx = left+np.rint((clock-lo)*(right-left)/(hi-lo))
            yy = y+36-np.rint(series*(72/top))
            points = np.column_stack((xx, yy)).astype(np.int32)
            dr.line([tuple(p) for p in points.tolist()], fill=color, width=2 if full else 3)
            px, py = xp(t), yp(v)
            dr.line((px, y-41, px, y+41), fill=white, width=2)
            if full:
                for k in minima:
                    u, w = points[k].tolist()
                    dr.ellipse((u-5, w-5, u+5, w+5), fill='#fa9b85', outline=bg, width=1)
            else:
                dr.ellipse((px-5, py-5, px+5, py+5), fill=white)
        if i == 2:
            label(dr, x, 1002, '分段最低值（N）', 20, muted)
            for j, k in enumerate(minima):
                label(dr, x+250+j*147, 1002, f'{rows[0][3][k]:.4f}', 22, white, True, 'mm')
        else:
            label(dr, x+423, 1002, f'{a/100:.2f} s', 19, muted)
            label(dr, x+895, 1002, f'{b/100:.2f} s', 19, muted, False, 'rm')
    note = ('松开指令后，两端均受力且至少一端不超过 0.5 N 的 2 ms 区间计为轻触。移动含滚动与形变。'
            if i < 2 else '全程张力按 5.60、7、9、11、12.25、13.56 秒分段，红点标出各段最低值。下图放大 11.70–12.70 秒。')
    label(dr, 40, 1042, note, 22, white)
    label(dr, 1880, 1042, 'G1   ×   Sharpa Wave    /    步长 0.50 ms', 22, muted, False, 'rm')
    return img


def run(key):
    root, _, new = load_pair(key)
    _, _, old = load_pair(BASE)
    def read(name):
        return json.loads((root.parent/name).read_text(encoding='utf-8'))
    report = read(key+'_glide.json')
    require(key != BASE and report['case'] == key and report['passed'] is True
            and len(report['pairs']) == 2, 'glide comparison')
    for j, pair in enumerate(report['pairs']):
        for name, which in ((BASE, 'before'), (key, 'after')):
            require(pair[which]['sha256'] == read(name+'_record.json')['cases'][j]['sha256'],
                    'glide trace mismatch')
    curves = [[release(z, i) if i < 2 else winding(z) for z in (old, new)] for i in range(len(shots))]
    dest = root/'Sharpa_grip_release.mp4'
    writer = ff.write_frames(str(dest), (1920, 1080), fps=25, codec='libx264',
        macro_block_size=1, output_params=['-crf', '16', '-preset', 'fast',
        '-movflags', '+faststart', '-threads', '4'], ffmpeg_log_level='error')
    writer.send(None)
    try:
        with mj.Renderer(m, height=610, width=912, max_geom=3000) as renderer:
            for i, (a, b, az, el, dist, offset) in enumerate(shots):
                for k in range(a, b):
                    j = k*5
                    center = old['logkey'][j, 3:6] + offset*old['axis'][j]
                    if i < 2:
                        center = center+np.array([.012, 0., -.022])
                    cam = camera(az, el, dist, center)
                    images = [view(renderer, z, j, cam) for z in (old, new)]
                    frame = panel(k/100, i, images, curves[i])
                    if k in ((643, 652, 664), (1043, 1052, 1064), (1176, 1238, 1268))[i]:
                        frame.resize((1152, 648)).save(root/f'grip{k}.jpg', quality=95)
                    writer.send(frame.tobytes())
    finally:
        writer.close()
    small = root/'Grip.mp4'
    subprocess.run([ff.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-i', str(dest),
        '-an', '-vf', 'scale=960:540:flags=lanczos', '-crf', '22', '-pix_fmt', 'yuv420p',
        '-vcodec', 'libx264', '-preset', 'fast', '-threads', '4',
        '-movflags', '+faststart', str(small)], check=True)
    count = sum(b-a for a, b, *_ in shots)
    evidence = dict(clips=[[a/100, b/100] for a, b, *_ in shots], baseline=BASE, trial=key,
                    files=[video(dest, count), video(small, count, 960, 540)])
    (root/'grip_checks.json').write_text(json.dumps(evidence, indent=2))
    print(evidence)


if __name__ == '__main__':
    run(sys.argv[1])

