"""Matched petal1 close-ups at 0.25x. Only render after both steps pass."""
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


BASE = 'petal1'
# Half-open 100 Hz frame ranges. Both panels follow the same baseline camera.
# The second shot revisits the release from the opposite hand's viewpoint.
shots = [(1015, 1075, 243, -17, .259, .032),
         (1050, 1185, 207, -16, .249, -.035),
         (2320, 2380, 210, -21, .247, .024)]
titles = [
    ('第三次交接', '右手接卷，左食指卸力后撤',
     '从 9.00 秒起逐步累加受力时的轴向滑移。绿色指腹表示受力。'),
    ('右手持卷', '从右手视角回看交接，跟随卷轴继续绕带',
     '偏移取右食指相对目标轴向位置的绝对值。两栏共用机位和量程。'),
    ('放回余卷', '左手转腕，食指保持接触',
     '角速度由左食指远端关节角以 500 Hz 差分所得。正值表示屈曲，负值表示伸展。')]


def signals(z, i):
    """Each row keeps its native timestamps. No decimation of plotted data."""
    a, b = shots[i][:2]
    ix = slice(5*a, 5*b)
    t = np.arange(5*a, 5*b)/500
    normal = ('左食指法向力', 'N', t, z['fn'][ix, 4], 5.)
    if i < 2:
        force = z['force_stats']
        clock = force[:, 0]
        require(len(clock) == 15920 and
                np.allclose(clock, 5.6+np.arange(len(clock))*.0005, rtol=0., atol=1.e-9),
                'winding clock')
        use = (clock >= a/100) & (clock < b/100)
    if i == 0:
        path = z['slip_log'][:, 0, 4]
        require(path.shape == clock.shape and np.isfinite(path).all() and (path >= 0).all(),
                'solver slip increments')
        cumulative = np.cumsum(np.where(clock >= 9., path, 0.))
        total = cumulative[clock < 11.][-1]
        summary = f'9–11 秒累计滑移    {total:.3f} mm'
        rows = [('左食指滑移', 'mm', clock[use], cumulative[use], 1.), normal]
    elif i == 1:
        # The two windows precede the next transfer. Do not label unloaded
        # motion as a loaded offset if an input log ever loses this contact.
        require(np.min(z['fn'][ix, 1]) > .5, 'right index unloaded')
        offset = abs(z['h'][ix, 1]*1000 + 29.)
        summary = f'本段最大偏移（500 Hz）   {offset.max():.3f} mm'
        rows = [('右食指轴向偏移', 'mm', t, offset, 4.),
                ('卷端张力', 'N', clock[use], force[use, 1], .8)]
    else:
        speed = np.diff(np.rad2deg(z['q'][5*a:5*b+1, 44])) * 500
        summary = f'本段角速度绝对峰值    {abs(speed).max():.1f} °/s'
        rows = [('远端角速度', '°/s', t+.001, speed, 80.), normal]
    for _, _, time, values, _ in rows:
        require(len(time) == len(values) and np.isfinite(values).all(), 'plot values')
    return summary, rows


def panel(t, i, views, curves):
    a, b = shots[i][:2]
    title, action, note = titles[i]
    img = Image.new('RGB', (1920, 1080), bg)
    dr = ImageDraw.Draw(img)
    dr.rectangle((40, 31, 47, 76), fill=teal)
    label(dr, 67, 51, title, 40, white, True)
    label(dr, 319, 54, action, 28, muted)
    label(dr, 1880, 54, f'仿真时间  {t:.2f} s      /      0.25 倍速', 27, white, False, 'rm')
    for side, (im, color, (summary, rows)) in enumerate(zip(views, (gold, teal), curves)):
        x = 40 + side*928
        label(dr, x, 120, ['调整前', '调整后'][side], 31, color, True)
        label(dr, x+910, 120, summary, 25, white, False, 'rm')
        img.paste(im, (x, 155))
        for n, (metric, unit, clock, series, scale) in enumerate(rows):
            y = 826 + n*106
            signed = unit == '°/s'
            top = max(scale, 1.05*max(abs(c[1][n][3]).max() for c in curves))
            v = float(np.interp(t, clock, series))
            value = f'{v:.1f}' if signed else f'{v:.3f}'
            dr.rounded_rectangle((x, y-46, x+912, y+46), 7, fill='#152939')
            label(dr, x+16, y, metric, 23, muted)
            label(dr, x+360, y, f'{value} {unit}', 26, color, True, 'rm')
            left, right = x+435, x+895
            def xp(sec):
                return left + round((sec*100-a)*(right-left)/(b-a))
            def yp(val):
                return y-round(val*37/top) if signed else y+36-round(val*72/top)
            for val in ((-top, 0., top) if signed else (0., top)):
                py = yp(val)
                dr.line((left, py, right, py), fill='#557182' if val == 0 else '#283f51')
                label(dr, left-8, py, f'{val:.2g}', 16, muted, False, 'rm')
            dr.line([(xp(s), yp(u)) for s, u in zip(clock, series)], fill=color, width=3)
            px, py = xp(t), yp(v)
            dr.line((px, y-41, px, y+41), fill=white, width=2)
            dr.ellipse((px-5, py-5, px+5, py+5), fill=white)
        label(dr, x+435, 998, f'{a/100:.2f} s', 19, muted)
        label(dr, x+895, 998, f'{b/100:.2f} s', 19, muted, False, 'rm')
    label(dr, 40, 1040, note, 23, white)
    label(dr, 1880, 1040, 'G1   ×   Sharpa Wave    /    步长 0.50 ms', 23, muted, False, 'rm')
    return img


def run(key):
    root, _, new = load_pair(key)
    _, _, old = load_pair(BASE)
    def read(name):
        return json.loads((root.parent/name).read_text(encoding='utf-8'))
    report = read(key+'_velvet.json')
    require(key != BASE and report['case'] == key and report['passed'] is True
            and len(report['pairs']) == 2, 'velvet comparison')
    for j, pair in enumerate(report['pairs']):
        for name, which in ((BASE, 'before'), (key, 'after')):
            require(pair[which]['sha256'] == read(name+'_record.json')['cases'][j]['sha256'],
                    'velvet trace mismatch')
    curves = [[signals(z, i) for z in (old, new)] for i in range(len(shots))]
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
                    cam = camera(az, el, dist, center)
                    images = [view(renderer, z, j, cam) for z in (old, new)]
                    frame = panel(k/100, i, images, curves[i])
                    if k in ((1016, 1045, 1068), (1056, 1100, 1163), (2328, 2350, 2376))[i]:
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

