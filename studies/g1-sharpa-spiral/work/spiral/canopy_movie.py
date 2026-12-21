"""Paired fourth-transfer RMS jerk, right index slip and left thumb clearance.

The 100 Hz replay shows only the coarse run. Native-rate measurements use
the independent 2000 and 4000 Hz traces. Gap audits use the full 500 Hz
geometry histories. Camera coordinates do not enter the measurements.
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
from reserve_movie import IDS, diagram, facets, shots as previous_shots, stills as previous_stills
from settle_palm import mesh
from settle_gap import check as check_local
from reserve_gap import check as check_global
from catch_evidence import fourth, SAMPLES, WINDOW
from poise_movie import WIND

BASE = 'piersky1'
STEPS = (.5, .25)
ORDER = (2, 0, 1, 3)
INDEX = [m.geom('right_index_'+link+'_visual').id for link in ('PP', 'MP', 'DP')]
shots, stills = list(previous_shots), list(previous_stills)
# At 4.75 s this direction matches the earlier macro shot in the palm frame.
shots[2] = (439, 511, 268.4, -21.4, .122, None, None)
stills[2] = (452, 475, 497)
heading = [('第一次交接', '紫色标记右食指，观察接卷时的轴向滑移'),
           ('第三次交接', '右手接稳，左手卸力并离开卷边'),
           ('左拇指特写', '白圈跟随掌根区域，橙色为拇指掌骨，青色为掌面'),
           ('第四次交接', '左手接回绷带卷，观察指关节的角加加速度')]


def native_trial(z, pair, role, step, gap):
    dt = step*.001
    hz = round(1/dt)
    require(pair['dt_ms'] == step and float(z['dt']) == dt, 'solver step')
    q = z['q']
    require(q.shape == (16001, 58) and np.isfinite(q).all() and
            np.allclose(z['t'], np.arange(16001)/500-WIND[0], rtol=0., atol=1.e-9),
            'joint history')
    # Check synchronization with the separate 500 Hz record. Measure the
    # curves directly from the uninterrupted native 11.68–12.72 s segment.
    clip = q[5840:6360, 36:58]
    raw = z['fourth_left']
    np.testing.assert_array_equal(raw[::hz//500], clip)
    peak = fourth(raw, hz)
    for result, field in ((peak, '_native'), (fourth(clip, 500), '_fourth')):
        recorded = pair[role+field]
        for k in ('peak', 'time_s', 'joint', 'rms'):
            np.testing.assert_allclose(result[k], recorded[k], rtol=1.e-11)
    jerk = np.abs(np.diff(raw, n=3, axis=0))*float(hz)**3
    t = SAMPLES[0]+(np.arange(len(jerk))+1.5)/hz
    take = (t >= WINDOW[0]) & (t < WINDOW[1])
    # Plot the momentary RMS over 22 finger joints. The number printed next
    # to the curve is the RMS over all joints AND all native samples.
    clock, curve = t[take], np.sqrt(np.mean(np.square(jerk[take]), axis=1))
    require(len(curve)==hz and np.isfinite(curve).all(), 'solver sample count')
    np.testing.assert_allclose(np.sqrt(np.mean(np.square(curve))), peak['rms'], rtol=1.e-11)
    n = round((WIND[1]-WIND[0])/dt)
    force = z['force_stats']
    elapsed, tension = force[:, 0], force[:, 1]
    require(elapsed.shape == tension.shape == (n,) and np.isfinite(tension).all() and
            np.allclose(elapsed, WIND[0]+np.arange(n)*dt, rtol=0., atol=1.e-9),
            'winding clock')
    require(abs(tension.min()-pair[role]['min_N']) < 1.e-10 and tension.min()>0.,
            'minimum tension')
    # The contact solver logs a nonnegative axial increment for each loaded,
    # saturated pad. Append the integral at the END of each interval.
    slip = z['slip_log']
    require(slip.shape==(n,2,6), 'slip clock')
    increments = slip[:,0,1]
    require(np.isfinite(increments).all() and (increments>=0.).all(), 'right index trace')
    path = np.r_[0., np.cumsum(increments)]
    np.testing.assert_allclose(path[-1], pair[role]['path_mm'][1], rtol=1.e-10)
    return dict(peak=peak, jerk=(clock, curve), slip=(WIND[0]+np.arange(n+1)*dt, path),
                right_index_mm=float(increments.sum()),
                hz=hz, min_N=float(tension.min()), tension_s=float(elapsed[tension.argmin()]),
                gap_mm=gap['min_mm'], gap_s=gap['time_s'])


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
            # Register the closest pair from the entire run, regardless of
            # whether its time coincides with the 4.75 s close-up.
            projection, _ = facets(z, whole)
            faces = whole['faces']
            trials.append(native_trial(z, pair, role, STEPS[j], whole))
        else:
            with np.load(root.parent/(trace+'.npz'), allow_pickle=False) as fine:
                trials.append(native_trial(fine, pair, role, STEPS[j], whole))
    fn = z['fn']
    require(fn.shape == (16001, 6) and np.isfinite(fn).all(), 'force history')
    summaries = [{k:v for k,v in a.items() if k not in ('jerk','slip')} for a in trials]
    meta = dict(gap_mm=trials[0]['gap_mm'], full_gap_mm=trials[0]['gap_mm'],
                full_gap_s=trials[0]['gap_s'], full_gap_half_mm=trials[1]['gap_mm'],
                full_gap_half_s=trials[1]['gap_s'], native=summaries)
    return dict(name=name, metrics=meta, trials=trials, projection=projection,
                faces=faces, load=fn.reshape(-1, 2, 3).sum(axis=2), index_N=fn[:, 1])


def macro_centers(z, faces):
    """Track the baseline anatomical region with a common camera for both runs."""
    centers = {}
    points = []
    for g, face in zip(IDS, faces, strict=True):
        v, f = mesh(m, g)
        points.append(v[f[face]].mean(axis=0))
    data = mj.MjData(m)
    for k in range(*shots[2][:2]):
        data.qpos[:] = z['body_q'][k*5]
        mj.mj_fwdPosition(m, data)
        centers[k] = np.mean([data.geom_xmat[g].reshape(3, 3)@p+data.geom_xpos[g]
                              for g,p in zip(IDS, points, strict=True)],axis=0)
    return centers


def render_views(renderer, logs, k, i, centers):
    _, _, az, el, dist, offset, shift = shots[i]
    j = k*5
    center = centers[k] if i==2 else logs[0]['logkey'][j, 3:6]+offset*logs[0]['axis'][j]+shift
    cam = camera(az, el, dist, center)
    return [view(renderer, z, j, cam) for z in logs]


def plots(curves):
    """Use the same vertical axes in all four comparisons. Keep every sample."""
    scale = min(1., .060/max(c['metrics']['gap_mm'] for c in curves))
    for c in curves:
        c['layers'] = []
        c['inset'] = diagram(c, scale)
    for key, (lo, hi), unit in (('slip', WIND, .5), ('jerk', WINDOW, 2000.)):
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
                px, py = points[values.argmax() if key=='jerk' else -1]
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
            if row < 2:
                name = ('右食指滑移 mm', '左手 RMS rad/s³')[row]
                lo, hi = (WIND, WINDOW)[row]
                label(dr, x+14, y-18, name, 20, white)
                label(dr, x+14, y+17, f'{lo:.2f}–{hi:.2f} s', 18, muted)
                for j, step in enumerate(STEPS):
                    h = y-19+38*j
                    trial = c['trials'][j]
                    value = f"{trial['right_index_mm']:.5f}" if row == 0 else f"{trial['peak']['rms']:.2f}"
                    label(dr, x+187, h, f'{step:.2f} ms', 18, muted)
                    label(dr, x+381, h, value, 23, color, True, 'rm')
                graph, lo, hi = c['layers'][row]
                img.paste(graph, (x+390, y-39))
                if lo <= k/100 < hi:
                    u = x+437+round((k/100-lo)*458/(hi-lo))
                    dr.line((u, y-35, u, y+35), fill=white, width=2)
            else:
                label(dr, x+14, y-18, '左拇指与掌面 mm', 19, white)
                label(dr, x+14, y+17, '全程最小值', 18, muted)
                for j, step in enumerate(STEPS):
                    h = y-19+38*j
                    label(dr, x+187, h, f'{step:.2f} ms', 18, muted)
                    label(dr, x+381, h, f"{c['trials'][j]['gap_mm']:.5f}", 23, color, True, 'rm')
                img.paste(c['inset'], (x+403, y-43))
                label(dr, x+689, y-20, f"投影定格  {a['full_gap_s']:.3f} s", 18, white)
                bar = round(100*scale)
                dr.line((x+689, y+17, x+689+bar, y+17), fill=white, width=3)
                label(dr, x+700+bar, y+16, '100 μm', 18, white)
        label(dr, x+14, 1018, '绕带期间 · 最低张力', 21, white)
        for j, step in enumerate(STEPS):
            load = c['trials'][j]['min_N']
            label(dr, x+590+302*j, 1018, f"{step:.2f} ms   {load:.5f} N",
                  22, color, True, 'rm')
    label(dr, 40, 1057, '白线表示当前时刻。右食指统计承载时的累计轴向滑移，左手统计 22 个指关节的角加加速度均方根。', 19, muted)
    label(dr, 1880, 1057, '曲线按积分步绘制，间距按 500 Hz 检查。投影取 0.50 ms 仿真的最近面片。', 19, muted, False, 'rm')
    return img


def run(key):
    root, _, new = load_pair(key)
    _, _, old = load_pair(BASE)
    report = json.loads((root.parent/(key+'_canopy.json')).read_text(encoding='utf-8'))
    require(key != BASE and report['case'] == key and report['baseline'] == BASE and
            report['passed'] is True and len(report['pairs']) == 2, 'canopy comparison')
    curves = [measurements(root, BASE, 'before', old, report),
              measurements(root, key, 'after', new, report)]
    centers = macro_centers(old, curves[0]['faces'])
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
            for i in ORDER:
                a, b = shots[i][:2]
                for k in range(a, b):
                    images = render_views(renderer, (old, new), k, i, centers)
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
                    gap_window_s=[0., 32.], gap_hz=500, tension_window_s=WIND,
                    fourth_window_s=WINDOW, steps_ms=STEPS, native_samples=[2000,4000],
                    jerk_window_s=WINDOW, jerk_plot_axis='linear', jerk_measure='rms_left_22',
                    slip_window_s=WIND, slip_hz=[2000,4000], slip_pad='right_index',
                    jerk_hz=[2000,4000], tension_hz=[2000,4000], displayed_dt_ms=.5,
                    before=curves[0]['metrics'], after=curves[1]['metrics'],
                    files=[video(dest, count), video(small, count, 960, 540)])
    (root/'grip_checks.json').write_text(json.dumps(evidence, indent=2, allow_nan=False))
    print(evidence)


if __name__ == '__main__':
    run(sys.argv[1])
