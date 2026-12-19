"""Synchronized transfer close-ups for arcflow0 and a verified handoff trial.

Render 100 Hz cloth samples at 25 fps. All plots cover the complete winding
window, including the two earlier handoffs outside these close-ups.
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

BASE = 'arcflow0'
FIXED = (9.798, 10.676)
START, END = 5.60, 13.56
# Three contiguous shots, then a replay of the donor's left fingertips.
# Both panels always follow the same baseline path.
shots = [(970, 1070, 174, -54, .376, -.082, (-.010, 0., .040)),
         (1070, 1170, 196, -32, .352, -.062, (0., 0., .034)),
         (1170, 1260, 168, 38, .344, -.027, (0., 0., .017)),
         (1032, 1072, 330, 0, .133, .061, (.012, 0., -.022))]
heading = [('第三次交接', '右腕转向，手指合拢接卷'),
           ('右手持卷', '手腕转动，绷带卷绕过前臂'),
           ('第四次交接', '左手接卷，右手逐渐松开'),
           ('左手特写', '回看第三次交接，观察食指离开卷边')]
stills = [(985, 1008, 1054), (1096, 1146, 1161), (1198, 1228, 1247), (1043, 1052, 1065)]
DIGITS = ('右拇指', '右食指', '右中指', '左拇指', '左食指', '左中指')


def signals(z):
    """Use identical time bounds and full difference stencils in both trials."""
    from handoff_evidence import chain
    fn = z['fn']
    require(fn.shape == (16001, 6) and np.isfinite(fn).all() and
            np.allclose(z['t'], np.arange(16001)/500-START, rtol=0., atol=1.e-9),
            '500 Hz winding clock')
    q = z['q'][:, :29]
    require(q.shape == (16001, 29) and np.isfinite(q).all(), 'right arm and hand')
    # Full-timeline differences, attributed to the center of each 120 ms
    # stencil. Compare with the independent, cropped 9.6–10.8 s calculation.
    third = chain(q[4800:5401])
    delta = np.diff(q[::20], n=3, axis=0)*25**3
    t = (np.arange(len(delta))+1.5)/25.
    use = (FIXED[0] <= t) & (t < FIXED[1])
    window = (START <= t) & (t < END)
    rows = []
    metrics = {}
    for name, cols in (('fingers', slice(7, 29)), ('wrist', slice(4, 7))):
        energy = np.mean(delta[:, cols]**2, axis=1)
        rms = float(np.sqrt(energy[use].mean()))
        require(np.isclose(rms, third[name+'_25']['rms'], rtol=1.e-10, atol=1.e-10),
                'fixed 25 Hz RMS '+name)
        metrics[name+'_25hz_rad_s3'] = rms
        rows.append((t[window], np.sqrt(energy[window])))

    # The 500 Hz plot is a diagnostic. The true peak comes from all 2,000 Hz
    # contact solver steps, including instants between the plotted samples.
    ix = slice(2800, 6780)
    axis_mm = np.array([-38., -29., -47., 38., 47., 29.])
    error = abs(z['h'][ix]*1000.-axis_mm)
    trace = np.max(error*(fn[ix] > .5), axis=1)
    peak = float(z['max_loaded_axial_mm'])
    when, digit, force, value = z['slip_event']
    require(float(z['dt']) == .0005 and START <= when < END and
            digit in range(6) and force > .5 and abs(value-peak) < 1.e-9 and
            trace.max() <= peak+1.e-8, 'full-rate axial peak')
    rows.append((np.arange(2800, 6780)/500, trace))
    metrics.update(max_loaded_axial_mm=peak, peak_s=float(when), peak_digit=int(digit))
    return dict(metrics=metrics, pad=DIGITS[int(digit)], rows=rows,
                load=fn.reshape(-1, 2, 3).sum(axis=2))


def panel(k, i, views, curves):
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
        label(dr, x+125, 120, c.get('name', ''), 22, muted)
        right, left = c['load'][k*5]
        load = f'三指法向力之和     右手  {right:.2f} N      左手  {left:.2f} N'
        label(dr, x+910, 120, load, 24, white, False, 'rm')
        img.paste(im, (x, 155))
        metrics = c['metrics']
        interval = f'{FIXED[0]:.3f}–{FIXED[1]:.3f} s'
        texts = [('右手 22 个指关节加加速度均方根',
                  f"{metrics['fingers_25hz_rad_s3']:.2f} rad/s³", interval),
                 ('右腕 3 个关节加加速度均方根',
                  f"{metrics['wrist_25hz_rad_s3']:.2f} rad/s³", interval),
                 ('绕带全程 · 最大受力轴向偏移',
                  f"{metrics['max_loaded_axial_mm']:.3f} mm",
                  f"{c['pad']}  {metrics['peak_s']:.4f} s")]
        l, r = x+427, x+896
        def xp(s):
            return l + round((s-START)*(r-l)/(END-START))
        for n, (clock, values) in enumerate(c['rows']):
            y = 753+n*90
            metric, value, duration = texts[n]
            dr.rounded_rectangle((x, y-40, x+912, y+40), 7, fill='#152939')
            label(dr, x+15, y-17, metric, 21, muted)
            label(dr, x+15, y+16, value, 25, color, True)
            label(dr, x+370, y+17, duration, 19, white, False, 'rm')
            # Common bounds and full winding timeline even during the replay.
            top = (10.*np.ceil(max(a['rows'][j][1].max() for a in curves for j in (0, 1))/10.)
                   if n < 2 else np.ceil(max(a['metrics']['max_loaded_axial_mm'] for a in curves)))
            top = max(1., top)
            def yp(v):
                return y+30-round(v*60/top)
            dr.rectangle((xp(FIXED[0]), y-34, xp(FIXED[1]), y+34), fill='#305265')
            for tick in (0., top):
                dr.line((l, yp(tick), r, yp(tick)), fill='#557182' if not tick else '#3a5060')
                label(dr, l-8, yp(tick), f'{tick:g}', 17, muted, False, 'rm')
            pts = np.column_stack((l+np.rint((clock-START)*(r-l)/(END-START)),
                                   y+30-np.rint(values*(60/top)))).astype(np.int32)
            dr.line([tuple(p) for p in pts.tolist()], fill=color, width=3)
            px = xp(k/100)
            dr.line((px, y-35, px, y+35), fill=white, width=2)
            if n == 2:
                u, v = xp(metrics['peak_s']), yp(metrics['max_loaded_axial_mm'])
                dr.ellipse((u-6, v-6, u+6, v+6), fill='#ff9378', outline=bg, width=1)
        for sec in (START, 7.5, 9.5, 11.5, END):
            anchor = 'lm' if sec == START else ('rm' if sec == END else 'mm')
            label(dr, xp(sec), 1001, f'{sec:.2f} s', 18, muted, False, anchor)
    label(dr, 40, 1041, '手指与手腕按 25 Hz 计算。色块标出第三次交接的固定统计区间。', 22, white)
    label(dr, 1880, 1041, '下图显示六指受力偏移最大值（500 Hz），红点标出 0.50 ms 步长下的峰值。', 22, muted, False, 'rm')
    return img


def run(key):
    root, _, new = load_pair(key)
    _, _, old = load_pair(BASE)
    def read(name):
        return json.loads((root.parent/name).read_text(encoding='utf-8'))
    report = read(key+'_settle.json')
    require(key != BASE and report['case'] == key and report['baseline'] == BASE and
            report['passed'] is True and len(report['pairs']) == 2, 'settle comparison')
    curves = []
    for name, role, z in ((BASE, 'before', old), (key, 'after', new)):
        rec = read(name+'_record.json')
        for j, pair in enumerate(report['pairs']):
            require(pair[role]['sha256'] == rec['cases'][j]['sha256'], 'settle trace mismatch')
        curves.append(dict(signals(z), name=name))
    dest = root/'Sharpa_grip_release.mp4'
    writer = ff.write_frames(str(dest), (1920, 1080), fps=25, codec='libx264',
        macro_block_size=1, output_params=['-crf', '16', '-preset', 'fast',
        '-movflags', '+faststart', '-threads', '4'], ffmpeg_log_level='error')
    writer.send(None)
    try:
        with mj.Renderer(m, height=546, width=912, max_geom=3000) as renderer:
            for i, (a, b, az, el, dist, offset, shift) in enumerate(shots):
                for k in range(a, b):
                    j = k*5
                    center = old['logkey'][j, 3:6] + offset*old['axis'][j]+shift
                    cam = camera(az, el, dist, center)
                    images = [view(renderer, z, j, cam) for z in (old, new)]
                    frame = panel(k, i, images, curves)
                    if k in stills[i]:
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
                    fixed_window_s=FIXED, displayed_dt_ms=.5,
                    before=curves[0]['metrics'], after=curves[1]['metrics'],
                    files=[video(dest, count), video(small, count, 960, 540)])
    (root/'grip_checks.json').write_text(json.dumps(evidence, indent=2))
    print(evidence)


if __name__ == '__main__':
    run(sys.argv[1])

