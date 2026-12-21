"""Synchronized, matched cameras with native fourth-transfer peak and RMS curves."""
import json
import subprocess
import sys

import numpy as np
from catch_evidence import SAMPLES
from fir_movie import (IDS, INDEX, ORDER, SPAN_MS, STEPS, WIND, WINDOW, Image, ImageDraw,
                       base_panel, bg, diagram, ff, gold, label, load_pair, m,
                       macro_centers, mj, muted, panel, prepare, render_views, require,
                       shots, stills, teal, video, white)

BASE = 'stonefir1'


def native_curves(root, name, role, z, report):
    """Check each sample of the plotted data against the archived native joint angles."""
    c = prepare(root, name, role, z, report)
    c['metrics']['touchdown'] = [p[role+'_touchdown'] for p in report['pairs']]
    with np.load(root.parent/(name+'_catch.npz'), allow_pickle=False) as native:
        for suffix, trial in zip(('', 'Half'), c['trials'], strict=True):
            hz = trial['hz']
            raw = native[name+suffix]
            require(raw.shape == (round(1.04*hz), 22) and np.isfinite(raw).all(), 'raw finger data')
            a = np.abs(np.diff(raw, n=3, axis=0))*float(hz)**3
            t = SAMPLES[0]+(np.arange(len(a))+1.5)/hz
            keep = (t >= WINDOW[0]) & (t < WINDOW[1])
            clock, rms = trial['jerk']
            np.testing.assert_array_equal(t[keep], clock)
            np.testing.assert_array_equal(np.sqrt(np.mean(a[keep]**2, axis=1)), rms)
            high = a[keep].max(axis=1)
            k = int(high.argmax())
            peak = trial['peak']
            require(len(high) == hz and high[k] == peak['peak'] and clock[k] == peak['time_s']
                    and int(a[keep][k].argmax())+36 == peak['joint'], 'unmatched peak')
            trial['envelope'] = (clock, high)
    return c


def plot(curve, key, ceiling, color):
    """Feed every native sample to the line rasterizer and mark the maximum explicitly."""
    graph = Image.new('RGB', (510, 78), '#152939')
    dr = ImageDraw.Draw(graph)
    lo, hi = WINDOW
    for j, row in enumerate(curve['trials']):
        clock, values = row[key]
        require(0. <= values.min() <= values.max() <= ceiling, 'jerk plot bounds')
        h = 21+36*j
        for tick, val in ((h-12, ceiling), (h+12, 0.)):
            dr.line((47, tick, 505, tick), fill='#3a5060')
            label(dr, 43, tick, f'{val:g}', 13, muted, False, 'rm')
        x = 47+(clock-lo)*458/(hi-lo)
        y = h+12-24*values/ceiling
        points = np.rint(np.column_stack((x, y))).astype(np.int32).tolist()
        dr.line([tuple(p) for p in points], fill=color, width=2)
        px, py = points[values.argmax()]
        dr.ellipse((px-4, py-4, px+4, py+4), fill=white)
    return graph, lo, hi


def charts(curves):
    scale = min(1., .060/max(c['metrics']['gap_mm'] for c in curves))
    traces = [v for c in curves for v in c['trials']]
    troughs = [v for c in curves for v in c['troughs']]
    limits = (float(np.floor(10*min(v.min() for v in troughs))/10),
              float(np.ceil(10*max(v.max() for v in troughs))/10))
    require(limits[1] > limits[0], 'tension limits')
    axes = {}
    for key, step in (('envelope', 5000.), ('jerk', 1000.)):
        high = max(v[key][1].max() for v in traces)
        axes[key] = step*max(1., float(np.ceil(high/step)))
    for c, color in zip(curves, (gold, teal), strict=True):
        c['inset'] = diagram(c, scale)
        c['layers'] = [plot(c, key, top, color) for key, top in axes.items()]
        # Reuse the audited gap inset, winding troughs, and RMS legends.
        layer = base_panel(c, color, scale, limits)
        dr = ImageDraw.Draw(layer)
        y = 42+84*2
        dr.rectangle((7, y-38, 389, y+38), fill='#152939')
        label(dr, 14, y-17, '左手峰值 rad/s³', 20, white)
        label(dr, 14, y+17, '单关节绝对值', 18, muted)
        for j, trial in enumerate(c['trials']):
            h = y-18+36*j
            label(dr, 187, h, f'{STEPS[j]:.2f} ms', 18, muted)
            label(dr, 381, h, f"{trial['peak']['peak']:.1f}", 23, color, True, 'rm')
        c['charts'] = layer
    return limits, axes


def layout(k, i, views, curves):
    frame = panel(k, i, views, curves)
    dr = ImageDraw.Draw(frame)
    dr.rectangle((0, 1042, 1919, 1079), fill=bg)
    label(dr, 40, 1060, '掌面间距按 500 Hz 核查。张力图以绕带最低点为中心。', 19, muted)
    label(dr, 1880, 1060, '下两图为第四次交接时左手 22 个关节的角加加速度。逐步计算最大绝对值及均方根，白点表示各曲线最高值。',
          19, muted, False, 'rm')
    for x, c in zip((40, 968), curves, strict=True):
        dr.rectangle((x+338, 92, x+912, 148), fill=bg)
        if i == 3:
            t1, t2 = (v['peak']['time_s'] for v in c['trials'])
            text = f'峰值时刻   0.50 ms   {t1:.6f} s      0.25 ms   {t2:.6f} s'
            # The first loss of load may last less than one rendered frame.
            # Show both raw solver clocks, including every gap before recontact.
            dr.rounded_rectangle((x+14,169,x+340,265),8,fill='#102433')
            label(dr,x+28,189,'左食指初触后失压总时长',21,white,True)
            for j, touch in enumerate(c['metrics']['touchdown']):
                y=221+j*26
                label(dr,x+28,y,f'{STEPS[j]:.2f} ms',18,muted)
                label(dr,x+329,y,f"{touch['free_after_onset_ms']:.2f} ms",19,white,True,'rm')
                lo,hi=11.84,12.04
                def loc(t):
                    return x+122+round(103*max(0.,min(1.,(t-lo)/(hi-lo))))
                dr.line((loc(lo),y,loc(hi),y),fill='#465767',width=7)
                for event in touch['events']:
                    if event['start_s']<hi and event['stop_exclusive_s']>lo:
                        dr.line((loc(event['start_s']),y,loc(event['stop_exclusive_s']),y),
                                fill=gold if x==40 else teal,width=7)
                if lo<=k/100<hi:
                    u=loc(k/100)
                    dr.line((u,y-8,u,y+8),fill=white,width=2)
        else:
            a, b = (v['right_index_mm'] for v in c['trials'])
            text = f'右食指累计滑移    0.50 ms   {a:.3f} mm     0.25 ms   {b:.3f} mm'
        label(dr, x+910, 120, text, 20, white, False, 'rm')
    return frame


def run(key):
    root, _, new = load_pair(key)
    _, _, old = load_pair(BASE)
    report = json.loads((root.parent/(key+'_hemlock.json')).read_text(encoding='utf-8'))
    require(key != BASE and report['case'] == key and report['baseline'] == BASE and
            report['passed'] is True and len(report['pairs']) == 2, 'hemlock comparison')
    curves = [native_curves(root, BASE, 'before', old, report),
              native_curves(root, key, 'after', new, report)]
    centers = macro_centers(old, curves[0]['faces'])
    limits, axes = charts(curves)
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
                    views = render_views(renderer, (old, new), k, i, centers)
                    frame = layout(k, i, views, curves)
                    if k in stills[i] or k in (1177, 1189, 1191):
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
                    jerk_window_s=WINDOW, jerk_plot_axis='linear', jerk_measure='peak_and_rms_left_22',
                    peak_limit_rad_s3=axes['envelope'], rms_limit_rad_s3=axes['jerk'],
                    slip_window_s=WIND, slip_hz=[2000,4000], slip_pad='right_index',
                    jerk_hz=[2000,4000], tension_hz=[2000,4000], displayed_dt_ms=.5,
                    before=curves[0]['metrics'], after=curves[1]['metrics'],
                    files=[video(dest, count), video(small, count, 960, 540)])
    (root/'grip_checks.json').write_text(json.dumps(evidence, indent=2, allow_nan=False))
    print(dest, small, count, 'frames checked')


if __name__ == '__main__':
    run(sys.argv[1])
