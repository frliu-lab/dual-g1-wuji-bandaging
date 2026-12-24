"""Local-only fourth-transfer close-up with the two native 0.50 ms traces."""
import json
import sys

import numpy as np
from PIL import Image, ImageDraw

from bay_movie import VIOLET, bg, gold, label, muted, teal, white
from catch_evidence import SAMPLES, WINDOW, fourth
from cove_movie import BASE, coarse_badge, comparison, verify_badges
from hemlock_sync import (START, END, ROOT, camera, check, digest, ff, human, load_pair,
                          m, mj, minimum, native_rms, require, video, view)

HZ, FPS = 2000, 25
TICKS = np.arange(START, END)
FILE = 'Human_G1_Sharpa_focus.mp4'
DIGITS = {'thumb': '拇指', 'index': '食指', 'middle': '中指', 'ring': '无名指', 'pinky': '小指'}


def anatomy(joint):
    # Logged q[36:58] corresponds to G1+Sharpa's body_q[29:51]. The free base
    # contributes seven qpos entries for a single MuJoCo joint.
    require(36 <= joint < 58, 'left hand joint')
    model_joint, = np.flatnonzero(m.jnt_qposadr == joint - 7)
    name = m.joint(int(model_joint)).name
    side, digit, _ = name.split('_', 2)
    require(side == 'left' and digit in DIGITS, 'left finger mapping')
    return name, digit


def envelope(z, row):
    q = z['fourth_left']
    require(float(z['dt']) == 1 / HZ and fourth(q, HZ) == row, 'coarse fourth measurements')
    np.testing.assert_array_equal(q[::HZ//500], z['q'][5840:6360, 36:58])
    np.testing.assert_array_equal(z['body_q'][5*TICKS, 29:51], z['q'][5*TICKS, 36:58])
    jerk = np.abs(np.diff(q, n=3, axis=0))*float(HZ)**3
    time = SAMPLES[0] + (np.arange(len(jerk)) + 1.5)/HZ
    keep = (time >= WINDOW[0]) & (time < WINDOW[1])
    t, peak = time[keep], jerk[keep].max(axis=1)
    require(len(t) == HZ and peak.max() == row['peak'] and t[peak.argmax()] == row['time_s'],
            'native envelope')
    return t, peak


def bounds_for(name, fingerprint):
    audit = json.loads((ROOT/(name + '_audit.json')).read_text(encoding='utf-8'))
    require(audit['sha256'] == fingerprint and audit['pass'] and all(audit['gates'].values()),
            'unverified coarse trajectory')
    bounds = audit['overlaps_s'][3]
    require(START/100 <= bounds[0] < bounds[1] <= END/100, 'fourth overlap')
    return bounds


def inputs(key, report):
    dest, details, z = load_pair(key)
    pair = report['pairs'][0]
    require(details['main']['sha256'] == pair['after']['sha256'], 'current coarse replay')
    check(key, pair['after']['sha256'])
    check(report['baseline'], pair['before']['sha256'])
    path = ROOT/(report['baseline']+'.npz')
    require(digest(path) == pair['before']['sha256'], 'baseline fingerprint')
    with np.load(path, allow_pickle=False) as old:
        waves = [envelope(old, pair['before_native']), envelope(z, pair['after_native'])]
    minimum(z, pair, HZ)
    native_rms(z, pair, HZ)
    np.testing.assert_allclose(z['t'][5*TICKS]+5.6, TICKS/100, atol=1.e-9, rtol=0.)
    force = z['force_stats'][(TICKS-560)*(HZ//100)]
    np.testing.assert_allclose(force[:, 0], TICKS/100, atol=1.e-9, rtol=0.)
    np.testing.assert_array_equal(force[:, 1], z['tension'][5*TICKS])
    loads = z['fn'].reshape(-1, 2, 3).sum(axis=2)[5*TICKS]
    require(loads.shape == (160, 2) and np.isfinite(loads).all() and loads.min() >= 0.,
            'coarse hand loads')
    return dest, z, loads, waves


def metadata(key, report, source):
    pair = report['pairs'][0]
    old, new = pair['before_native'], pair['after_native']
    return dict(file=FILE, trial=key, baseline=report['baseline'], transfer_number=4, displayed_dt_ms=.50,
                frames=160, size=[1920,1080], fps=FPS, speed=.25, source_matches=160,
                robot_matches=160, chart_matches=160, distinct_reference_frames=40,
                reference_frame_range=[146,186], source_range_s=[80.84,82.44],
                simulation_range_s=[11.44,13.04], source_sha256=digest(source),
                shared_load_s=bounds_for(key, pair['after']['sha256']),
                baseline_shared_load_s=bounds_for(report['baseline'], pair['before']['sha256']),
                simulation_sha256=pair['after']['sha256'], baseline_sha256=pair['before']['sha256'],
                fine_sha256=report['pairs'][1]['after']['sha256'], before_native=old, after_native=new,
                jerk_hz=HZ, jerk_samples=HZ, jerk_window_s=list(WINDOW), jerk_plot_axis='linear',
                jerk_limit_rad_s3=1000.*max(1.,float(np.ceil(max(old['peak'],new['peak'])/1000.))),
                before_peak_joint=anatomy(old['joint'])[0], after_peak_joint=anatomy(new['joint'])[0],
                highlighted_digit=anatomy(new['joint'])[1],
                coarse_peak_change_pct=report['coarse_peak_change_pct'])


def xp(t):
    return 625 + (100*t-START)*1225/(END-START)


def chart(waves, info):
    # Plot all 2,000 jerk samples from each trial. Each row's shaded interval
    # uses its own measured transfer times, even if those times differ.
    strip = Image.new('RGB', (1920, 245), bg)
    draw = ImageDraw.Draw(strip)
    top = info['jerk_limit_rad_s3']
    label(draw, 40, 29, '左手 22 关节角加加速度最大绝对值    rad/s³', 23, white, True)
    label(draw, 625, 29, '2,000 Hz     /     11.70–12.70 s', 21, muted)
    label(draw, 1850, 29, '阴影表示共同持卷，白点标出峰值', 21, muted, False, 'rm')
    for i, ((ts, amp), role, title, col) in enumerate(zip(
            waves, ('before', 'after'), ('调整前', '调整后'), (gold, teal), strict=True)):
        y = 87 + 78*i
        digit = anatomy(info[role + '_native']['joint'])[1]
        label(draw, 40, y, title, 24, col, True)
        label(draw, 152, y, DIGITS[digit], 23, white, True)
        label(draw, 376, y, f'{amp.max():,.1f}', 28, col, True, 'rm')
        label(draw, 528, y, f'{ts[amp.argmax()]:.5f} s', 20, white, False, 'rm')
        bounds = info['shared_load_s' if i else 'baseline_shared_load_s']
        left, right = [round(xp(t)) for t in bounds]
        draw.rectangle((left, y-29, right, y+29), fill='#253f52')
        for yy, v in ((y-29, top), (y+29, 0)):
            label(draw, 613, yy, f'{v:g}', 16, muted, False, 'rm')
            draw.line((625, yy, 1850, yy), fill='#38485d')
        require(0 <= amp.min() <= amp.max() <= top, 'jerk chart clipping')
        pts = np.rint(np.column_stack((xp(ts), y+29-58*amp/top))).astype(int).tolist()
        draw.line([tuple(pt) for pt in pts], fill=col, width=2)
        u, v = pts[amp.argmax()]
        draw.ellipse((u-5, v-5, u+5, v+5), fill=white)
    for t in (START/100, WINDOW[0], 11.95, 12.2, 12.45, WINDOW[1], END/100):
        label(draw, round(xp(t)), 221, f'{t:.2f} s', 18, muted, False, 'mm')
    label(draw, 40, 221, '指名对应峰值所在手指，白线跟随当前仿真时间', 19, muted)
    return strip


def layout(k, ref, sim, strip, loads, limit, tension, info, report):
    frame = Image.new('RGB', (1920, 1080), bg)
    frame.paste(ref, (40, 163))
    frame.paste(sim, (968, 163))
    frame.paste(strip, (0, 835))
    draw = ImageDraw.Draw(frame)
    draw.rectangle((40, 34, 47, 81), fill=teal)
    label(draw, 70, 55, '第四次交接', 43, white, True)
    coarse_badge(draw, report, 365, 56)
    label(draw, 1880, 56, f'仿真时间   {k/100:.2f} s       /       0.25 倍速', 29, white, False, 'rm')
    label(draw, 40, 125, '真人示范', 31, white, True)
    label(draw, 952, 125, '有来医生    ·    原片 25 帧/秒', 23, muted, False, 'rm')
    label(draw, 968, 125, 'G1  ×  Sharpa', 31, teal, True)
    part = DIGITS[info['highlighted_digit']]
    label(draw, 1880, 125, f'调整后    ·    0.50 ms 步长    ·    紫色标记左{part}', 23, muted, False, 'rm')
    bounds = info['shared_load_s']
    phase = '右手持卷' if k/100 < bounds[0] else ('双手共同持卷' if k/100 < bounds[1] else '左手持卷')
    draw.rounded_rectangle((984, 178, 1404, 332), 10, fill='#102433')
    label(draw, 1003, 204, phase, 23, white, True)
    label(draw, 1385, 204, f'卷端张力  {tension:.3f} N', 21, white, False, 'rm')
    for j, name in enumerate(('右手', '左手')):
        y = 244 + 34*j
        label(draw, 1003, y, name, 21, white)
        label(draw, 1385, y, f'{loads[j]:.2f} N', 21, teal, True, 'rm')
        draw.rectangle((1072, y-4, 1262, y+4), fill='#3a5060')
        n = round(loads[j]*190/limit)
        require(0 <= n <= 190, 'force bar clipping')
        if n:
            draw.rectangle((1072, y-4, 1071+n, y+4), fill=teal)
    label(draw, 1003, 310, f'每手三指法向力之和    ·    满格 {limit:g} N', 19, muted)
    u = round(xp(k/100))
    draw.line((u, 888, u, 1034), fill=white, width=2)
    return frame


def check_video(dest, ref, targets, info):
    path = dest/FILE
    item = video(path, END-START)
    stream = ff.read_frames(str(path), pix_fmt='rgb24')
    errors = []
    try:
        next(stream)
        for i, (data, (robot, graph)) in enumerate(zip(stream, targets, strict=True)):
            rgb = np.frombuffer(data, np.uint8).reshape(1080, 1920, 3)
            expected = (np.asarray(ref[i//4])[::5, ::5], robot, graph)
            decoded = (rgb[163:835:5, 40:952:5], rgb[163:835:5, 968:1880:5], rgb[835::5, ::5])
            errors.append([float(np.abs(a.astype(float)-b).mean()) for a,b in zip(expected,decoded,strict=True)])
    finally:
        stream.close()
    require(len(errors) == 160 and np.max(errors) < 9 and item['min_panel_mean'] > 40.
            and item['min_panel_std'] > 10. and digest(path) == item['sha256'], 'panel QA')
    for name, value in zip(('source','robot','chart'), np.max(errors, axis=0), strict=True):
        item['worst_'+name+'_frame_mae'] = float(value)
        item[name+'_matches'] = len(errors)
    require(all(item[k] == info[k] for k in item.keys() & info.keys()), 'decoded focus metadata')
    item.update(info)
    (dest/'focus_checks.json').write_text(json.dumps([item], indent=2, allow_nan=False)+'\n')


def verify(key, *, compare=comparison, badges=verify_badges):
    badges(ROOT, key, True)
    report = compare(ROOT, key)
    dest = ROOT/(key+'_verified')
    source = dest.parents[1]/'forearm_spiral_75s_83s.mp4'
    item, = json.loads((dest/'focus_checks.json').read_text(encoding='utf-8'))
    expected = metadata(key, report, source)
    require(all(item[k] == v for k,v in expected.items()) and digest(dest/FILE) == item['sha256']
            and item['min_panel_mean'] > 40. and item['min_panel_std'] > 10.
            and all(0. <= item['worst_'+k+'_frame_mae'] < 9. for k in ('source','robot','chart')),
            'coarse transfer playback')
    print(FILE, '160 coarse simulation frames and 40 reference frames verified')


def run(key, *, compare=comparison, badges=verify_badges):
    report = compare(ROOT, key)
    dest, z, loads, waves = inputs(key, report)
    source = dest.parents[1]/'forearm_spiral_75s_83s.mp4'
    info = metadata(key, report, source)
    ref = human(source)
    strip = chart(waves, info)
    limit = 5.*max(1., float(np.ceil(loads.max()/5.)))
    info['load_limit_N'] = limit
    digit = info['highlighted_digit']
    links = ('MC','PP','DP') if digit == 'thumb' else ('PP','MP','DP')
    ids = [m.geom('left_'+digit+'_'+link+'_visual').id for link in links]
    colors = m.geom_rgba[ids].copy()
    writer = ff.write_frames(str(dest/FILE), (1920, 1080), fps=FPS, codec='libx264',
                             macro_block_size=1, ffmpeg_log_level='error',
                             output_params=['-crf','15','-preset','fast','-threads','4',
                                            '-movflags','+faststart'])
    writer.send(None)
    targets = []
    try:
        m.geom_rgba[ids, :3] = VIOLET
        with mj.Renderer(m, height=672, width=912, max_geom=3000) as renderer:
            for i, k in enumerate(range(START, END)):
                j = k*5
                center = z['logkey'][j, 3:6]+.026*z['axis'][j]+[0., 0., .003]
                sim = view(renderer, z, j, camera(222, 41, .456, center))
                frame = layout(k, ref[i//4], sim, strip, loads[i], limit, z['tension'][j], info, report)
                rgb = np.asarray(frame)
                targets.append((rgb[163:835:5, 968:1880:5].copy(), rgb[835::5, ::5].copy()))
                if k in (1144, 1177, 1189, 1190, 1192, 1195, 1198, 1200, 1214, 1251, 1303):
                    frame.resize((1152, 648)).save(dest/f'focus{k}.jpg', quality=95)
                writer.send(frame.tobytes())
    finally:
        m.geom_rgba[ids] = colors
        writer.close()
    check_video(dest, ref, targets, info)
    verify(key, compare=compare, badges=badges)


if __name__ == '__main__':
    run(sys.argv[1])
