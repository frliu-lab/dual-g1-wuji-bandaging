"""Fourth transfer at quarter speed, with full-rate winding minima for both runs."""
import json
import sys
import numpy as np

from canopy_sync import (START, END, ROOT, WINDOW, camera, check, digest, ff, human, load_pair,
                         m, mj, native_rms, require, video, view)
from settle_movie import Image, ImageDraw, bg, gold, label, muted, teal, white
from poise_movie import WIND

BASE = 'torcan0'


def layout(k, ref, sim, loads, tension, bounds, rms, minima):
    frame = Image.new('RGB', (1920, 1080), bg)
    draw = ImageDraw.Draw(frame)
    draw.rectangle((40, 34, 47, 81), fill=teal)
    label(draw, 70, 55, '第四次交接', 43, white, True)
    label(draw, 359, 57, '右手递卷，左手接稳后继续绕带', 30, muted)
    label(draw, 1880, 56, f'仿真时间   {k/100:05.2f} s       /       0.25 倍速', 29, white, False, 'rm')
    label(draw, 40, 125, '真人示范', 31, white, True)
    label(draw, 952, 125, '有来医生    ·    原片 25 帧/秒', 23, muted, False, 'rm')
    label(draw, 968, 125, 'G1  ×  Sharpa', 31, teal, True)
    label(draw, 1880, 125, '画面步长 0.50 ms    ·    绿色表示指腹受力', 23, muted, False, 'rm')
    frame.paste(ref, (40, 163))
    frame.paste(sim, (968, 163))

    def xp(t):
        return 538+round((t-START/100)*862/((END-START)/100))

    l, r = map(xp, bounds)
    draw.rectangle((l, 862, r, 997), fill='#253f52')
    for i in range(3):
        y = 989-56*i
        draw.line((538, y, 1400, y), fill='#405165')
        label(draw, 516, y, str(i*10), 18, muted, False, 'rm')
    label(draw, 40, 874, '仿真三指法向力之和', 24, muted)
    for index, text, color in ((0, '右手', teal), (1, '左手', gold)):
        y = 918+index*45
        label(draw, 40, y, text, 28, color, True)
        label(draw, 395, y, f'{loads[k*5,index]:.2f} N', 30, color, True, 'rm')
        pts = [(xp(j/500), 989-round(5.6*loads[j,index])) for j in range(START*5, END*5)]
        draw.line(pts, fill=color, width=4)
    label(draw, 40, 1007, '阴影表示双手共同持卷', 20, muted)
    x = xp(k/100)
    draw.line((x, 852, x, 1002), fill=white, width=3)
    for i in range(5):
        t = START/100+i*.4
        label(draw, xp(t), 1020, f'{t:.2f} s', 19, muted, False, 'mm')
    label(draw, 1493, 874, '当前张力', 24, muted)
    label(draw, 1880, 874, f'{tension:.3f} N', 32, white, True, 'rm')
    label(draw, 1493, 921, '绕带最低张力', 23, muted)
    for j, step in enumerate((.5, .25)):
        y = 965+j*40
        label(draw, 1493, y, f'{step:.2f} ms', 23, muted)
        label(draw, 1880, y, f'{minima[j]:.5f} N', 26, teal, True, 'rm')
    label(draw, 40, 1055, '真人按原帧慢放，机器人以每秒 100 个仿真时刻回放。', 20, muted)
    label(draw, 1880, 1055,
          f'第四次交接   左手角加加速度 RMS    0.50 ms   {rms[0]:.2f}    /    0.25 ms   {rms[1]:.2f} rad/s³',
          20, white, False, 'rm')
    return frame


def minimum(z, pair, hz):
    force = z['force_stats']
    times = WIND[0]+np.arange(round(hz*(WIND[1]-WIND[0])))/hz
    np.testing.assert_allclose(force[:, 0], times, atol=1.e-9, rtol=0.)
    value = float(force[:, 1].min())
    require(value > 0. and abs(value-pair['after']['min_N']) < 1.e-10, 'winding minimum')
    return value


def run(key):
    report = json.loads((ROOT/(key+'_fir.json')).read_text())
    require(key != BASE and report['baseline'] == BASE and report['case'] == key and
            report['passed'] is True and len(report['pairs']) == 2, 'paired release')
    dest, a, z = load_pair(key)
    for i, pair in enumerate(report['pairs']):
        require(pair['gates'] and all(pair['gates'].values()) and pair['dt_ms'] == (.5, .25)[i],
                'failed validation')
        check(key+('Half' if i else ''), pair['after']['sha256'])
    coarse_pair, fine_pair = report['pairs']
    require(a['main']['sha256'] == coarse_pair['after']['sha256'], 'movie fingerprint')
    fine = ROOT/(key+'Half.npz')
    require(digest(fine) == fine_pair['after']['sha256'], 'fine fingerprint')
    with np.load(fine, allow_pickle=False) as zfine:
        rms = [native_rms(z, coarse_pair, 2000), native_rms(zfine, fine_pair, 4000)]
        minima = [minimum(z, coarse_pair, 2000), minimum(zfine, fine_pair, 4000)]
    ref = human(dest.parents[1]/'forearm_spiral_75s_83s.mp4')
    path = dest/'Human_G1_Sharpa_transfer.mp4'
    bounds = a['main']['overlaps_s'][3]
    require(START/100 <= bounds[0] < bounds[1] <= END/100, 'fourth overlap')
    force = z['force_stats'][(START-560)*20:(END-560)*20:20]
    np.testing.assert_allclose(force[:, 0], np.arange(START, END)/100, atol=1.e-9, rtol=0.)
    loads = z['fn'].reshape(-1, 2, 3).sum(2)
    writer = ff.write_frames(str(path), (1920, 1080), fps=25, codec='libx264', macro_block_size=1,
                             output_params=['-crf', '15', '-preset', 'fast', '-threads', '4',
                                            '-movflags', '+faststart'], ffmpeg_log_level='error')
    writer.send(None)
    try:
        with mj.Renderer(m, height=672, width=912, max_geom=3000) as renderer:
            for k in range(START, END):
                j = k*5
                center = z['logkey'][j, 3:6]+.026*z['axis'][j]+[0., 0., .003]
                sim = view(renderer, z, j, camera(222, 41, .456, center))
                frame = layout(k, ref[(k-START)//4], sim, loads, force[k-START, 1], bounds, rms, minima)
                if k in (1168, 1177, 1195, 1214, 1251):
                    frame.resize((1152, 648)).save(dest/f'transfer{k}.jpg', quality=95)
                writer.send(frame.tobytes())
    finally:
        writer.close()
    record = video(path, END-START)
    refs = ff.read_frames(str(path), pix_fmt='rgb24')
    next(refs)
    err = []
    for j, data in enumerate(refs):
        actual = np.frombuffer(data, np.uint8).reshape(1080, 1920, 3)[163:835:5, 40:952:5]
        expected = np.asarray(ref[j//4])[::5, ::5]
        err.append(float(np.abs(expected.astype(float)-actual).mean()))
    require(len(err) == 160 and max(err) < 9 and record['sha256'] == digest(path), 'sync mismatch')
    record.update(source_matches=len(err), worst_source_frame_mae=max(err), distinct_reference_frames=40,
                  source_range_s=[80.84, 82.44], simulation_range_s=[11.44, 13.04], speed=.25,
                  reference_frame_range=[146, 186], transfer_number=4,
                  simulation_sha256=a['main']['sha256'], shared_load_s=bounds,
                  fine_sha256=fine_pair['after']['sha256'], tension_window_s=WIND,
                  tension_hz=[2000, 4000], winding_minima_N=minima,
                  jerk_window_s=WINDOW, jerk_hz=[2000, 4000], left_finger_rms_rad_s3=rms)
    print(record)
    (dest/'transfer_checks.json').write_text(json.dumps([record], indent=2, allow_nan=False))


if __name__ == '__main__':
    run(sys.argv[1])
