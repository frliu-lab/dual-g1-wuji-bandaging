"""Quarter-speed fourth transfer with the two native peak and RMS measurements."""
import json
import sys

import numpy as np
from catch_evidence import fourth
from fir_sync import (START, END, ROOT, WIND, WINDOW, camera, check, digest, ff, human,
                      layout as transfer, load_pair, m, mj, minimum, native_rms,
                      require, video, view, ImageDraw, bg, label, muted, teal, white)

BASE = 'stonefir1'


def layout(k, reference, sim, loads, tension, bounds, rms, minima, peaks):
    frame = transfer(k, reference, sim, loads, tension, bounds, rms, minima)
    draw = ImageDraw.Draw(frame)
    # Keep the original reference crop, both live tripod loads and the shared-load band.
    draw.rectangle((1460, 842, 1919, 1035), fill=bg)
    label(draw, 1481, 868, '左手角加加速度    11.70–12.70 s', 23, white, True)
    for x, text in ((1481, '步长'), (1735, '峰值'), (1880, 'RMS')):
        label(draw, x, 911, text, 22, muted, False, 'lm' if x == 1481 else 'rm')
    for i, step in enumerate((.5, .25)):
        y = 951+42*i
        label(draw, 1481, y, f'{step:.2f} ms', 22, muted)
        label(draw, 1735, y, f'{peaks[i]:,.1f}', 25, teal, True, 'rm')
        label(draw, 1880, y, f'{rms[i]:.2f}', 25, white, True, 'rm')
    draw.rectangle((660, 1038, 1919, 1079), fill=bg)
    label(draw, 1880, 1055,
          f'当前张力   {tension:.3f} N       绕带最低张力   0.50 ms   {minima[0]:.5f} N    /    0.25 ms   {minima[1]:.5f} N       角加加速度单位   rad/s³',
          20, white, False, 'rm')
    return frame


def run(key):
    report = json.loads((ROOT/(key+'_hemlock.json')).read_text(encoding='utf-8'))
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
    rms, minima, peaks = [], [], []
    with np.load(fine, allow_pickle=False) as zfine:
        for run_data, pair, hz in ((z, coarse_pair, 2000), (zfine, fine_pair, 4000)):
            rms.append(native_rms(run_data, pair, hz))
            minima.append(minimum(run_data, pair, hz))
            summary = fourth(run_data['fourth_left'], hz)
            require(summary == pair['after_native'], 'peak, joint, time or RMS mismatch')
            peaks.append(summary['peak'])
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
                frame = layout(k, ref[(k-START)//4], sim, loads, force[k-START, 1], bounds, rms, minima, peaks)
                if k in (1168, 1177, 1189, 1191, 1195, 1214, 1251):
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
                  jerk_window_s=WINDOW, jerk_hz=[2000, 4000], left_finger_rms_rad_s3=rms,
                  left_finger_peak_rad_s3=peaks)
    print(record)
    (dest/'transfer_checks.json').write_text(json.dumps([record], indent=2, allow_nan=False))


if __name__ == '__main__':
    run(sys.argv[1])
