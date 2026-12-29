"""Private, frame-synchronous 8 s hand-retarget comparison from a verified master."""
import argparse
from contextlib import closing
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
import imageio_ffmpeg as ff
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import auto_sharpa as hand

ROOT = Path(__file__).resolve().parents[2]/'outputs'/'video_retarget'
FEED = ROOT/'feed'
SOURCE = ROOT/'forearm_spiral_75s_83s.mp4'
LM, FIT = (ROOT/'auto'/name for name in ('landmarks.npz', 'sharpa.npz'))
MASTER = 'Human_G1_Sharpa_body.mp4'
FILE, LOG = 'Human_G1_Sharpa_auto_focus.mp4', 'auto_focus_checks.json'
SIZE, FPS, N, START = (1920, 1080), 25, 200, 140
TICKS = (START+np.arange(N))*20
CROP = (302, 0, 1279, 720)
BODY, DETAIL = (660, 156, 1260, 956), (1284, 156, 1884, 598)
INK, TEXT, MUTED = '#0c1624', '#f3f7fd', '#a9bdd3'
GREEN, BLUE, GOLD = '#66e0c2', '#98bffa', '#ffcd86'
CHAINS = ((0, 1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12),
          (13, 14, 15, 16), (17, 18, 19, 20))
PALM = (0, 5, 9, 13, 17, 0)


def require(test, why):
    if not test:
        raise ValueError('Local focus withheld. '+why)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def provenance(key):
    require(re.fullmatch('[A-Za-z0-9_]+', key) and key.lower() not in ('bte1', 'bte1half'),
            'bad key or baseline')
    dest = FEED/(key+'_verified')
    master, = read(dest/'body_checks.json')
    auto = read(FEED/(key+'_auto.json'))
    require(auto['passed'] is True and auto['case'] == master['trial'] == key
            and auto['solver'] == master['solver'] == 'JointWBC QP'
            and auto['learned_checkpoint'] is master['external_policy_checkpoint'] is False
            and all(c['passed'] is True for c in auto['naturalness']), 'paired decision')
    receipts = {key+suffix: sha(FEED/(key+suffix+'.json'))
                for suffix in ('_audit', 'Half_audit', '_record', '_auto')}
    require(master['audit_sha256'] == receipts and master['file'] == MASTER
            and master['sha256'] == sha(dest/MASTER) and master['frames'] == 800
            and master['size'] == list(SIZE) and master['fps'] == FPS
            and master['source_output_range'] == [START, START+N]
            and master['body_frame_indices'][START:START+N] == TICKS.tolist()
            and master['panel_x'] == [36, 660, 1284] and master['panel_y'] == 156
            and master['panel_sizes'] == [[600, 442], [600, 800], [600, 442]]
            and master['source_matches'] == 200 and master['robot_matches'] == 2200
            and len(master['panels']) == 3 and all(v['frames'] == 800 and v['min_mean'] > 40
                and v['min_std'] > 10 and 0 <= v['worst_frame_mae'] < 9
                for v in master['panels'].values()), 'stale master or unexpected layout')
    require(auto['sha256'] == [master['paired_coarse_sha256'], master['simulation_sha256']]
            == [sha(FEED/(key+suffix+'.npz')) for suffix in ('', 'Half')]
            and master['source_sha256'] == auto['source_sha256'] == sha(SOURCE)
            and master['hand_track']['landmarks_sha256'] == auto['landmarks_sha256'] == sha(LM)
            and auto['mapping_sha256'] == sha(FIT)
            and auto['ref_sha256'] == sha(FEED/(key+'_ref.npz')), 'inconsistent inputs')
    return dest, master, auto


def normalized(xyz, side):
    """Use the very same direction and bone-length targets as the free fit."""
    segments, tips, _, _ = hand._targets(xyz, side)
    increments = np.cumsum(segments.reshape(-1, 5, 3, 3), axis=2)
    bases = tips-increments[:, :, -1]
    result = np.zeros_like(xyz)
    result[:, 1:] = np.concatenate((bases[:, :, None], bases[:, :, None]+increments),
                                    axis=2).reshape(-1, 20, 3)
    return result


def tracks(key, master, auto):
    with np.load(LM, allow_pickle=False) as z, np.load(FIT, allow_pickle=False) as fit:
        seen, uv, xyz = z['observed'], z['measured_uv'], z['xyz']
        require(seen.shape == (N, 2) and seen.dtype == np.bool_
                and np.array_equal(seen, z['confidence'] > 0)
                and np.array_equal(seen, fit['confidence'] > 0)
                and np.array_equal(z['sides'], hand.SIDES)
                and np.array_equal(z['time_s'], np.arange(N)/FPS)
                and np.array_equal(z['time_s'], fit['t'])
                and str(fit['source_sha256']) == str(z['video_sha256']) == auto['source_sha256']
                and str(fit['landmarks_sha256']) == auto['landmarks_sha256']
                and uv.shape == (N, 2, 21, 2) and np.isfinite(uv[seen]).all()
                and np.all(uv[seen] >= CROP[:2]) and np.all(uv[seen] < CROP[2:]),
                'wrong source or observations')
        targets = np.full_like(xyz, np.nan)
        for h, side in enumerate(hand.SIDES):
            ok = seen[:, h]
            require(ok.tolist() == master['hand_track']['observed'][side], 'mask drift')
            targets[ok, h] = normalized(xyz[ok, h], side)
        free = hand.fk_hands(fit['q'])
        np.testing.assert_allclose(free, fit['fk'], rtol=0, atol=1.e-10)
    with np.load(FEED/(key+'Half.npz'), allow_pickle=False) as z:
        body = z['body_q'][TICKS]
        require(hashlib.sha256(body.tobytes()).hexdigest() == master['winding']['body_samples_sha256'],
                'unrelated full-body samples')
        angles = np.stack((body[:, 58:80], body[:, 29:51]), axis=1)
        np.testing.assert_array_equal(angles, z['q'][TICKS].reshape(N, 2, 29)[:, :, 7:])
        actual = hand.fk_hands(angles)
    return seen, uv, np.stack((targets, free, actual), axis=2)


@lru_cache(None)
def font(size, bold=False):
    return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc', size)


def label(draw, x, y, text, size, color=TEXT, bold=False, anchor='lm'):
    draw.text((x, y), text, fill=color, font=font(size, bold), anchor=anchor)


def reference(source, uv, seen):
    # Draw in native image coordinates. No interpolated points on observed video.
    photo = source.copy()
    draw = ImageDraw.Draw(photo, 'RGBA')
    for h in np.flatnonzero(seen):
        p = [tuple(v) for v in np.rint(uv[h]).astype(int).tolist()]
        for line in (PALM, *CHAINS):
            nodes = [p[j] for j in line]
            draw.line(nodes, fill=(6, 46, 64, 115), width=4)
            draw.line(nodes, fill=(83, 244, 206, 168), width=2)
        for j, (x, y) in enumerate(p):
            r = 5 if j in hand.TIPS else 3
            draw.ellipse((x-r, y-r, x+r, y+r), fill=(116, 255, 209, 205),
                         outline=(5, 45, 62, 175), width=2)
        x, y = p[0]
        draw.ellipse((x-16, y-44, x+16, y-12), fill=(10, 43, 58, 195))
        label(draw, x, y-29, ('右', '左')[h], 21, GREEN, True, 'mm')
    return photo.crop(CROP).resize((600, 442), Image.Resampling.LANCZOS)


def project(poses):
    # Orthographic, oblique palm views with a shared metric scale that stays
    # fixed throughout the clip, including periods of missing video observations.
    x, y, z = np.moveaxis(poses, -1, 0)
    s = np.array([1., -1.])[None, :, None, None]
    u = s*.54*x - .841665*y
    v = .341174*(.841665*x + s*.54*y) - .94*z
    projected = np.stack((u, v), axis=-1)
    lo = np.nanmin(projected, axis=(0, 2, 3), keepdims=True)
    hi = np.nanmax(projected, axis=(0, 2, 3), keepdims=True)
    return 100.+(projected-(lo+hi)/2)*(180./(hi-lo).max())


def sketch(pose, color):
    points = np.rint(2*pose).astype(int)
    require(np.all((points >= 8) & (points < 392)), 'clipped hand sketch')
    nodes = list(map(tuple, points.tolist()))
    image = Image.new('RGB', (400, 400), INK)
    pen = ImageDraw.Draw(image, 'RGBA')
    pen.polygon([nodes[k] for k in PALM], fill=color+'1b', outline=color+'95', width=4)
    for chain in CHAINS:
        pen.line([nodes[k] for k in chain], fill=color+'cf', width=6, joint='curve')
    for k, (a, b) in enumerate(nodes):
        r = 9 if k in hand.TIPS else 6
        pen.ellipse((a-r, b-r, a+r, b+r), fill=color, outline=INK, width=2)
    return image.resize((200, 200), Image.Resampling.LANCZOS)


def layout(i, human, robot, poses, seen, wind):
    image = Image.new('RGB', SIZE, INK)
    draw = ImageDraw.Draw(image)
    label(draw, 36, 52, '螺旋绕带', 43, TEXT, True)
    label(draw, 258, 55, 'MediaPipe 单目手部估计    /    双手重定向    /    视频与仿真同步回放', 27, MUTED)
    label(draw, 1884, 54, f'原速      {i/FPS:.2f}   /   8.00 s', 27, TEXT, True, 'rm')
    for x, title, note, panel in (
            (36, '真人示范', f'有来医生    01:{15+i/FPS:05.2f}', human),
            (660, 'Sharpa 双手', wind['frame_stage'][i], robot.crop(DETAIL)),
            (1284, 'G1 全身仿真', f'JointWBC QP     {(START+i)/FPS:05.2f} s', robot.crop(BODY))):
        label(draw, x, 119, title, 28, TEXT, True)
        label(draw, x+600, 119, note, 22, GREEN if x == 660 else MUTED, False, 'rm')
        image.paste(panel, (x, 156))
    for h, x in enumerate((36, 660)):
        label(draw, x, 644, ('右手', '左手')[h], 26, TEXT, True)
        label(draw, x+85, 645, '检出关键点' if seen[h] else '本帧缺测', 22,
              GREEN if seen[h] else GOLD)
        label(draw, x+600, 645, '掌部局部坐标', 20, MUTED, False, 'rm')
        draw.line((x, 674, x+599, 674), fill='#2b4053', width=2)
        for j, (word, color) in enumerate(zip(('视频估计', '自由映射', '接触约束后'),
                                              (GREEN, BLUE, GOLD))):
            col = x+200*j
            if j or seen[h]:
                image.paste(sketch(poses[h, j], color), (col, 681))
            else:
                label(draw, col+100, 789, '缺测', 23, MUTED, False, 'mm')
            label(draw, col+100, 916, word, 23, color if j or seen[h] else MUTED, True, 'mm')
    y = 990
    draw.line((36, y, 1884, y), fill='#304357', width=5)
    draw.line((36, y, 36+round(1848*(i+1)/N), y), fill=GREEN, width=5)
    for a, b in wind['overlap_s']:
        draw.line((36+round((a-5.6)*231), y, 36+round((b-5.6)*231), y), fill=GOLD, width=9)
    label(draw, 36, 1040, '视频估计采用 Sharpa 指骨长度。缺测时仅展示时序拟合与仿真姿态。', 21, MUTED)
    label(draw, 1884, 1040, f"金色区段为双手交接     /     卷端张力  {wind['frame_tension_N'][i]:.3f} N"
          '     /     仅限本地研究', 21, MUTED, False, 'rm')
    return image


def images(path, size, skip=0):
    options = ['-frames:v', str(skip+N)] if skip else []
    with closing(ff.read_frames(str(path), pix_fmt='rgb24', input_params=['-threads', '1'],
                                output_params=options)) as stream:
        meta = next(stream)
        require(meta['fps'] == FPS and meta['size'] == size, 'unexpected frame rate or size')
        for i, data in enumerate(stream):
            if i >= skip:
                yield Image.frombytes('RGB', size, data)


def difference(a, b):
    return float(np.abs(a.astype(np.int16)-b).mean())


def samples(frame):
    arr = np.asarray(frame)
    return [arr[a:b:10, x:y:10].copy() for a, b, x, y in
            ((156, 598, 36, 636), (156, 598, 660, 1260), (156, 956, 1284, 1884),
             (610, 958, 36, 636), (610, 958, 660, 1260))]


def run(key):
    dest, master, auto = provenance(key)
    require(not (dest/FILE).exists() and not (dest/LOG).exists(), 'existing focus output')
    seen, uv, poses = tracks(key, master, auto)
    poses = project(poses)
    with TemporaryDirectory(dir=dest, prefix='private-focus-') as tmp:
        path, log = Path(tmp)/FILE, Path(tmp)/LOG
        expected, source_error = [], []
        with closing(images(SOURCE, (1280, 720))) as human, closing(images(dest/MASTER, SIZE, START)) as robot, \
                closing(ff.write_frames(str(path), SIZE, fps=FPS, codec='libx264', macro_block_size=1,
                        ffmpeg_log_level='error', output_params=['-an', '-crf', '15', '-preset', 'veryfast',
                        '-threads', '1', '-tune', 'zerolatency', '-movflags', '+faststart'])) as writer:
            writer.send(None)
            for i, raw, body in zip(range(N), human, robot, strict=True):
                original = raw.crop(CROP).resize((600, 442), Image.Resampling.LANCZOS)
                reference_panel = body.crop((36, 156, 636, 598))
                err = difference(np.asarray(original), np.asarray(reference_panel))
                require(err < 9., 'master/source frame mismatch')
                source_error.append(err)
                frame = layout(i, reference(raw, uv[i], seen[i]), body, poses[i], seen[i], master['winding'])
                expected.append(samples(frame))
                writer.send(frame.tobytes())
        errors = []
        with closing(images(path, SIZE)) as decoded:
            for frame, target in zip(decoded, expected, strict=True):
                actual = samples(frame)
                require(all(p.mean() > 40 and p.std() > 10 for p in actual[:3]), 'dark video')
                errors.append([difference(p, q) for p, q in zip(actual, target, strict=True)])
        require(len(errors) == N and np.max(errors) < 9., 'decoded comparison drift')
        require(provenance(key)[1:] == (master, auto), 'input changed during encoding')
        report = dict(case=key, local_only=True, file=FILE, sha256=sha(path), frames=N, fps=FPS,
                      master_sha256=master['sha256'], master_frames_inclusive=[START, START+N-1],
                      source_sha256=auto['source_sha256'], landmarks_sha256=auto['landmarks_sha256'],
                      mapping_sha256=auto['mapping_sha256'], fine_sha256=master['simulation_sha256'],
                      source_panel_worst_mae=max(source_error), panel_order=['human', 'hands', 'body',
                      'right_pose', 'left_pose'], worst_frame_mae=np.max(errors, axis=0).tolist(),
                      observations_right_left=seen.sum(axis=0).tolist(), simulation_ticks=TICKS.tolist())
        log.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
        # Same-volume links fail if an existing result wins a race with this render.
        os.link(path, dest/FILE)
        os.link(log, dest/LOG)
    print(dest/FILE, 'verified', N, 'synchronous frames')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('key')
    run(parser.parse_args().key)
