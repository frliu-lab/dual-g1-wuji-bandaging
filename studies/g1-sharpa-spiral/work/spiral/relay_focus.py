"""Private, observation-aware eight-second comparison for the ors5 follow-up."""
import argparse
from contextlib import closing
import hashlib
import json
import os
import re
from tempfile import TemporaryDirectory
from pathlib import Path

from auto_focus import (ROOT, FEED, SOURCE, MASTER, SIZE, FPS, N, START, TICKS,
                        CROP, BODY, DETAIL, INK, TEXT, MUTED, GREEN, BLUE, GOLD,
                        label, reference, normalized, project, sketch, images, samples,
                        difference, sha, read, require)
import imageio_ffmpeg as ff
import numpy as np
from PIL import Image, ImageDraw
import auto_sharpa as hand

BASE = 'ors5'
LM = ROOT/'occl'/'landmarks.npz'
FIT = ROOT/'relay'/'sharpa.npz'
FILE, LOG = 'Human_G1_Sharpa_relay_focus.mp4', 'relay_focus_checks.json'
VIOLET = '#d8a7ff'


def check_case(key):
    require(re.fullmatch('rl[A-Za-z0-9_]+', key) and not key.lower().endswith('half'),
            'bad relay key or protected baseline')


def visibility(observed, completed):
    if observed:
        require(not completed, 'a hand cannot be both observed and completed')
        return '视频检出', GREEN
    return ('估计补全', VIOLET) if completed else ('缺测', MUTED)


def force_trace(fn):
    """Exact display samples from the same 500 Hz history as the rendered poses.

    Columns 0..2 are the right thumb, index and middle pad. Columns 3..5
    are their left counterparts. Their scalar sum is not a net wrist force.
    """
    require(fn.shape == (16001, 6) and np.isfinite(fn).all() and fn.min() >= 0.,
            'invalid simulated pad forces')
    return fn[TICKS].reshape(N, 2, 3).sum(axis=2).tolist()


def source_track(auto):
    """Missing hands receive a 3D diagnostic only if a prior entered the fit."""
    require(auto['baseline'] == BASE and auto['source_sha256'] == sha(SOURCE)
            and auto['landmarks_sha256'] == sha(LM) and auto['mapping_sha256'] == sha(FIT),
            'wrong baseline, source or mapping')
    with np.load(LM, allow_pickle=False) as z, np.load(FIT, allow_pickle=False) as fit:
        observed, conf = z['observed'], z['confidence']
        xyz, weight = fit['fit_xyz'], fit['fit_weight']
        require(str(fit['source_sha256']) == str(z['video_sha256']) == auto['source_sha256']
                and str(fit['landmarks_sha256']) == auto['landmarks_sha256']
                and float(z['fps']) == FPS and np.array_equal(z['sides'], hand.SIDES)
                and np.array_equal(z['time_s'], np.arange(N)/FPS)
                and np.array_equal(fit['t'], z['time_s']), 'unexpected source, clock or side order')
        require(observed.shape == (N, 2) and observed.dtype == np.bool_
                and np.all(observed.any(axis=0)) and np.isfinite(conf).all()
                and np.all((0 <= conf) & (conf <= 1)) and np.array_equal(observed, conf > 0)
                and np.array_equal(observed, z['chosen'] >= 0)
                and np.array_equal(conf, fit['confidence']), 'inconsistent measured visibility')
        require(weight.shape == observed.shape and np.isfinite(weight).all()
                and np.all((0 <= weight) & (weight <= 1))
                and np.array_equal(weight[observed], conf[observed]) and np.all(weight[~observed] <= .15)
                and xyz.shape == z['xyz'].shape == (N, 2, 21, 3)
                and np.array_equal(xyz[observed], z['xyz'][observed])
                and np.isfinite(xyz[observed | (weight > 0)]).all(), 'invalid 3D completion')
    completed = ~observed & (weight > 0)
    return dict(method='MediaPipe hand-local 3D, occlusion priors, baseline task contact constraints',
                human_full_body=False, landmarks_sha256=auto['landmarks_sha256'],
                mapping_sha256=auto['mapping_sha256'], simulation_frames=[START, START+N],
                end_exclusive=True, observed_both_frames=int(observed.all(axis=1).sum()),
                observed={s: observed[:, h].tolist() for h, s in enumerate(hand.SIDES)},
                completed={s: completed[:, h].tolist() for h, s in enumerate(hand.SIDES)})


def provenance(key):
    check_case(key)
    dest = FEED/(key+'_verified')
    master, = read(dest/'body_checks.json')
    auto = read(FEED/(key+'_auto.json'))
    require(master['baseline'] == BASE and master['hand_track'] == source_track(auto),
            'wrong baseline or stale hand visibility')
    require(auto['passed'] is True and auto['case'] == master['trial'] == key
            and auto['solver'] == master['solver'] == 'JointWBC QP'
            and auto['learned_checkpoint'] is master['external_policy_checkpoint'] is False
            and len(auto['naturalness']) == 2 and all(c['passed'] is True for c in auto['naturalness']), 'paired decision')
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


def tracks(key, master, auto):
    info = source_track(auto)
    require(master['hand_track'] == info, 'mask drift')
    with np.load(LM, allow_pickle=False) as z, np.load(FIT, allow_pickle=False) as fit:
        seen, uv, xyz = z['observed'], z['measured_uv'], fit['fit_xyz']
        complete = np.array([info['completed'][side] for side in hand.SIDES]).T
        require(uv.shape == (N, 2, 21, 2) and np.isfinite(uv[seen]).all()
                and np.all(uv[seen] >= CROP[:2]) and np.all(uv[seen] < CROP[2:]),
                'observations outside original video')
        targets = np.full_like(xyz, np.nan)
        for h, side in enumerate(hand.SIDES):
            valid = seen[:, h] | complete[:, h]
            targets[valid, h] = normalized(xyz[valid, h], side)
        free = hand.fk_hands(fit['q'])
        np.testing.assert_allclose(free, fit['fk'], rtol=0, atol=1.e-10)
    with np.load(FEED/(key+'Half.npz'), allow_pickle=False) as z:
        require(master['winding']['tripod_force_N_RL'] == force_trace(z['fn']),
                'master contact forces do not match the fine run')
        body = z['body_q'][TICKS]
        require(hashlib.sha256(body.tobytes()).hexdigest() == master['winding']['body_samples_sha256'],
                'unrelated full-body samples')
        angles = np.stack((body[:, 58:80], body[:, 29:51]), axis=1)
        np.testing.assert_array_equal(angles, z['q'][TICKS].reshape(N, 2, 29)[:, :, 7:])
        actual = hand.fk_hands(angles)
    return seen, complete, uv, np.stack((targets, free, actual), axis=2)


def layout(i, human, robot, poses, seen, complete, wind):
    image = Image.new('RGB', SIZE, INK)
    draw = ImageDraw.Draw(image)
    label(draw, 36, 52, '螺旋绕带', 43, TEXT, True)
    label(draw, 258, 55, 'MediaPipe 单目估计    /    双手重定向    /    保留任务接触约束', 27, MUTED)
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
        state, color = visibility(seen[h], complete[h])
        label(draw, x+85, 645, state if seen[h] or not complete[h] else '视频缺测 · 估计补全',
              22, color)
        value = wind['tripod_force_N_RL'][i][h]
        label(draw, x+600, 645, f'三指法向力   {value:.2f} N', 21, TEXT, False, 'rm')
        draw.line((x, 674, x+599, 674), fill='#2b4053', width=3)
        peak = float(np.max(wind['tripod_force_N_RL']))
        if value > 0.:
            draw.line((x, 674, x+round(599*value/peak), 674), fill=GREEN, width=3)
        for j, (word, color) in enumerate(zip(('视频估计' if seen[h] else state, '自由映射', '接触约束后'),
                                              (color, BLUE, GOLD))):
            col = x+200*j
            if j or seen[h] or complete[h]:
                image.paste(sketch(poses[h, j], color), (col, 681))
            else:
                label(draw, col+100, 789, '缺测', 23, MUTED, False, 'mm')
            label(draw, col+100, 916, word, 23, color, True, 'mm')
    y = 990
    draw.line((36, y, 1884, y), fill='#304357', width=5)
    draw.line((36, y, 36+round(1848*(i+1)/N), y), fill=GREEN, width=5)
    for a, b in wind['overlap_s']:
        draw.line((36+round((a-5.6)*231), y, 36+round((b-5.6)*231), y), fill=GOLD, width=9)
    label(draw, 36, 1040, '真人画面仅标记检出点。紫色为 3D 补全。横条为三指仿真法向力之和，双手共用刻度。', 21, MUTED)
    label(draw, 1884, 1040, f"金色区段为双手交接     /     卷端张力  {wind['frame_tension_N'][i]:.3f} N"
          '     /     仅限本地研究', 21, MUTED, False, 'rm')
    return image


def run(key):
    dest, master, auto = provenance(key)
    require(not (dest/FILE).exists() and not (dest/LOG).exists(), 'existing focus output')
    seen, complete, uv, poses = tracks(key, master, auto)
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
                frame = layout(i, reference(raw, uv[i], seen[i]), body, poses[i], seen[i],
                               complete[i], master['winding'])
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
                      observations_right_left=seen.sum(axis=0).tolist(),
                      completed_right_left=complete.sum(axis=0).tolist(),
                      missing_without_prior_right_left=(~(seen|complete)).sum(axis=0).tolist(),
                      tripod_force_N_RL=master['winding']['tripod_force_N_RL'],
                      baseline=BASE, simulation_ticks=TICKS.tolist())
        log.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
        # Same-volume links fail if an existing result wins a race with this render.
        os.link(path, dest/FILE)
        os.link(log, dest/LOG)
    print(dest/FILE, 'verified', N, 'synchronous frames')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('key')
    run(parser.parse_args().key)
