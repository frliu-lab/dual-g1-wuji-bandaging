"""Gated, 32 s paired replay with distinct measurement and occlusion-prior tracks."""
import argparse
from contextlib import ExitStack, closing
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from occl_focus import BASE, check_case, source_track, visibility, sha
from auto_movie import (GATES, RECORD, COARSE_KEYS, load_trace, movie, cedar,
                        ROOT, HUMAN, require)
import numpy as np
from PIL import Image, ImageDraw


def evidence(key):
    """Bind the new paired decision and both original audits to the raw bytes."""
    check_case(key)
    receipts = {}

    def read(name):
        path = ROOT/(name+'.json')
        receipts[name] = sha(path)
        return json.loads(path.read_text(encoding='utf-8'))

    auto = read(key+'_auto')
    require(auto['case'] == key and auto['solver'] == 'JointWBC QP' and auto['passed'] is True
            and len(auto['sha256']) == 2 and auto['sha256'][0] != auto['sha256'][1],
            'new paired automatic retarget audit required')
    require(auto['baseline'] == BASE and auto['learned_checkpoint'] is False
            and len(auto['naturalness']) == 2 and all(r['passed'] is True for r in auto['naturalness'])
            and auto['ref_sha256'] == sha(ROOT/(key+'_ref.npz')), 'inconsistent task reference')
    record = read(key+'_record')
    require(len(record['cases']) == 2 and all(record[k] is True for k in RECORD)
            and max(record['max_reel_delta_mm'], record['max_tool_delta_mm']) < .5,
            'incomplete or divergent pair')
    pairs = []
    for i, entry in enumerate(record['cases']):
        name = key + ('Half' if i else '')
        audit = read(name+'_audit')
        signature = sha(ROOT/(name+'.npz'))
        dt = (.0005, .00025)[i]
        require(entry['name'] == name and entry['sha256'] == audit['sha256'] == auto['sha256'][i] == signature
                and audit['dt'] == dt and entry['dt_ms'] == dt*1000
                and key+'_ref' in audit['config']['fit'].split('+'), 'stale or unrelated trial')
        require(audit['pass'] is True and set(GATES).issubset(audit['gates'])
                and all(v is True for v in audit['gates'].values()), 'failed physical audit')
        body = audit['whole_body']
        require(body['policy_hz'] == 100 and body['policy_updates'] == 3201
                and body['settle_updates'] == 12, 'missing full-body control updates')
        require(entry['passes_numerical_gates'] is True and entry['clear'] is True
                and entry['loaded_axial_both_rates_pass'] is True and entry['peak_loaded_axial_mm'] < 5.
                and entry['low_tension']['nonpositive_steps'] == 0
                and entry['roll_surface']['samples'] == 796 and entry['roll_surface']['over_0p01mm'] == 0
                and entry['reel_mesh']['full']['samples'] == 3201
                and entry['reel_mesh']['full']['over_0p01mm'] == 0, 'contact or grip audit')
        lo, hi = audit['tension_range_N']
        pairs.append(dict(dt_ms=dt*1000, after=dict(sha256=signature, min_N=lo, max_N=hi)))
    return dict(baseline=BASE, pairs=pairs, receipts=receipts, solver=auto['solver'],
                track=source_track(auto))


def prepare(key):
    release = evidence(key)
    coarse = load_trace(key, COARSE_KEYS)
    movie.body_signals(coarse)
    summary, _ = movie.signals(coarse, key, release['pairs'][0], 2000)
    del coarse
    z = load_trace(key+'Half', movie.KEYS)
    info, base, poses = movie.describe(key, release, z, reference=False)
    require(summary['body_samples_sha256'] != info['winding']['body_samples_sha256'],
            'duplicate body history')
    series = cedar.body_signals(z, base)
    info.update(full_body_camera=list(cedar.PORTRAIT), continuous_full_body=True,
                angle_joints=[movie.ANGLES[0], *cedar.KNEES, *movie.ANGLES[3:]],
                angle_limits_deg=[x[:5].tolist() for x in (series.min(0), series.max(0))],
                series_sha256=movie.fingerprint(series), winding_motion=cedar.motion_summary(series),
                solver=release['solver'], external_policy_checkpoint=False,
                hand_track=release['track'], audit_sha256=release['receipts'],
                paired_coarse_sha256=summary['simulation_sha256'])
    return z, info, series, poses


def chart(series, reference):
    layer, charts = cedar.chart(series, reference=reference)
    draw = ImageDraw.Draw(layer)
    draw.rectangle((48, 15, 1450, 89), fill=movie.bg)
    movie.label(draw, 68, 53, '螺旋包扎', 42, movie.white, True)
    movie.label(draw, 290, 56, 'G1 × 双 Sharpa Wave    /    MediaPipe 手部 3D 重定向    /    保留任务接触约束',
                27, movie.muted)
    draw.rectangle((0, 1008, 1919, 1079), fill=movie.bg)
    note = ('真人仅示范 8 秒绕带，已有底层。其余为仿真扩展，前臂固定。' if reference else
            '三视图来自同一次仿真。视频仅提供 8 秒手部参考，其余为仿真扩展。')
    movie.label(draw, 36, 1043, note, 22, movie.muted)
    movie.label(draw, 1884, 1043, 'JointWBC 全身控制    /    仿真触觉反馈    /    未经实机验证',
                22, movie.muted, False, 'rm')
    return layer, charts


def availability(frame, i, track):
    """Two 200-frame time strips. Violet always indicates unobserved 3D priors."""
    if i not in HUMAN:
        return
    draw = ImageDraw.Draw(frame)
    draw.rectangle((36, 600, 636, 663), fill=movie.bg)
    k = i-HUMAN.start
    for hand, title, y in (('left', '左手', 616), ('right', '右手', 646)):
        row = [visibility(seen, prior) for seen, prior in zip(track['observed'][hand],
               track['completed'][hand], strict=True)]
        status, color = row[k]
        movie.label(draw, 36, y, title, 21, movie.white)
        movie.label(draw, 101, y, '3D '+status if track['completed'][hand][k] else status,
                    21, color, True)
        for t, (_, tone) in enumerate(row):
            x = 236+2*t
            draw.rectangle((x, y-5, x+1, y+5), fill=tone)
        x = 236+2*k
        draw.line((x, y-10, x, y+10), fill=movie.white, width=2)


def render(work, z, info, series, poses):
    public = info
    local = movie.reference_info(public)
    exports = (public, local)
    bases = [chart(series, ref) for ref in (False, True)]
    targets = [[], []]
    with ExitStack() as stack:
        writers = [movie.encoder(stack, work/item['file']) for item in exports]
        source = stack.enter_context(closing(movie.source_frames()))
        renderers = [stack.enter_context(movie.mj.Renderer(movie.m, height=h, width=w, max_geom=3000))
                     for w, h in (movie.SIZES[1], movie.SIZE)]
        for i, pose in enumerate(poses):
            robot = cedar.panels_for_frame(i, z, pose, renderers)
            panels = (robot, movie.local_panels(i, robot, source))
            row = tuple(movie.samples(p) for p in robot)
            targets[0].append(row)
            targets[1].append((movie.samples(panels[1][0]), *row[1:]) if i in HUMAN else row)
            for j, item in enumerate(exports):
                frame = cedar.layout(i, panels[j], bases[j], item, z, series)
                availability(frame, i, item['hand_track'])
                if i in movie.STILLS:
                    prefix = movie.products(item)[1]
                    frame.resize((1440, 810), Image.Resampling.LANCZOS).save(
                        work/f'{prefix}{i:03d}.jpg', quality=95)
                writers[j].send(frame.tobytes())
        require(next(source, None) is None, 'unexpected extra source frames')
    for item, expected in zip(exports, targets, strict=True):
        movie.record(work, item, expected)


def run(key, verify_only=False):
    z, info, series, poses = prepare(key)
    dest = ROOT/(key+'_verified')
    if not verify_only:
        dest.mkdir(exist_ok=True)
        outputs = [movie.FILE, movie.ROBOT_FILE, movie.CHECKS, movie.ROBOT_CHECKS]
        outputs.extend(f'{prefix}{i:03d}.jpg' for prefix in ('body', 'robot_body') for i in movie.STILLS)
        require(not any((dest/name).exists() for name in outputs), 'existing replay retained')
        with TemporaryDirectory(dir=dest, prefix='occl-') as tmp:
            work = Path(tmp)
            render(work, z, info, series, poses)
            # Retarget jobs can update both the tracks and the traces while encoding.
            require(evidence(key)['receipts'] == info['audit_sha256'], 'changed audit during render')
            for path in work.iterdir():
                os.link(path, dest/path.name)
    movie.validate(dest, info)
    movie.validate(dest, movie.reference_info(info))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('key')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    run(args.key, args.verify_only)
