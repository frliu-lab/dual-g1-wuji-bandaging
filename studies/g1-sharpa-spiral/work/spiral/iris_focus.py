"""Local synchronized quarter-speed replay and four raw left-index force traces."""
import argparse

import numpy as np
from PIL import ImageDraw

import fern_focus as replay
from bay_movie import gold, label, muted, require, teal, white
from cove_rates import COLORS, VERSIONS, fingerprint
from fern_focus import COLS, ROOT, START
from iris_movie import ROLES, comparison, deltas, event, native_trace, verify_badges

WINDOW_MS = (-4, 20)


def waveform(trace, hz, touch):
    """Use every integration step, including the unloaded sample just before contact."""
    row = event(touch, hz)
    onset = round((row['start_s']-5.6)*hz)
    offsets = np.arange(round(WINDOW_MS[0]*hz/1000), round(WINDOW_MS[1]*hz/1000)+1)
    force = trace[onset+offsets, 1]
    require((force[offsets < 0] == 0.).all() and (force[offsets >= 0] > 0.).all()
            and force.max() <= row['peak_N'] and trace[onset, 1] == row['first_N'],
            'first loaded native sample mismatch')
    return offsets*1000./hz, force


def describe(key, report, *, metrics=deltas):
    # Retain the source, pose, time and native jerk checks from the previous replay.
    info, _ = replay.describe(key, report)
    loads = metrics(report)['index_touchdown']
    traces = []
    for g, p, row, suffix in zip(info['grids'], report['pairs'], loads, VERSIONS, strict=True):
        hz = g['hz']
        g.update(marker_digit='index', first_force_change_pct=row['change_pct'])
        curves = []
        for case, role in zip((report['baseline'], key), ROLES, strict=True):
            trace = native_trace(ROOT, case, suffix, p, role, hz)
            t, wave = waveform(trace, hz, p[role+'_touchdown'])
            g[role].update(touchdown=row[role], release_sha256=fingerprint(trace),
                           force_sha256=fingerprint(wave), force_samples=len(wave))
            curves.append((t, wave))
        traces.append(curves)
    top = max(wave.max() for grid in traces for _, wave in grid)
    info.update(force_window_ms=list(WINDOW_MS), force_limit_N=float(np.ceil(top*20)/20),
                force_hz=[g['hz'] for g in info['grids']], force_channel='left_index',
                force_time_origin='first positive native sample per run', force_unit='N',
                plotted_quantity='index_force')
    return info, traces


def xp(x, ms):
    a, b = WINDOW_MS
    return x+245+633*(ms-a)/(b-a)


def chart(info, traces, *, legend='紫色标记左食指，画面同步显示两种步长的接卷动作',
          footer=None):
    layer = replay.header(info, legend)
    draw = ImageDraw.Draw(layer)
    top = info['force_limit_N']
    for x, g, curves, color in zip(COLS, info['grids'], traces, COLORS, strict=True):
        label(draw, x, 718, f"{g['dt_ms']:.2f} ms", 29, color, True)
        label(draw, x+154, 718, f"{g['hz']:,} Hz", 21, muted)
        label(draw, x+300, 718, '左食指初触力    N', 24, white, True)
        delta = g['first_force_change_pct']
        label(draw, x+878, 718, f'{delta:+.2f}%', 29, teal if delta < 0 else white, True, 'rm')
        for i, ((t, wave), role, title, col) in enumerate(zip(
                curves, ROLES, ('调整前','调整后'), (gold, teal), strict=True)):
            y = 810+108*i
            row = g[role]['touchdown']
            label(draw, x, y-32, title, 20, col, True)
            label(draw, x, y, f"{row['first_N']:.5f} N", 26, white, True)
            label(draw, x, y+31, f"{row['start_s']:.5f} s", 18, muted)
            for h, value in ((y-38, top), (y+38, 0.)):
                draw.line((x+245, h, x+878, h), fill='#41546a')
                label(draw, x+232, h, f'{value:g}', 17, muted, False, 'rm')
            first, = np.flatnonzero(t == 0.)
            require(wave[first] == row['first_N'] and 0. <= wave.min() <= wave.max() <= top,
                    'first force point or scale')
            pts = np.rint(np.c_[xp(x,t), y+38-76*wave/top]).astype(int).tolist()
            u, v = pts[first]
            draw.line((u, y-38, u, y+38), fill='#73899b')
            draw.line([tuple(p) for p in pts], fill=col, width=3)
            draw.ellipse((u-5, v-5, u+5, v+5), fill=white)
        for tick in range(WINDOW_MS[0], WINDOW_MS[1]+1, 4):
            label(draw, round(xp(x,tick)), 987, f'{tick} ms', 18, muted, False, 'mm')
    if footer:
        footer(draw, info)
    else:
        label(draw, 36, 1041, '每条曲线以自身初触时刻为零点。白点为首次受力，竖线跟随画面时间。', 21, muted)
        label(draw, 1884, 1041, '真人按原帧慢放，机器人每秒取 100 个仿真姿态。', 21, muted, False, 'rm')
    return layer


def layout(i, images, layer, info):
    frame = replay.layout(i, images, layer, info, jerk_cursor=False)
    draw = ImageDraw.Draw(frame)
    for x, grid in zip(COLS, info['grids'], strict=True):
        for j, role in enumerate(ROLES):
            ms = (START+i)*10 - grid[role]['touchdown']['start_s']*1000
            if WINDOW_MS[0] <= ms <= WINDOW_MS[1]:
                u, y = round(xp(x, ms)), 810+108*j
                draw.line((u, y-40, u, y+40), fill=white, width=2)
    return frame


def verify(key):
    verify_badges(ROOT, key, True)
    expected, _ = describe(key, comparison(ROOT, key))
    replay.validate(ROOT/(key+'_verified'), expected)


def run(key):
    replay.run(key, compare=comparison, badges=verify_badges,
               inspect=describe, paint=chart, compose=layout)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('key')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    (verify if args.verify_only else run)(args.key)
