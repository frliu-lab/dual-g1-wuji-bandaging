"""Robot-only handoff with two native left-index first loads and thumb gaps."""
import sys

import numpy as np

from bay_movie import ImageDraw, bg, gold, label, muted, require, run as render, teal, white
from bower_evidence import surface
from cove_movie import comparison as paired, verify_badges as check_badges
from cove_rates import RATES, VERSIONS
from iris_evidence import BASE, WINDOW
from iris_motion import onset
from reed_movie import annotate as earlier, badge as cut_badge, deltas as previous_fields

ROLES = ('before', 'after')


def event(touch, hz):
    require(len(touch['events']) == 1 and touch['recontacts'] == 0
            and touch['free_after_onset_ms'] == 0., 'interrupted index contact')
    row, = touch['events']
    t = row['start_s']
    require(WINDOW[0] <= t < row['stop_exclusive_s'] == WINDOW[1]
            and abs(round(t*hz)-t*hz) < 1.e-8
            and 0. < row['first_N'] <= row['peak_N'] < float('inf'),
            'invalid initial force or clock')
    return row


def measures(report):
    """Shared native indicators, before applying the release's force targets."""
    fields = previous_fields(report)
    handoff, loads = [], []
    for p, hz in zip(report['pairs'], RATES, strict=True):
        require(p['dt_ms'] == 1000/hz and
                p['after_solver_gap_mm'] > p['before_solver_gap_mm'] > 0.,
                'displayed rate or native thumb clearance')
        old, new = (p[r+'_native'] for r in ROLES)
        for row in (old, new):
            require(0. < row['peak'] < float('inf') and 36 <= row['joint'] < 58
                    and WINDOW[0] <= row['time_s'] < WINDOW[1], 'fourth handoff peak')
        handoff.append(dict(hz=hz, before=old, after=new))
        a, b = (event(p[r+'_touchdown'], hz) for r in ROLES)
        loads.append(dict(hz=hz, before=a, after=b,
                          change_pct=100.*(b['first_N']/a['first_N']-1.)))
    return dict(**fields, native_handoff=handoff, index_touchdown=loads)


def deltas(report):
    fields = measures(report)
    coarse = fields['index_touchdown'][0]
    require(coarse['after']['first_N'] < coarse['before']['first_N'],
            'coarse first force did not drop')
    return fields


def comparison(folder, key):
    report = paired(folder, key, baseline=BASE, suffix='_iris')
    deltas(report)
    return report


def native_trace(folder, case, suffix, pair, role, hz):
    name = case+suffix
    with np.load(folder/(name+'.npz'), allow_pickle=False) as z, \
            np.load(folder/(case+'_glide.npz'), allow_pickle=False) as archived:
        require(float(z['dt']) == 1./hz and pair['dt_ms'] == 1000./hz, 'raw solver clock')
        trace = z['release_trace']
        np.testing.assert_array_equal(trace, archived[name+'_release'], strict=True)
        onset(trace, hz, pair[role+'_touchdown'])
        gap = surface(name, hz, z['cmc_history'], pair[role])
        require(gap == pair[role+'_solver_gap_mm'], 'whole-run thumb minimum')
    return trace


def render_report(folder, key):
    report = comparison(folder, key)
    for p, hz, suffix in zip(report['pairs'], RATES, VERSIONS, strict=True):
        for case, role in zip((BASE, key), ROLES, strict=True):
            native_trace(folder, case, suffix, p, role, hz)
    return report


def verify_badges(folder, key, local):
    check_badges(folder, key, local, compare=comparison, metrics=deltas)


def badge(draw, report, x, y, field='first_N', *, metrics=deltas):
    if field == 'cut_mN':
        return cut_badge(draw, report, x, y, field)
    require(field in ('first_N','gap_um'), 'unsupported comparison')
    data = metrics(report)
    if field == 'gap_um':
        label(draw, x, y, '最小间距变化   μm', 22, white, True)
        for i, diff in enumerate(data['solver_gap_change_um']):
            u = x+220+273*i
            label(draw, u, y, f'{1000/RATES[i]:.2f} ms', 21, muted)
            label(draw, u+237, y, f'{diff:+.5f}', 26, teal if i else white, True, 'rm')
        return
    label(draw, x, y, '左食指初触力  N', 21, white, True)
    for i, row in enumerate(data['index_touchdown']):
        u = x+172+304*i
        label(draw, u, y, f'{1000/RATES[i]:.2f} ms', 19, muted)
        a, b = (row[r][field] for r in ROLES)
        label(draw, u+168, y, f'{a:.5f}', 21, gold, True, 'rm')
        label(draw, u+185, y, '→', 20, white, False, 'mm')
        label(draw, u+201, y, f'{b:.5f}', 21, teal, True)


def annotate(frame, i, k, curves, report, header):
    earlier(frame, i, k, curves, report, header)
    if i == 3:
        draw = ImageDraw.Draw(frame)
        draw.rectangle((40, 1041, 940, 1079), fill=bg)
        label(draw, 40, 1060, '紫色为左食指。初触力取接卷时首个受力积分步。下图统计左手 22 个关节。', 19, muted)
    return frame


def run(key):
    render(key, compare=render_report, badge=badge, deltas=deltas, overlay=annotate,
           highlight_index=True)


if __name__ == '__main__':
    run(sys.argv[1])
