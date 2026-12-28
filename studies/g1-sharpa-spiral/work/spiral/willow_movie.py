"""Verified fourth-transfer first touch and native left-hand peak versus cdi0."""
import json
import sys

import numpy as np

import iris_movie as prior
from bay_movie import ImageDraw, WIND, bg, gold, label, muted, require, run as render, teal, white
from cove_movie import comparison as paired, verify_badges as check_badges
from cove_rates import RATES, VERSIONS
from fern_focus import envelope
from iris_movie import ROLES
from iris_motion import onset
from larch_movie import native_slip
from willow_evidence import BASE


def deltas(report):
    """Retain measured baselines separately from the inherited acceptance ceilings."""
    fields = prior.previous_fields(report)
    peaks, loads, slips, impulses = [], [], [], []
    for p, hz in zip(report['pairs'], RATES, strict=True):
        limits = p['hold_limits']
        require(p['dt_ms'] == 1000/hz, 'native clock')
        native = {r: p[r+'_native'] for r in ROLES}
        events = {r: prior.event(p[r+'_touchdown'], hz) for r in ROLES}
        obs = {r: p[r+'_index_onset'] for r in ROLES}
        for role, row in native.items():
            require(0. < limits['lrck2_solver_gap_mm'] < p[role+'_solver_gap_mm'] < np.inf
                    and 0. < limits['lrck2_gap_mm'] < p[role]['gap_mm'] < np.inf,
                    'thumb clearance')
            require(0. < row['peak'] < np.inf and 36 <= row['joint'] < 58
                    and prior.WINDOW[0] <= row['time_s'] < prior.WINDOW[1], 'fourth handoff peak')
            entry = obs[role]
            require(entry['hz'] == hz and all(entry[k] == events[role][k] for k in ('start_s','first_N'))
                    and 0. < entry['impulse_10ms_mNs'] < entry['impulse_20ms_mNs'] < np.inf,
                    'fourth-touch impulse or contact changed')
        for ms in (10,20):
            field = f'impulse_{ms}ms_mNs'
            require(all(x[f'samples_{ms}ms'] == ms*hz//1000 for x in obs.values()),
                    'native contact window')
            cap = limits[('mpm2_' if hz == 2000 else 'lrck2_') + field]
            require(obs['after'][field] < cap < np.inf, 'historical impulse limit')
        old, new = (p[r]['path_mm'][4] for r in ROLES)
        require(0. < old < .1 and 0. <= new < .1, 'left index winding slip')
        if hz == 2000:
            require(events['after']['first_N'] < events['before']['first_N'],
                    'coarse first force did not drop')
            require(native['after']['peak'] < native['before']['peak'],
                    'coarse fourth native jerk peak did not drop')
        else:
            require(new < limits['mpm2_left_mm'] < np.inf, 'historical fine left slip limit')
        change = 100.*(events['after']['first_N']/events['before']['first_N']-1.)
        peaks.append(dict(hz=hz, **native))
        loads.append(dict(hz=hz, change_pct=change, **events))
        slips.append(dict(hz=hz, before_mm=old, after_mm=new, change_pct=100.*(new/old-1.)))
        impulses.append(dict(hz=hz, **obs))
    return dict(**fields, native_handoff=peaks, index_touchdown=loads, index_slip_window_s=list(WIND),
                left_index_slip=slips, left_index_impulse=impulses, impulse_unit='mN·s')


def comparison(folder, key):
    report = paired(folder, key, baseline=BASE, suffix='_willow')
    deltas(report)
    return report


def render_report(folder, key):
    report = comparison(folder, key)
    for p, hz, suffix in zip(report['pairs'], RATES, VERSIONS, strict=True):
        for case, role in zip((BASE, key), ROLES, strict=True):
            trace = prior.native_trace(folder, case, suffix, p, role, hz)
            require(onset(trace, hz, p[role+'_touchdown']) == p[role+'_index_onset'],
                    'contact impulse does not match raw force')
            name = case+suffix
            with np.load(folder/(name+'.npz'), allow_pickle=False) as raw, \
                    np.load(folder/(case+'_catch.npz'), allow_pickle=False) as saved:
                q = raw['fourth_left']
                np.testing.assert_array_equal(q, saved[name], strict=True)
                envelope(q, hz, p[role+'_native'])
            native_slip(folder, case, suffix, p, role, hz)
    return report


def verify_badges(folder, key, local):
    check_badges(folder, key, local, compare=comparison, metrics=deltas)
    if local:
        source = folder/(key+'_verified')/'transfer_checks.json'
        item, = json.loads(source.read_text(encoding='utf-8'))
        for role in ROLES:
            require(item[role+'_left_index_mm'] == [r[role+'_mm'] for r in item['left_index_slip']],
                    'transfer slip table changed')


def badge(draw, report, x, y, field=None):
    if field == 'gap_um':
        label(draw, x, y, '最小间距变化   μm', 22, white, True)
        for i,diff in enumerate(deltas(report)['solver_gap_change_um']):
            u = x+220+273*i
            label(draw, u, y, f'{1000/RATES[i]:.2f} ms', 21, muted)
            label(draw, u+237, y, f'{diff:+.5f}', 26, teal if diff > 0 else white, True, 'rm')
        return
    if field is not None:
        return prior.badge(draw, report, x, y, field, metrics=deltas)
    data = deltas(report)
    force, jerk = data['index_touchdown'][0], data['native_handoff'][0]
    label(draw, x, y, '0.50 ms 左食指初触力 N', 18, white, True)
    label(draw, x+286, y, f"{force['before']['first_N']:.4f}", 21, gold, True, 'rm')
    label(draw, x+303, y, '→', 20, white, False, 'mm')
    label(draw, x+320, y, f"{force['after']['first_N']:.4f}", 21, teal, True)
    label(draw, x+405, y, '左手角加加速度峰值 rad/s³', 17, white, True)
    label(draw, x+681, y, f"{jerk['before']['peak']:.0f}", 20, gold, True, 'rm')
    label(draw, x+698, y, '→', 19, white, False, 'mm')
    label(draw, x+715, y, f"{jerk['after']['peak']:.0f}", 20, teal, True)


def annotate(frame, i, k, curves, report, header):
    prior.annotate(frame, i, k, curves, report, header)
    if i == 3:
        draw = ImageDraw.Draw(frame)
        draw.rectangle((40,1041,937,1079), fill=bg)
        label(draw,40,1060,'左食指绕带累计滑移   mm',20,white,True)
        for j, row in enumerate(deltas(report)['left_index_slip']):
            x = 300+315*j
            label(draw,x,1060,f"{1000/row['hz']:.2f} ms",19,muted)
            label(draw,x+170,1060,f"{row['before_mm']:.5f}",21,gold,True,'rm')
            label(draw,x+188,1060,'→',19,white,False,'mm')
            label(draw,x+206,1060,f"{row['after_mm']:.5f}",21,teal,True)
    return frame


def run(key):
    render(key, compare=render_report, badge=badge, deltas=deltas, overlay=annotate,
           highlight_index=True)


if __name__ == '__main__':
    run(sys.argv[1])
