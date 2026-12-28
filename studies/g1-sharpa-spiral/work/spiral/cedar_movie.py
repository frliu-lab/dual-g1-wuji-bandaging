"""Robot views with the fourth-touch left index impulses and left index winding slip."""
import json
import sys

import iris_movie as prior
from bay_movie import ImageDraw, WIND, bg, gold, label, muted, require, run as render, teal, white
from cove_movie import comparison as paired, verify_badges as check_badges
from cove_rates import RATES, VERSIONS
from iris_movie import ROLES
from iris_motion import onset
from cedar_evidence import BASE
from larch_movie import native_slip


def deltas(report):
    # The previous release gained clearance. Keep its own lrck2 floor while
    # displaying the signed difference to mpm2, including any loss this round.
    fields = prior.previous_fields(report)
    handoff, loads = [], []
    for p,hz in zip(report['pairs'],RATES,strict=True):
        floor = p['hold_limits']['lrck2_solver_gap_mm']
        require(p['dt_ms'] == 1000/hz and 0. < floor < float('inf'),'thumb floor or clock')
        for role in ROLES:
            require(floor < p[role+'_solver_gap_mm'] < float('inf'),'native thumb minimum')
            require(0. < p['hold_limits']['lrck2_gap_mm'] < p[role]['gap_mm'] < float('inf'),
                    'sampled thumb minimum')
            row = p[role+'_native']
            require(0. < row['peak'] < float('inf') and 36 <= row['joint'] < 58
                    and prior.WINDOW[0] <= row['time_s'] < prior.WINDOW[1], 'fourth handoff peak')
        handoff.append(dict(hz=hz,before=p['before_native'],after=p['after_native']))
        a,b = (prior.event(p[r+'_touchdown'],hz) for r in ROLES)
        loads.append(dict(hz=hz,before=a,after=b,change_pct=100.*(b['first_N']/a['first_N']-1.)))
    fields.update(native_handoff=handoff,index_touchdown=loads)
    rows, impulses = [], []
    for pair, load, hz in zip(report['pairs'], fields['index_touchdown'], RATES, strict=True):
        obs = {role: pair[role+'_index_onset'] for role in ROLES}
        for role, entry in obs.items():
            require(entry['hz'] == hz and all(entry[k] == load[role][k] for k in ('first_N','start_s'))
                    and 0. < entry['impulse_10ms_mNs'] < entry['impulse_20ms_mNs'] < float('inf'),
                    'fourth-touch impulse or contact changed')
        for ms in (10,20):
            field = f'impulse_{ms}ms_mNs'
            require(all(x[f'samples_{ms}ms'] == ms*hz//1000 for x in obs.values()),
                    'native contact window')
            if hz == 2000:
                require(obs['after'][field] < obs['before'][field], 'coarse impulse did not drop')
            else:
                require(obs['after'][field] < pair['hold_limits']['lrck2_'+field],
                        'fine impulse lost historical gain')
        old, new = (pair[role]['path_mm'][4] for role in ROLES)
        require(0. < old < .1 and 0. <= new < .1, 'left index winding slip')
        if hz == 4000:
            require(new < old, 'fine left index slip did not drop')
        rows.append(dict(hz=hz, before_mm=old, after_mm=new, change_pct=100.*(new/old-1.)))
        impulses.append(dict(hz=hz, **obs))
    return dict(**fields, index_slip_window_s=list(WIND), left_index_slip=rows,
                left_index_impulse=impulses, impulse_unit='mN·s')


def comparison(folder, key):
    report = paired(folder, key, baseline=BASE, suffix='_cedar')
    deltas(report)
    return report


def render_report(folder, key):
    report = comparison(folder, key)
    for p, hz, suffix in zip(report['pairs'], RATES, VERSIONS, strict=True):
        for case, role in zip((BASE, key), ROLES, strict=True):
            trace = prior.native_trace(folder, case, suffix, p, role, hz)
            require(onset(trace, hz, p[role+'_touchdown']) == p[role+'_index_onset'],
                    'contact impulse does not match raw force')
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
    row = deltas(report)['left_index_impulse'][0]
    label(draw, x, y, '0.50 ms   左食指冲量 mN·s', 20, white, True)
    for i, ms in enumerate((10,20)):
        u = x+260+258*i
        a,b = (row[r][f'impulse_{ms}ms_mNs'] for r in ROLES)
        label(draw, u, y, f'{ms} ms', 18, muted)
        label(draw, u+135, y, f'{a:.5f}', 20, gold, True, 'rm')
        label(draw, u+149, y, '→', 18, white, False, 'mm')
        label(draw, u+163, y, f'{b:.5f}', 20, teal, True)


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
