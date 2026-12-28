"""Robot views with the fourth-touch left index impulses and right index winding slip."""
import json
import sys

import numpy as np

import iris_movie as prior
from bay_movie import ImageDraw, WIND, bg, gold, label, muted, require, run as render, teal, white
from cove_movie import comparison as paired, verify_badges as check_badges
from cove_rates import RATES, VERSIONS, fingerprint
from iris_movie import ROLES
from iris_motion import onset
from maple_evidence import BASE


def deltas(report):
    fields = prior.measures(report)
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
            if hz == 4000:
                require(obs['after'][field] < obs['before'][field], 'fine impulse did not drop')
        old, new = (pair[role]['path_mm'][1] for role in ROLES)
        require(0. < old < float('inf') and 0. <= new < float('inf'), 'right index winding slip')
        if hz == 4000:
            require(new < old, 'fine right index slip did not drop')
        rows.append(dict(hz=hz, before_mm=old, after_mm=new, change_pct=100.*(new/old-1.)))
        impulses.append(dict(hz=hz, **obs))
    return dict(**fields, index_slip_window_s=list(WIND), right_index_slip=rows,
                left_index_impulse=impulses, impulse_unit='mN·s')


def comparison(folder, key):
    report = paired(folder, key, baseline=BASE, suffix='_maple')
    deltas(report)
    return report


def native_slip(folder, case, suffix, pair, role, hz):
    """Match all six unsampled increments to the solver, then select the right index."""
    name = case + suffix
    n = round((WIND[1]-WIND[0])*hz)
    with np.load(folder/(name+'.npz'), allow_pickle=False) as raw, \
            np.load(folder/(case+'_glide.npz'), allow_pickle=False) as compact:
        log = raw['slip_log']
        require(float(raw['dt']) == 1./hz and pair['dt_ms'] == 1000./hz
                and log.shape == (n,2,6) and np.isfinite(log).all() and log.min() >= 0.,
                'winding slip clock or shape')
        np.testing.assert_allclose(raw['force_stats'][:,0], WIND[0]+np.arange(n)/hz,
                                   atol=1.e-10, rtol=0.)
        np.testing.assert_array_equal(log[:,0], compact[name+'_path'], strict=True)
        np.testing.assert_allclose(log[:,0].sum(0), pair[role]['path_mm'], atol=1.e-12, rtol=0.)
    return dict(slip_sha256=fingerprint(log[:,0,1]), slip_samples=n,
                slip_mm=pair[role]['path_mm'][1])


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
            require(item[role+'_right_mm'] == [r[role+'_mm'] for r in item['right_index_slip']],
                    'transfer slip table changed')


def badge(draw, report, x, y, field=None):
    if field is not None:
        return prior.badge(draw, report, x, y, field, metrics=deltas)
    row = deltas(report)['left_index_impulse'][1]
    label(draw, x, y, '0.25 ms   左食指冲量 mN·s', 20, white, True)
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
        label(draw,40,1060,'右食指绕带累计滑移   mm',20,white,True)
        for j, row in enumerate(deltas(report)['right_index_slip']):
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
