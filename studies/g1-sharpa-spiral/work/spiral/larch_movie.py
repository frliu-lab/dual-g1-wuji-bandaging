"""Robot views with the fourth-touch loads and full winding slip of the left index."""
from functools import partial
import json
import sys

import numpy as np

import iris_movie as prior
from bay_movie import ImageDraw, WIND, bg, gold, label, muted, require, run as render, teal, white
from cove_movie import comparison as paired, verify_badges as check_badges
from cove_rates import RATES, VERSIONS, fingerprint
from iris_movie import ROLES
from larch_evidence import BASE


def deltas(report):
    fields = prior.measures(report)
    rows = []
    for pair, load, hz in zip(report['pairs'], fields['index_touchdown'], RATES, strict=True):
        a, b = (load[role]['first_N'] for role in ROLES)
        old, new = (pair[role]['path_mm'][4] for role in ROLES)
        require(0. < old < .10 and 0. <= new < .10, 'index winding slip in mm')
        if hz == 4000:
            require(b < a and new < old, 'fine left index force or slip did not drop')
        else:
            require(b <= a, 'coarse first force rose')
        rows.append(dict(hz=hz, before_mm=old, after_mm=new, change_pct=100.*(new/old-1.)))
    return dict(**fields, index_slip_window_s=list(WIND), left_index_slip=rows)


def comparison(folder, key):
    report = paired(folder, key, baseline=BASE, suffix='_larch')
    deltas(report)
    return report


def native_slip(folder, case, suffix, pair, role, hz):
    """Match all six unsampled increments to the solver, then select the left index."""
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
    return dict(slip_sha256=fingerprint(log[:,0,4]), slip_samples=n,
                slip_mm=pair[role]['path_mm'][4])


def render_report(folder, key):
    report = comparison(folder, key)
    for p, hz, suffix in zip(report['pairs'], RATES, VERSIONS, strict=True):
        for case, role in zip((BASE, key), ROLES, strict=True):
            prior.native_trace(folder, case, suffix, p, role, hz)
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


badge = partial(prior.badge, metrics=deltas)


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
