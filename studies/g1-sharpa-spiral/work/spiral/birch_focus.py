"""Quarter-speed exchange with the full-run RMS and native contact traces."""
import argparse

from PIL import ImageDraw

import iris_focus as prior
from bay_movie import WIND, bg, gold, label, muted, require, teal, white
from birch_movie import ROLES, comparison, deltas, native_slip, verify_badges
from cove_rates import LEFT, VERSIONS
from fern_focus import ROOT, run as render, validate
from maple_focus import check_impulses
from willow_focus import footer


def describe(key, report):
    info, traces = prior.describe(key, report, metrics=deltas)
    fields = deltas(report)
    info.update(slip_pad='left_index', slip_window_s=list(WIND), slip_unit='mm',
                impulse_window_ms=[[0,10],[0,20]], impulse_unit='mN·s',
                impulse_endpoint='exclusive', full_rms_hz=500, full_rms_window_s=[0.,32.],
                displayed_metrics=['full_rms_rad_s3','first_N','native_peak_rad_s3'])
    for i, (grid, pair, suffix, curves) in enumerate(zip(info['grids'], report['pairs'],
                                                      VERSIONS, traces, strict=True)):
        grid['slip_change_pct'] = fields['left_index_slip'][i]['change_pct']
        grid['full_rms_change_pct'] = fields['full_rms_change_pct'][i]
        for case, role, curve in zip((report['baseline'], key), ROLES, curves, strict=True):
            entry = pair[role+'_index_onset']
            require(grid[role]['release_sha256'] == entry['trace_sha256'], 'force trace changed')
            check_impulses(*curve, entry, grid['hz'])
            grid[role].update(index_onset=entry, full_rms_rad_s3=pair[role]['left_stats']['full'],
                              **native_slip(ROOT, case, suffix, pair, role, grid['hz']))
    return info, traces


def rms_row(draw, info):
    require(info['full_rms_hz'] == 500 and info['full_rms_window_s'] == [0.,32.],
            'full RMS clock')
    draw.rectangle((36,602,1884,668),fill=bg)
    label(draw,36,636,'左手全程 RMS   rad/s³',24,white,True)
    label(draw,387,636,'500 Hz   /   32 秒',21,muted)
    for x, grid in zip(LEFT[1:],info['grids'],strict=True):
        a,b = (grid[r]['full_rms_rad_s3'] for r in ROLES)
        change = grid['full_rms_change_pct']
        require(change == 100.*(b/a-1.), 'wrong full RMS comparison')
        label(draw,x,636,f'{a:.3f}',28,gold,True)
        label(draw,x+141,636,'→',23,muted)
        label(draw,x+187,636,f'{b:.3f}',28,teal,True)
        label(draw,x+600,636,f'{change:+.3f}%',26,teal if change < 0. else white,True,'rm')


def chart(info, traces):
    legend = '紫色为左食指，白点为初触。左手统计覆盖 22 个关节。'
    layer = prior.chart(info, traces, legend=legend, footer=footer)
    rms_row(ImageDraw.Draw(layer),info)
    return layer


def verify(key):
    verify_badges(ROOT,key,True)
    expected,_ = describe(key,comparison(ROOT,key))
    validate(ROOT/(key+'_verified'),expected)


def run(key):
    render(key, compare=comparison, badges=verify_badges, inspect=describe, paint=chart,
           compose=prior.layout)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('key')
    parser.add_argument('--verify-only',action='store_true')
    args = parser.parse_args()
    (verify if args.verify_only else run)(args.key)
