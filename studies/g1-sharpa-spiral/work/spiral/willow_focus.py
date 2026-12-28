"""Source and both integrator rates, with full-rate fourth-transfer force and jerk."""
import argparse

import iris_focus as prior
from bay_movie import WIND, gold, label, muted, require, teal, white
from cove_rates import VERSIONS
from fern_focus import COLS, ROOT, run as render, validate
from maple_focus import check_impulses
from willow_movie import ROLES, comparison, deltas, native_slip, verify_badges


def describe(key, report):
    # prior.describe independently verifies both native fourth_left histories
    # before producing the index-force curves.
    info, traces = prior.describe(key, report, metrics=deltas)
    rows = deltas(report)['left_index_slip']
    info.update(slip_pad='left_index', slip_window_s=list(WIND), slip_unit='mm',
                impulse_window_ms=[[0,10],[0,20]], impulse_unit='mN·s',
                impulse_endpoint='exclusive', displayed_metrics=['first_N','native_peak_rad_s3'])
    for grid, pair, row, suffix, curves in zip(info['grids'], report['pairs'], rows,
                                              VERSIONS, traces, strict=True):
        grid['slip_change_pct'] = row['change_pct']
        for case, role, curve in zip((report['baseline'], key), ROLES, curves, strict=True):
            entry = pair[role+'_index_onset']
            require(grid[role]['release_sha256'] == entry['trace_sha256'], 'force trace changed')
            check_impulses(*curve, entry, grid['hz'])
            grid[role].update(index_onset=entry,
                              **native_slip(ROOT, case, suffix, pair, role, grid['hz']))
    return info, traces


def footer(draw, info):
    for x, grid in zip(COLS, info['grids'], strict=True):
        draw.line((x,1010,x+878,1010), fill='#34495a', width=2)
        label(draw,x,1043,'左手角加加速度峰值   rad/s³',22,white,True)
        before, after = (grid[role]['native']['peak'] for role in ROLES)
        change = grid['peak_change_pct']
        require(change == 100.*(after/before-1.), 'wrong jerk comparison')
        label(draw,x+464,1043,f'{before:,.1f}',27,gold,True,'rm')
        label(draw,x+501,1043,'→',23,muted,False,'mm')
        label(draw,x+538,1043,f'{after:,.1f}',27,teal,True)
        label(draw,x+878,1043,f'{change:+.2f}%',25,teal if change < 0. else white,True,'rm')


def chart(info, traces):
    legend = '紫色为左食指，白点为初触。峰值取左手 22 个关节。'
    return prior.chart(info, traces, legend=legend, footer=footer)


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
