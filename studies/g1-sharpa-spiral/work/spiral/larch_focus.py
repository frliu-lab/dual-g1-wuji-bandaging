"""Quarter-speed replay with native first-touch curves and full winding slip."""
import argparse

import iris_focus as prior
from bay_movie import WIND, gold, label, muted, teal, white
from cove_rates import VERSIONS
from fern_focus import COLS, ROOT, run as render, validate
from larch_movie import ROLES, comparison, deltas, native_slip, verify_badges


def describe(key, report):
    info, traces = prior.describe(key, report, metrics=deltas)
    rows = deltas(report)['left_index_slip']
    info.update(slip_pad='left_index', slip_window_s=list(WIND), slip_unit='mm')
    for grid, pair, row, suffix in zip(info['grids'], report['pairs'], rows, VERSIONS, strict=True):
        grid['slip_change_pct'] = row['change_pct']
        for case, role in zip((report['baseline'], key), ROLES, strict=True):
            grid[role].update(native_slip(ROOT, case, suffix, pair, role, grid['hz']))
    return info, traces


def footer(draw, info):
    for x, grid in zip(COLS, info['grids'], strict=True):
        draw.line((x,1010,x+878,1010), fill='#34495a', width=2)
        label(draw,x,1044,'左食指绕带累计滑移   mm',23,white,True)
        a,b = (grid[role]['slip_mm'] for role in ROLES)
        label(draw,x+444,1044,f'{a:.5f}',27,gold,True,'rm')
        label(draw,x+480,1044,'→',23,muted,False,'mm')
        label(draw,x+516,1044,f'{b:.5f}',27,teal,True)
        diff = grid['slip_change_pct']
        label(draw,x+878,1044,f'{diff:+.2f}%',27,teal if diff < 0. else white,True,'rm')


def chart(info, traces):
    return prior.chart(info, traces, legend='紫色为左食指，曲线以各自初触白点为零时刻',
                       footer=footer)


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
