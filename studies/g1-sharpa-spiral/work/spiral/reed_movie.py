"""Release overlays for thumb clearance, full-hand jerk and uncut tension."""
import math
import sys

from bay_movie import (ImageDraw, annotate as earlier_overlay, bg, gold, label,
                       muted, require, run as render, teal, white)
from cove_movie import (comparison as paired, deltas as prior_deltas,
                        verify_badges as check_badges)

BASE = 'covc2'


def metrics(pair, role):
    """Keep the native minimum separate from the 500 Hz common-clock plot."""
    cut = pair[role + '_precut']
    require(cut['hz'] == 1000 / pair['dt_ms'] and cut['nonpositive_steps'] == 0,
            'signed pre-cut clock')
    values = dict(gap_um=1000.*pair[role + '_solver_gap_mm'],
                  rms=pair[role]['left_stats']['full'],
                  cut_mN=1000.*cut['min_N'])
    require(all(0. < v < math.inf for v in values.values()), 'invalid replay metric')
    return values


def deltas(report):
    fields = prior_deltas(report)
    require(report['full_rms_hz'] == 500, 'full-hand sample rate')
    fields['displayed_measures'] = [
        dict(dt_ms=p['dt_ms'], before=metrics(p,'before'), after=metrics(p,'after'))
        for p in report['pairs']]
    return fields


def comparison(folder, key):
    report = paired(folder, key, baseline=BASE, suffix='_reed')
    deltas(report)
    return report


def verify_badges(folder, key, local):
    check_badges(folder, key, local, compare=comparison, metrics=deltas)


def badge(draw, report, x, y, field='rms'):
    """Use the movie grid. Compute the displayed delta before rounding the inputs."""
    pair = report['pairs'][0]
    title, unit, digits = {'rms': ('全程左手 RMS', 'rad/s³', 3),
                           'gap_um': ('最小间距', 'μm', 5),
                           'cut_mN': ('剪断前最低张力', 'mN', 3)}[field]
    a,b = (metrics(pair,r)[field] for r in ('before','after'))
    change = (f'{(b/a-1.)*100:+.3f}%' if field == 'rms'
              else f'{b-a:+.{digits}f} {unit}')
    label(draw, x, y, f'0.50 ms   {title}', 20, white, True)
    label(draw, x+359, y, f'{a:.{digits}f}', 25, gold, True, 'rm')
    label(draw, x+380, y, '→', 23, white, False, 'mm')
    label(draw, x+401, y, f'{b:.{digits}f}', 25, teal, True)
    label(draw, x+535, y, unit, 20, muted)
    label(draw, x+762, y, change, 22, white, True, 'rm')


def annotate(frame, i, k, curves, report, header):
    earlier_overlay(frame, i, k, curves, report, header)
    if i in (2,4):
        draw = ImageDraw.Draw(frame)
        draw.rectangle((300, 26, 1110, 82), fill=bg)
        header(draw, report, 324, 53, 'gap_um' if i==2 else 'cut_mN')
        draw.rectangle((40,1041,937,1079),fill=bg)
        text = ('橙色为左拇指掌骨，青色为掌面。上方为全程逐步最小间距，下方剖面按 500 Hz 采样。'
                if i == 2 else
                '下方视角隐藏桌面。逐步统计 13.56 s 至剪断前的有符号张力。最低点若在末 20 ms 内，以白点标记。')
        label(draw,40,1060,text,18,muted)
    return frame


def run(key):
    render(key, compare=comparison, badge=badge, deltas=deltas, overlay=annotate)


if __name__ == '__main__':
    run(sys.argv[1])
