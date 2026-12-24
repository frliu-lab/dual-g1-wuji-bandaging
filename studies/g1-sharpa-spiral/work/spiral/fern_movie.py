"""Match the two fourth-transfer peaks and both native thumb clearances to rdfl4."""
import sys

from bay_movie import label, muted, require, run as render, teal, white
from cove_movie import comparison as paired, verify_badges as check_badges
from reed_movie import annotate, badge as cut_badge, deltas as previous_fields

BASE = 'rdfl4'
RATES = (2000, 4000)


def deltas(report):
    fields = previous_fields(report)
    rows = []
    for p, hz in zip(report['pairs'], RATES, strict=True):
        require(p['dt_ms'] == 1000 / hz, 'displayed rate')
        old, new = (p[r + '_native'] for r in ('before', 'after'))
        require(0. < new['peak'] < old['peak'] < float('inf') and
                p['after_solver_gap_mm'] > p['before_solver_gap_mm'] > 0.,
                'nominal handoff or clearance improvement missing')
        for measure in (old, new):
            require(36 <= measure['joint'] < 58 and 11.70 <= measure['time_s'] < 12.70,
                    'fourth handoff outside the displayed window')
        rows.append(dict(hz=hz, before=old, after=new))
    fields['native_handoff'] = rows
    return fields


def comparison(folder, key):
    report = paired(folder, key, baseline=BASE, suffix='_fern')
    deltas(report)
    return report


def verify_badges(folder, key, local):
    check_badges(folder, key, local, compare=comparison, metrics=deltas)


def badge(draw, report, x, y, field='peak'):
    """Same-rate differences only. The two numbers always have explicit step labels."""
    if field == 'cut_mN':
        return cut_badge(draw, report, x, y, field)
    if field == 'gap_um':
        title = '最小间距变化   μm'
        values = [f'{d:+.5f}' for d in deltas(report)['solver_gap_change_um']]
    else:
        require(field == 'peak', 'unexpected comparison metric')
        title = '左手峰值变化'
        values = [f"{report[clock + '_peak_change_pct']:+.2f}%" for clock in ('coarse','fine')]
    label(draw, x, y, title, 22, white, True)
    for i, value in enumerate(values):
        left = x + 220 + 273*i
        label(draw, left, y, f'{1000/RATES[i]:.2f} ms', 21, muted)
        label(draw, left+237, y, value, 26, teal if i else white, True, 'rm')


def run(key):
    render(key, compare=comparison, badge=badge, deltas=deltas, overlay=annotate)


if __name__ == '__main__':
    run(sys.argv[1])
