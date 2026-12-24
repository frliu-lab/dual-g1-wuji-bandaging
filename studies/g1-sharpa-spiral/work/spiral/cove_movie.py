"""Robot-only replay of the same two accepted trials, emphasizing 0.50 ms."""
import json
import sys

from bay_movie import (STEPS, WINDOW, differences, gold, label, muted, require,
                       run as render, teal, white)

BASE = 'bayf4'


def deltas(report):
    pair = report['pairs'][0]
    change = 100. * (pair['after_native']['peak'] / pair['before_native']['peak'] - 1.)
    data = differences(report)
    require(data['fine_peak_change_pct'] == report['fine_peak_change_pct']
            and change == report['coarse_peak_change_pct'], 'native peak label mismatch')
    return dict(**data, coarse_peak_change_pct=change, badge_dt_ms=pair['dt_ms'])


def comparison(folder, key, *, baseline=BASE, suffix='_cove'):
    report = json.loads((folder / (key + suffix + '.json')).read_text(encoding='utf-8'))
    require(key != baseline and report['case'] == key and report['baseline'] == baseline
            and report['passed'] is True and len(report['pairs']) == 2
            and tuple(report['window_s']) == WINDOW, suffix + ' comparison')
    for pair, step in zip(report['pairs'], STEPS, strict=True):
        require(pair['dt_ms'] == step and pair['gates'] and all(pair['gates'].values()),
                'paired validation')
    deltas(report)
    return report


def coarse_badge(draw, report, x, y):
    pair = report['pairs'][0]
    change = report['coarse_peak_change_pct']
    label(draw, x, y, '0.50 ms  角加加速度峰值', 20, white, True)
    label(draw, x+370, y, f"{pair['before_native']['peak']:,.1f}", 27, gold, True, 'rm')
    label(draw, x+394, y, '→', 24, white, False, 'mm')
    label(draw, x+418, y, f"{pair['after_native']['peak']:,.1f}", 27, teal, True)
    label(draw, x+556, y, 'rad/s³', 21, muted)
    label(draw, x+761, y, f'{change:+.2f}%', 25, white, True, 'rm')


def verify_badges(folder, key, local, *, compare=comparison, metrics=deltas):
    report = compare(folder, key)
    dest = folder / (key + '_verified')
    for clip in ('grip', 'transfer') if local else ('grip',):
        payload = json.loads((dest / (clip + '_checks.json')).read_text(encoding='utf-8'))
        item = payload if clip == 'grip' else payload[0]
        require(item['trial'] == key and item['baseline'] == report['baseline']
                and item['displayed_dt_ms'] == .5 and
                all(item[k] == v for k, v in metrics(report).items()), 'coarse badge')


def run(key):
    render(key, compare=comparison, badge=coarse_badge, deltas=deltas)


if __name__ == '__main__':
    run(sys.argv[1])
