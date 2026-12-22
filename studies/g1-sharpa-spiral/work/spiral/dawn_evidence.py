"""Compare both solver rates with pinec0 after passing the hollyj1 checks."""
import json
import sys

import numpy as np

import cedron_evidence as prior
from cedron_evidence import HZ, ROOT, WINDOW, read, require
from catch_evidence import SAMPLES

BASE = 'pinec0'
FINE_PEAK_LIMIT = 36298.
FINE_RMS_LIMIT = 592.059


def fine_peak_change(report):
    """Signed percentage relative to the fine-grid reference, before rounding."""
    coarse, fine = report['pairs']
    require((coarse['dt_ms'], fine['dt_ms']) == (.5, .25), 'solver order')
    old, new = (fine[role + '_native']['peak'] for role in ('before', 'after'))
    require(np.isfinite([old, new]).all() and old > 0. and new >= 0., 'fine peak')
    return 100. * (new / old - 1.)


def goals(pair):
    """Prior gates are against hollyj1. Compare the new fine-grid targets with pinec0."""
    require(pair['dt_ms'] in (.5, .25), 'solver rate')
    current = pair['after']
    cut = pair['after_precut']
    gates = dict(
        middle_slip=0. <= pair['after_middle']['path_mm'] <= prior.MIDDLE_LIMIT_MM,
        right_slip=0. <= current['path_mm'][1] < 4.20,
        left_slip=0. <= current['path_mm'][4] < .10,
        axial_drift=0. <= current['drift_mm'] < 2.90,
        precut=cut['min_N'] > 0. and cut['nonpositive_steps'] == 0,
        supported=pair['after_support']['unsupported'] == 0,
    )
    if pair['dt_ms'] == .25:
        a, b = pair['before_native'], pair['after_native']
        gates.update(fine_peak=0. <= b['peak'] < min(a['peak'], FINE_PEAK_LIMIT),
                     fine_rms=0. <= b['rms'] < min(a['rms'], FINE_RMS_LIMIT))
    return gates


def check_row(row, case, suffix, hz):
    """Recheck the prior decisions and tie the high-rate angles to the full replay."""
    require(row['dt_ms'] == 1000 / hz and row['after_precut'] == row['precut'],
            'prior solver grid or cut')
    expected = prior.goals(row)
    expected['retreat_travel'] = row['after_retreat']['travel_mm'] < row['before_retreat']['travel_mm']
    require(row['gates'] == expected and all(expected.values()), 'prior gates')
    data = prior.traces(case, suffix)
    require(prior.replay(case + suffix, hz, row, data) == row['after_replay'], 'prior replay')
    start, stop = (round(t * 500) for t in SAMPLES)
    np.testing.assert_array_equal(data['fourth'][::hz // 500], data['left'][start:stop])


def comparison(key, base, current):
    require(key not in (BASE, prior.BASE), 'need a new paired trial')
    for case, source in ((BASE, base), (key, current)):
        require(source['case'] == case and source['baseline'] == prior.BASE
                and source['passed'] is True and len(source['pairs']) == 2
                and tuple(source['window_s']) == WINDOW, 'previous release')
    # Keep the candidate retreat digest bound to its own *_retreat.json.
    # The baseline retreat samples are bound separately by the pinec0 release.
    result = dict(current, baseline=BASE, pairs=[], before_retreat_sha256=base['retreat_sha256'],
                  fine_peak_limit=FINE_PEAK_LIMIT, fine_rms_limit=FINE_RMS_LIMIT)
    for i, (hz, suffix) in enumerate(zip(HZ, ('', 'Half'), strict=True)):
        pair = dict(dt_ms=1000 / hz, precut=current['pairs'][i]['precut'])
        for role, source in (('before', base), ('after', current)):
            row = source['pairs'][i]
            check_row(row, source['case'], suffix, hz)
            for field, value in row.items():
                if field == 'after' or field.startswith('after_'):
                    pair[role + field[5:]] = value
        pair['solver_gap_mm'] = pair['after_solver_gap_mm']
        pair['gates'] = goals(pair)
        result['passed'] &= all(pair['gates'].values())
        result['pairs'].append(pair)
        print(key + suffix, 'failed', [k for k, v in pair['gates'].items() if not v])
    result['fine_peak_change_pct'] = fine_peak_change(result)
    return result


def compare(key):
    require(key not in (BASE, prior.BASE), 'need a new paired trial')
    return comparison(key, prior.verify(BASE), prior.verify(key))


def verify(key):
    result = compare(key)
    require(result['passed'] and result == read(key + '_dawn'), 'changed fourth-transfer comparison')
    return result


def certify(key):
    require(key not in (BASE, prior.BASE), 'need a new paired trial')
    result = comparison(key, prior.verify(BASE), prior.certify(key))
    require(result['passed'], 'fine-grid jerk, slip, support or tension failed')
    path = ROOT / (key + '_dawn.json')
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    require(read(key + '_dawn') == result, 'saved comparison')
    return result


if __name__ == '__main__':
    verify(sys.argv[1])
