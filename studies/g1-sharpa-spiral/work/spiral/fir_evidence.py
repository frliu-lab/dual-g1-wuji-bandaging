"""Compare uninterrupted trials with torcan0 on the two original solver clocks."""
import json
import sys

import numpy as np

from bower_evidence import tension
from canopy_evidence import ROOT, WINDOW, read, verify as verify_canopy

BASE = 'torcan0'
# Relative to the already smoothed transfer at the same rate. In addition the
# absolute peak, mean and RMS must still pass the earlier piersky1 comparison.
JERK_LIMIT = 1.10


def winding_floor(force, hz):
    """Keep the instantaneous minimum, even for a dip between 500 Hz samples."""
    if hz not in (2000, 4000):
        raise ValueError('expected full solver rate')
    low = tension(force, 1 / hz)
    common = force[::hz // 500]
    low['common_min_N'] = float(common.min())
    low['common_min_s'] = 5.60 + int(common.argmin()) / 500
    low['longest_below_012_ms'] = 0.
    boundaries = np.flatnonzero(np.diff(np.r_[False, force < .12, False]))
    if len(boundaries):
        low['longest_below_012_ms'] = int((boundaries[1::2] - boundaries[::2]).max()) * 1000 / hz
    return low


def goals(pair):
    """New comparisons supplement every gate in the previous release."""
    a, b = pair['before'], pair['after']
    if pair['dt_ms'] not in (.5, .25):
        raise ValueError('wrong integration step')
    tests = dict(
        native_clearance=pair['solver_gap_mm'] > pair['before_solver_gap_mm'],
        sampled_clearance=b['gap_mm'] > a['gap_mm'],
        right_index=0. <= b['path_mm'][1] < a['path_mm'][1],
        fine_tension=pair['dt_ms'] == .5 or b['min_N'] > a['min_N'],
        axial=0. <= b['drift_mm'] < 2.90,
        winding=.11 < b['min_N'] and b['p01_N'] > .12 and b['max_N'] <= .85 and b['std_N'] < .130,
        intact=pair['precut']['nonpositive_steps'] == 0 and pair['precut']['min_N'] > 0.)
    for label, source in (('native', '_mean'), ('common', '_common')):
        for metric in ('rms', 'mean_abs'):
            limit = JERK_LIMIT * pair['before' + source][metric]
            tests[label + '_' + metric] = 0. <= pair['after' + source][metric] <= limit
    return tests


def compare(key):
    if key == BASE:
        raise ValueError('need a new paired trial')
    baseline = verify_canopy(BASE)
    current = verify_canopy(key)
    result = dict(case=key, baseline=BASE, config=current['config'], window_s=list(WINDOW),
                  fourth_max_ratio=JERK_LIMIT, passed=True, pairs=[])
    for i, suffix in enumerate(('', 'Half')):
        hz = (2000, 4000)[i]
        pair = dict(dt_ms=1000 / hz)
        for role, case, doc in (('before', BASE, baseline), ('after', key, current)):
            src = doc['pairs'][i]
            if src['dt_ms'] != pair['dt_ms'] or not all(src['gates'].values()):
                raise ValueError('incomplete prior review')
            for ext in ('', '_native', '_fourth', '_load', '_left_mm', '_right_mm',
                        '_mean', '_common', '_solver_gap_mm'):
                pair[role + ext] = src['after' + ext]
            name = case + suffix
            with np.load(ROOT / (case + '_poise.npz')) as archive:
                low = winding_floor(archive[name + '_force'], hz)
            if (any(low[k] != v for k, v in pair[role + '_load'].items())
                    or low['min_N'] != pair[role]['min_N']):
                raise ValueError('inconsistent winding trace')
            pair[role + '_floor'] = low
        pair['solver_gap_mm'] = pair['after_solver_gap_mm']
        pair['precut'] = current['pairs'][i]['precut']
        pair['gates'] = goals(pair)
        result['passed'] &= all(pair['gates'].values())
        result['pairs'].append(pair)
        print(key + suffix, 'failed', [k for k, v in pair['gates'].items() if not v])
    return result


def verify(key):
    report = compare(key)
    if not report['passed'] or read(key + '_fir') != report:
        raise ValueError('paired comparison failed or changed')
    return report


def certify(key):
    from canopy_evidence import certify as certify_task
    from fir_archive import validate_trials
    certify_task(key)
    report = compare(key)
    if not report['passed']:
        raise ValueError('thumb clearance, grip, tension or transfer jerk')
    validate_trials(key, report)
    (ROOT / (key + '_fir.json')).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return verify(key)


if __name__ == '__main__':
    verify(sys.argv[1])
