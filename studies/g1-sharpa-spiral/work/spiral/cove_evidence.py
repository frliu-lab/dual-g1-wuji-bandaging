"""Matched comparisons of native handoff shock, thumb clearance and signed reel tension."""
import math
import sys

import bay_evidence as prior
from bay_evidence import HZ, ROOT, WINDOW, WINDOWS, fine_peak_change, read, require, stored

BASE = 'bayf4'


def common_goals(row):
    """Retain the full-motion and fine-step ceilings used to select bayf4.

    New improvement targets use the immediately preceding run on their own
    integration grids. Do not compare 2 kHz peaks to 4 kHz peaks or require
    every secondary metric to improve at every iteration.
    """
    limits = row['hold_limits']
    # The earlier left_full and fine catch4 gates use ashu2 as their ceiling.
    # Use the tighter bayf4 clearance targets on *both* grids.
    reference = dict(row, before=dict(row['before'], left_stats=dict(full=limits['full_rms'])),
                     before_native=dict(peak=limits['native_peak']))
    tests = prior.goals(reference)
    tests['signed_cut'] = all(
        cut['hz'] == 1000 / row['dt_ms'] and cut['nonpositive_steps'] == 0
        and 0. < cut['min_N'] <= cut['common_min_N'] < math.inf
        for cut in (row['before_precut'], row['after_precut']))
    return tests


def goals(row):
    tests = common_goals(row)
    if row['dt_ms'] == .25:
        tests['fine_cut_gain'] = row['after_precut']['min_N'] > row['before_precut']['min_N']
    else:
        tests['coarse_peak_drop'] = 0. < row['after_native']['peak'] < row['before_native']['peak']
    return tests


def previous(key, *, certify_raw=False, references=()):
    """Replay the bay reports against the same independently checked ashu2."""
    require(key != BASE, 'need a new paired trial')
    references = tuple(references)
    ancestor, current, baseline, *others = prior.previous(
        key, certify_raw=certify_raw, references=(BASE, *references))

    # Extra historical trials are also checked against raw logs at certification.
    # Only the new trial may write evidence.
    def replay(name, source):
        report = prior.comparison(name, ancestor, source, raw=certify_raw)
        return stored(name + '_bay', report, certify_raw and name == key)
    return tuple(replay(name, source) for name, source in zip(
        (BASE, key, *references), (baseline, current, *others), strict=True))


def paired(key, base, new, *, baseline, ancestor, prior_goals, limits, score, stage):
    """Join two reports sharing a historical reference. Keep clock grids separate."""
    require(key not in (baseline, ancestor), 'need a new paired trial')
    for name, source in ((baseline, base), (key, new)):
        require(source['case'] == name and source['baseline'] == ancestor
                and source['passed'] is True and tuple(source['window_s']) == WINDOW
                and source['release_windows_s'] == list(map(list, WINDOWS))
                and source['full_rms_hz'] == 500 and source['release_limit_case'] == prior.prior.BASE,
                'prior release identity or clocks')
    result = dict(case=key, baseline=baseline, config=new['config'], passed=True,
                  window_s=list(WINDOW), release_windows_s=list(map(list, WINDOWS)),
                  full_rms_hz=500, release_limit_case=base['release_limit_case'],
                  hold_limit_case=prior.BASE, before_unload_sha256=base['unload_sha256'],
                  unload_sha256=new['unload_sha256'], pairs=[])
    for hz, old, current in zip(HZ, base['pairs'], new['pairs'], strict=True):
        require(old['release_limits'] == current['release_limits']
                and all(old[k] == current[k] for k in old
                        if k == 'before' or k.startswith('before_')), 'different historical references')
        row = dict(dt_ms=1000/hz, release_limits=old['release_limits'], hold_limits=limits(old))
        for role, entry in (('before', old), ('after', current)):
            require(entry['dt_ms'] == 1000/hz and entry['gates'] == prior_goals(entry)
                    and all(entry['gates'].values()), 'previous gates or clock')
            for field, value in entry.items():
                if field == 'after' or field.startswith('after_'):
                    row[role + field[5:]] = value
        row['precut'] = row['after_precut']
        row['solver_gap_mm'] = row['after_solver_gap_mm']
        row['gates'] = score(row)
        result['passed'] &= all(row['gates'].values())
        result['pairs'].append(row)
        print(key, row['dt_ms'], stage, 'failed', [k for k, ok in row['gates'].items() if not ok])
    coarse = result['pairs'][0]
    result['coarse_peak_change_pct'] = 100. * (coarse['after_native']['peak']
                                               / coarse['before_native']['peak'] - 1.)
    result['fine_peak_change_pct'] = fine_peak_change(result)
    return result


def comparison(key, base, new):
    def limits(old):
        return dict(full_rms=old['before']['left_stats']['full'],
                    native_peak=old['before_native']['peak'])
    return paired(key, base, new, baseline=BASE, ancestor=prior.BASE, prior_goals=prior.goals,
                  limits=limits, score=goals, stage='cove')


def certify(key):
    return stored(key + '_cove', comparison(key, *previous(key, certify_raw=True)), True)


def verify(key):
    return stored(key + '_cove', comparison(key, *previous(key)), False)


if __name__ == '__main__':
    verify(sys.argv[1])
