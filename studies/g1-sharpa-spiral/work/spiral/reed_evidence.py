"""Compare the full left-hand motion, both gap clocks and pre-cut load with covc2."""
import sys

import cove_evidence as prior
from cove_evidence import HZ, ROOT, WINDOW, WINDOWS, read, require, stored

BASE = 'covc2'


def goals(row):
    tests = prior.common_goals(row)
    tests['full_rms_drop'] = 0. < row['after']['left_stats']['full'] < row['before']['left_stats']['full']
    # Preserve the bayf4 thresholds checked by cove on the actual solver samples.
    cut = row['after_precut']['min_N']
    if row['dt_ms'] == .25:
        tests['fine_cut_retained'] = cut > row['hold_limits']['bayf4_cut_N'] > 0.
    else:
        tests['coarse_peak_retained'] = 0. < row['after_native']['peak'] < row['hold_limits']['bayf4_peak']
        tests['coarse_cut_gain'] = cut > row['before_precut']['min_N']
    return tests


def previous(key, *, certify_raw=False):
    """Share one ancestor traversal, including raw verification of covc2 at certification."""
    require(key != BASE, 'need a new paired trial')
    ancestor, current, baseline = prior.previous(key, certify_raw=certify_raw, references=(BASE,))
    old = prior.comparison(BASE, ancestor, baseline)
    new = prior.comparison(key, ancestor, current)
    return stored(BASE + '_cove', old, False), stored(key + '_cove', new, certify_raw)


def comparison(key, base, new):
    def limits(old):
        return dict(old['hold_limits'], bayf4_peak=old['before_native']['peak'],
                    bayf4_cut_N=old['before_precut']['min_N'])

    require(base['hold_limit_case'] == new['hold_limit_case'] == prior.prior.BASE
            and base['before_unload_sha256'] == new['before_unload_sha256']
            and all(a['hold_limits'] == b['hold_limits']
                    for a, b in zip(base['pairs'], new['pairs'], strict=True)),
            'different ashu2 or bayf4 references')
    return prior.paired(key, base, new, baseline=BASE, ancestor=prior.BASE,
                        prior_goals=prior.goals, limits=limits, score=goals, stage='reed')


def certify(key):
    return stored(key + '_reed', comparison(key, *previous(key, certify_raw=True)), True)


def verify(key):
    return stored(key + '_reed', comparison(key, *previous(key)), False)


if __name__ == '__main__':
    verify(sys.argv[1])
