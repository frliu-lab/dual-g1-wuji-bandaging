"""Require a smaller fourth-handoff spike on both native clocks than both prior runs."""
import sys

import cove_evidence as cove
import reed_evidence as prior
from reed_evidence import HZ, ROOT, WINDOW, WINDOWS, read, require, stored

BASE = 'rdfl4'


def goals(row):
    # Use the absolute floors and ceilings in force on the preceding release.
    # common_goals compares both clearance clocks directly with the new baseline.
    tests = cove.common_goals(row)
    limits = row['hold_limits']
    peak = row['after_native']['peak']
    cut = row['after_precut']['min_N']
    tests.update(
        fourth_peak_drop=0. < peak < row['before_native']['peak'],
        fourth_below_covc2=0. < peak < limits['covc2_peak'],
        full_below_covc2=0. < row['after']['left_stats']['full'] < limits['covc2_full_rms'],
        cut_floor_covc2=(cut >= limits['covc2_cut_N'] > 0. if row['dt_ms'] == .25
                         else cut > limits['covc2_cut_N'] > 0.),
    )
    return tests


def previous(key, *, certify_raw=False, references=()):
    """Rebuild both historical branches once. Never write into a reference trial."""
    require(key not in (BASE, prior.BASE), 'need a new paired trial')
    references = tuple(references)
    bay, current, cov, reed, *others = cove.previous(
        key, certify_raw=certify_raw, references=(prior.BASE, BASE, *references))

    def rebuild(name, source):
        report = cove.comparison(name, bay, source)
        return stored(name + '_cove', report, certify_raw and name == key)

    ancestor = rebuild(prior.BASE, cov)

    def replay(name, source):
        report = prior.comparison(name, ancestor, rebuild(name, source))
        return stored(name + '_reed', report, certify_raw and name == key)

    return tuple(replay(name, source) for name, source in zip(
        (BASE, key, *references), (reed, current, *others), strict=True))


def comparison(key, base, new):
    def limits(old):
        return dict(old['hold_limits'], covc2_peak=old['before_native']['peak'],
                    covc2_full_rms=old['before']['left_stats']['full'],
                    covc2_cut_N=old['before_precut']['min_N'])

    require(base['hold_limit_case'] == new['hold_limit_case'] == cove.prior.BASE
            and base['before_unload_sha256'] == new['before_unload_sha256']
            and all(a['hold_limits'] == b['hold_limits']
                    for a, b in zip(base['pairs'], new['pairs'], strict=True)),
            'different historical handoff or cut limits')
    report = cove.paired(key, base, new, baseline=BASE, ancestor=prior.BASE,
                         prior_goals=prior.goals, limits=limits, score=goals, stage='fern')
    report['retained_case'] = prior.BASE
    return report


def certify(key):
    return stored(key + '_fern', comparison(key, *previous(key, certify_raw=True)), True)


def verify(key):
    return stored(key + '_fern', comparison(key, *previous(key)), False)


if __name__ == '__main__':
    verify(sys.argv[1])
