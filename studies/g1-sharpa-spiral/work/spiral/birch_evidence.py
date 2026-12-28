"""Require lower 32 s left-hand RMS and fourth handoff peak than wlc3."""
import math
import sys

import cove_evidence as cove
import willow_evidence as prior
from willow_evidence import HZ, ROOT, WINDOW, WINDOWS, read, require, stored

BASE = 'wlc3'
REFERENCES = (BASE, *prior.REFERENCES)


def goals(row):
    """Preserve the cdi0 touchdown limits independently of the new reference."""
    tests = prior.goals(row)
    if row['dt_ms'] == .50:
        limits = row['hold_limits']
        tests['coarse_first_drop'] = (0. < row['after_index_onset']['first_N']
                                      < limits['cdi0_first_N'] < math.inf)
        tests['coarse_peak_below_cdi0'] = (0. < row['after_native']['peak']
                                          < limits['cdi0_peak'] < math.inf)
        # prior.goals already applies coarse_peak_drop against the displayed
        # before side, which is now wlc3. RMS is a separate 500 Hz measure.
        tests['coarse_full_rms_drop'] = (0. < row['after']['left_stats']['full']
                                        < row['before']['left_stats']['full'] < math.inf)
    return tests


def previous(key, *, certify_raw=False, references=()):
    """Reconstruct both Willow comparisons with one checked cdi0 archive."""
    references = tuple(references)
    require(key not in (*REFERENCES, *references), 'need a new paired trial')
    ancestor, current, baseline, *others = prior.previous(
        key, certify_raw=certify_raw, references=(BASE, *references))

    def replay(name, source):
        report = prior.comparison(name, ancestor, source)
        return stored(name + '_willow', report, certify_raw and name == key)

    return tuple(replay(name, source) for name, source in zip(
        (BASE, key, *references), (baseline, current, *others), strict=True))


def comparison(key, base, new):
    def limits(old):
        return dict(old['hold_limits'], cdi0_first_N=old['before_index_onset']['first_N'],
                    cdi0_peak=old['before_native']['peak'])

    ancestry = dict(hold_limit_case=cove.prior.BASE, retained_case='covc2',
                    force_limit_case='rdfl4', impact_limit_case='fnqg1',
                    left_index_limit_case='irsf7', maple_limit_case='lrck2',
                    cedar_limit_case=prior.prior.BASE)
    require(all(base[k] == new[k] == v for k, v in ancestry.items())
            and base['before_unload_sha256'] == new['before_unload_sha256']
            and all(a['hold_limits'] == b['hold_limits']
                    for a, b in zip(base['pairs'], new['pairs'], strict=True)),
            'different historical handoff or cut limits')
    report = cove.paired(key, base, new, baseline=BASE, ancestor=prior.BASE,
                         prior_goals=prior.goals, limits=limits, score=goals, stage='birch')
    coarse = report['pairs'][0]
    change = coarse['after']['left_stats']['full'] / coarse['before']['left_stats']['full']
    report.update(ancestry, willow_limit_case=prior.BASE, coarse_full_rms_change_pct=100. * (change - 1.))
    return report


def certify(key):
    return stored(key + '_birch', comparison(key, *previous(key, certify_raw=True)), True)


def verify(key):
    return stored(key + '_birch', comparison(key, *previous(key)), False)


if __name__ == '__main__':
    verify(sys.argv[1])
