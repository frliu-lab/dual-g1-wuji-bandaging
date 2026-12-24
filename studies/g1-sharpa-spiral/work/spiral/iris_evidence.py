"""Check fourth-transfer left index touchdown and whole-run thumb clearance."""
import sys

import cove_evidence as cove
import fern_evidence as prior
from fern_evidence import HZ, ROOT, WINDOW, WINDOWS, read, require, stored

BASE = 'fnqg1'


def goals(row):
    tests = prior.goals(row)
    # Preserve the peak reduction on both native clocks. The new first
    # force target also has to hold against the earlier 2 kHz trial.
    limits = row['hold_limits']
    tests['fourth_below_rdfl4'] = 0. < row['after_native']['peak'] < limits['rdfl4_peak']
    if row['dt_ms'] == .50:
        new, = row['after_touchdown']['events']
        old, = row['before_touchdown']['events']
        tests['coarse_first_drop'] = 0. < new['first_N'] < old['first_N']
        tests['coarse_first_below_rdfl4'] = 0. < new['first_N'] < limits['rdfl4_first_N']
    return tests


def previous(key, *, certify_raw=False, references=()):
    """Rebuild the historical comparisons without writing any reference files."""
    require(key not in (BASE, prior.BASE, prior.prior.BASE), 'need a new paired trial')
    references = tuple(references)
    ancestor, current, baseline, *others = prior.previous(
        key, certify_raw=certify_raw, references=(BASE, *references))

    def replay(name, source):
        report = prior.comparison(name, ancestor, source)
        return stored(name + '_fern', report, certify_raw and name == key)

    return tuple(replay(name, source) for name, source in zip(
        (BASE, key, *references), (baseline, current, *others), strict=True))


def comparison(key, base, new):
    def limits(old):
        touchdown, = old['before_touchdown']['events']
        return dict(old['hold_limits'], rdfl4_peak=old['before_native']['peak'],
                    rdfl4_first_N=touchdown['first_N'])

    require(base['hold_limit_case'] == new['hold_limit_case'] == cove.prior.BASE
            and base['retained_case'] == new['retained_case'] == prior.prior.BASE
            and base['before_unload_sha256'] == new['before_unload_sha256']
            and all(a['hold_limits'] == b['hold_limits']
                    for a, b in zip(base['pairs'], new['pairs'], strict=True)),
            'different historical handoff or cut limits')
    report = cove.paired(key, base, new, baseline=BASE, ancestor=prior.BASE,
                         prior_goals=prior.goals, limits=limits, score=goals, stage='iris')
    report['retained_case'] = prior.prior.BASE
    report['force_limit_case'] = prior.BASE
    return report


def certify(key):
    return stored(key + '_iris', comparison(key, *previous(key, certify_raw=True)), True)


def verify(key):
    return stored(key + '_iris', comparison(key, *previous(key)), False)


if __name__ == '__main__':
    verify(sys.argv[1])
