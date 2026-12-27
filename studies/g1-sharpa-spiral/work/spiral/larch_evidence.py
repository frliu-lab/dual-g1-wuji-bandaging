"""Require lower left index slip and touchdown force on the 4 kHz solver grid."""
import sys

import cove_evidence as cove
import iris_evidence as prior
from iris_evidence import HZ, ROOT, WINDOW, WINDOWS, read, require, stored

BASE = 'irsf7'
REFERENCES = (BASE, prior.BASE, prior.prior.BASE, prior.prior.prior.BASE,
              cove.BASE, cove.prior.BASE, cove.prior.prior.BASE)


def goals(row):
    """Keep the historical impact ceilings while comparing clearance with irsf7."""
    tests = cove.common_goals(row)
    limits = row['hold_limits']
    peak = row['after_native']['peak']
    cut = row['after_precut']['min_N']
    old, = row['before_touchdown']['events']
    new, = row['after_touchdown']['events']
    fine = row['dt_ms'] == .25
    require(row['dt_ms'] in (.50, .25), 'invalid solver rate')
    tests.update(
        fourth_below_covc2=0. < peak < limits['covc2_peak'],
        fourth_below_rdfl4=0. < peak < limits['rdfl4_peak'],
        fourth_below_fnqg1=0. < peak < limits['fnqg1_peak'],
        full_below_covc2=0. < row['after']['left_stats']['full'] < limits['covc2_full_rms'],
        cut_floor_covc2=(cut >= limits['covc2_cut_N'] > 0. if fine
                         else cut > limits['covc2_cut_N'] > 0.),
    )
    if fine:
        tests['fine_first_drop'] = 0. < new['first_N'] < old['first_N']
        tests['fine_left_index_drop'] = 0. <= row['after']['path_mm'][4] < row['before']['path_mm'][4]
    else:
        tests['coarse_first_below_rdfl4'] = 0. < new['first_N'] < limits['rdfl4_first_N']
        tests['coarse_first_below_fnqg1'] = 0. < new['first_N'] < limits['fnqg1_first_N']
        tests['coarse_first_hold'] = 0. < new['first_N'] <= old['first_N']
    return tests


def previous(key, *, certify_raw=False, references=()):
    """Read the archived irsf7 comparison and rebuild it from the same inputs."""
    references = tuple(references)
    require(key not in (*REFERENCES, *references), 'need a new paired trial')
    ancestor, current, baseline, *others = prior.previous(
        key, certify_raw=certify_raw, references=(BASE, *references))

    def replay(name, source):
        report = prior.comparison(name, ancestor, source)
        return stored(name + '_iris', report, certify_raw and name == key)

    return tuple(replay(name, source) for name, source in zip(
        (BASE, key, *references), (baseline, current, *others), strict=True))


def comparison(key, base, new):
    def limits(old):
        touchdown, = old['before_touchdown']['events']
        return dict(old['hold_limits'], fnqg1_peak=old['before_native']['peak'],
                    fnqg1_first_N=touchdown['first_N'])

    require(base['hold_limit_case'] == new['hold_limit_case'] == cove.prior.BASE
            and base['retained_case'] == new['retained_case'] == prior.prior.prior.BASE
            and base['force_limit_case'] == new['force_limit_case'] == prior.prior.BASE
            and base['before_unload_sha256'] == new['before_unload_sha256']
            and all(a['hold_limits'] == b['hold_limits']
                    for a, b in zip(base['pairs'], new['pairs'], strict=True)),
            'different historical handoff or cut limits')
    report = cove.paired(key, base, new, baseline=BASE, ancestor=prior.BASE,
                         prior_goals=prior.goals, limits=limits, score=goals, stage='larch')
    report['retained_case'] = base['retained_case']
    report['force_limit_case'] = base['force_limit_case']
    report['impact_limit_case'] = prior.BASE
    return report


def certify(key):
    return stored(key + '_larch', comparison(key, *previous(key, certify_raw=True)), True)


def verify(key):
    return stored(key + '_larch', comparison(key, *previous(key)), False)


if __name__ == '__main__':
    verify(sys.argv[1])
