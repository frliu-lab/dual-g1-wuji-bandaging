"""Compare first index load and peak left-hand jerk with cdi0 at 2 kHz."""
import math
import sys

import cedar_evidence as prior
import cove_evidence as cove
from cedar_evidence import HZ, ROOT, WINDOW, WINDOWS, read, require, stored

BASE = 'cdi0'
REFERENCES = (BASE, *prior.REFERENCES)


def goals(row):
    """Retain both Cedar impulse ceilings and the fine-grid slip ceiling."""
    tests = prior.goals(row)
    limits = row['hold_limits']
    if row['dt_ms'] == .50:
        before, after = (row[role + '_index_onset'] for role in ('before', 'after'))
        tests['coarse_first_drop'] = 0. < after['first_N'] < before['first_N'] < math.inf
        tests['coarse_peak_drop'] = (0. < row['after_native']['peak']
                                     < row['before_native']['peak'] < math.inf)
        # The displayed before values now belong to cdi0. Cedar's historical
        # thresholds still come from the verified mpm2 side of its comparison.
        for ms in (10, 20):
            field = f'impulse_{ms}ms_mNs'
            tests[f'coarse_impulse_{ms}ms_drop'] = after[field] < limits['mpm2_' + field]
    else:
        tests['fine_left_total_below_mpm2'] = 0. <= row['after']['path_mm'][4] < limits['mpm2_left_mm']
    return tests


def previous(key, *, certify_raw=False, references=()):
    """Build the corresponding Cedar comparisons against one checked mpm2."""
    references = tuple(references)
    require(key not in (*REFERENCES, *references), 'need a new paired trial')
    ancestor, current, baseline, *others = prior.previous(
        key, certify_raw=certify_raw, references=(BASE, *references))

    def replay(name, source):
        report = prior.comparison(name, ancestor, source)
        return stored(name + '_cedar', report, certify_raw and name == key)

    return tuple(replay(name, source) for name, source in zip(
        (BASE, key, *references), (baseline, current, *others), strict=True))


def comparison(key, base, new):
    def limits(old):
        onset = old['before_index_onset']
        return dict(old['hold_limits'], mpm2_left_mm=old['before']['path_mm'][4],
                    mpm2_impulse_10ms_mNs=onset['impulse_10ms_mNs'],
                    mpm2_impulse_20ms_mNs=onset['impulse_20ms_mNs'])

    ancestry = dict(hold_limit_case=cove.prior.BASE, retained_case='covc2',
                    force_limit_case='rdfl4', impact_limit_case='fnqg1',
                    left_index_limit_case='irsf7', maple_limit_case=prior.prior.BASE)
    require(all(base[k] == new[k] == v for k, v in ancestry.items())
            and base['before_unload_sha256'] == new['before_unload_sha256']
            and all(a['hold_limits'] == b['hold_limits']
                    for a, b in zip(base['pairs'], new['pairs'], strict=True)),
            'different historical handoff or cut limits')
    report = cove.paired(key, base, new, baseline=BASE, ancestor=prior.BASE,
                         prior_goals=prior.goals, limits=limits, score=goals, stage='willow')
    report.update(ancestry, cedar_limit_case=prior.BASE)
    return report


def certify(key):
    return stored(key + '_willow', comparison(key, *previous(key, certify_raw=True)), True)


def verify(key):
    return stored(key + '_willow', comparison(key, *previous(key)), False)


if __name__ == '__main__':
    verify(sys.argv[1])
