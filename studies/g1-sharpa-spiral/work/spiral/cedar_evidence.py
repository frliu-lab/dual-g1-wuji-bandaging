"""Compare native coarse touchdown impulses and fine left index slip with mpm2."""
import sys

import cove_evidence as cove
import maple_evidence as prior
from maple_evidence import HZ, ROOT, WINDOW, WINDOWS, read, require, stored

BASE = 'mpm2'
REFERENCES = (BASE, *prior.REFERENCES)


def goals(row):
    """Retain the Maple ceilings against lrck2 on both native grids."""
    tests = prior.goals(row)
    limits = row['hold_limits']
    tests['solver_gap'] = row['after_solver_gap_mm'] > limits['lrck2_solver_gap_mm'] > 0.
    tests['common_gap'] = row['after']['gap_mm'] > limits['lrck2_gap_mm'] > 0.
    if row['dt_ms'] == .50:
        tests['coarse_first_hold'] = 0. < row['after_index_onset']['first_N'] <= limits['lrck2_first_N']
        for ms in (10, 20):
            field = f'impulse_{ms}ms_mNs'
            tests[f'coarse_impulse_{ms}ms_drop'] = (
                row['after_index_onset'][field] < row['before_index_onset'][field])
    else:
        tests['fine_right_index_drop'] = 0. <= row['after']['path_mm'][1] < limits['lrck2_right_mm']
        for ms in (10, 20):
            field = f'impulse_{ms}ms_mNs'
            tests[f'fine_impulse_{ms}ms_drop'] = row['after_index_onset'][field] < limits['lrck2_'+field]
        tests['fine_left_total_below_mpm2'] = 0. <= row['after']['path_mm'][4] < row['before']['path_mm'][4]
    return tests


def previous(key, *, certify_raw=False, references=()):
    """Rebuild Maple on the same lrck2 reference, writing only the new trial."""
    references = tuple(references)
    require(key not in (*REFERENCES, *references), 'need a new paired trial')
    ancestor, current, baseline, *others = prior.previous(
        key, certify_raw=certify_raw, references=(BASE, *references))

    def replay(name, source):
        report = prior.comparison(name, ancestor, source)
        return stored(name + '_maple', report, certify_raw and name == key)

    return tuple(replay(name, source) for name, source in zip(
        (BASE, key, *references), (baseline, current, *others), strict=True))


def comparison(key, base, new):
    def limits(old):
        onset = old['before_index_onset']
        return dict(old['hold_limits'], lrck2_solver_gap_mm=old['before_solver_gap_mm'],
                    lrck2_gap_mm=old['before']['gap_mm'], lrck2_first_N=onset['first_N'],
                    lrck2_right_mm=old['before']['path_mm'][1],
                    lrck2_impulse_10ms_mNs=onset['impulse_10ms_mNs'],
                    lrck2_impulse_20ms_mNs=onset['impulse_20ms_mNs'])

    ancestry = dict(hold_limit_case=cove.prior.BASE, retained_case='covc2',
                    force_limit_case='rdfl4', impact_limit_case='fnqg1',
                    left_index_limit_case=prior.prior.BASE)
    require(all(base[k] == new[k] == v for k, v in ancestry.items())
            and base['before_unload_sha256'] == new['before_unload_sha256']
            and all(a['hold_limits'] == b['hold_limits']
                    for a, b in zip(base['pairs'], new['pairs'], strict=True)),
            'different historical handoff or cut limits')
    report = cove.paired(key, base, new, baseline=BASE, ancestor=prior.BASE,
                         prior_goals=prior.goals, limits=limits, score=goals, stage='cedar')
    report.update(ancestry, maple_limit_case=prior.BASE)
    return report


def certify(key):
    return stored(key + '_cedar', comparison(key, *previous(key, certify_raw=True)), True)


def verify(key):
    return stored(key + '_cedar', comparison(key, *previous(key)), False)


if __name__ == '__main__':
    verify(sys.argv[1])
