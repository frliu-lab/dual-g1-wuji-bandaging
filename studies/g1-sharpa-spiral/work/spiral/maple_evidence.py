"""Compare native fourth-touch impulses, right index slip and thumb clearance."""
import math
import sys

import numpy as np

import cove_evidence as cove
import larch_evidence as prior
from iris_motion import onset
from larch_evidence import HZ, ROOT, WINDOW, WINDOWS, read, require, stored

BASE = 'lrck2'
REFERENCES = (BASE, *prior.REFERENCES)


def goals(row):
    """Keep the irsf7 left index limits and compare the new targets with lrck2."""
    tests = prior.goals(row)
    hz = int(1000 / row['dt_ms'])
    for role in ('before', 'after'):
        event, = row[role+'_touchdown']['events']
        obs = row[role+'_index_onset']
        require(obs['hz'] == hz and obs['first_N'] == event['first_N']
                and obs['start_s'] == event['start_s'], 'different native contact or clock')
        for ms in (10, 20):
            require(obs[f'samples_{ms}ms'] == hz*ms//1000, 'incorrect impulse window')
        require(0. < obs['impulse_10ms_mNs'] < obs['impulse_20ms_mNs'] < math.inf,
                'invalid native impulse')
    if hz == 4000:
        # Larch compares the first force and loaded slip with irsf7. Preserve
        # those absolute limits even though this row now shows lrck2 as before.
        limits = row['hold_limits']
        tests['fine_first_drop'] = 0. < row['after_index_onset']['first_N'] < limits['irsf7_first_N']
        tests['fine_left_index_drop'] = 0. <= row['after']['path_mm'][4] < limits['irsf7_left_mm']
        tests['fine_right_index_drop'] = 0. <= row['after']['path_mm'][1] < row['before']['path_mm'][1]
        for ms in (10, 20):
            field = f'impulse_{ms}ms_mNs'
            tests[f'fine_impulse_{ms}ms_drop'] = (
                row['after_index_onset'][field] < row['before_index_onset'][field])
    return tests


def previous(key, *, certify_raw=False, references=()):
    """Reconstruct both prior comparisons without writing historical reports."""
    references = tuple(references)
    require(key not in (*REFERENCES, *references), 'need a new paired trial')
    ancestor, current, baseline, *others = prior.previous(
        key, certify_raw=certify_raw, references=(BASE, *references))

    def replay(name, source):
        report = prior.comparison(name, ancestor, source)
        return stored(name + '_larch', report, certify_raw and name == key)

    return tuple(replay(name, source) for name, source in zip(
        (BASE, key, *references), (baseline, current, *others), strict=True))


def native_onset(case, hz, summary):
    """Integrate the 40 and 80 native force samples at 4 kHz, and 20 and 40 at 2 kHz."""
    require(hz in HZ, 'native frequency')
    name = case + ('Half' if hz == 4000 else '')
    with np.load(ROOT/(case+'_glide.npz'), allow_pickle=False) as data:
        trace = data[name+'_release']
        np.testing.assert_allclose(trace[::hz//500, 1], data[name+'_normal'][:, 4],
                                   atol=1.e-10, rtol=0.)
    return onset(trace, hz, summary)


def comparison(key, base, new):
    def limits(old):
        touchdown, = old['before_touchdown']['events']
        return dict(old['hold_limits'], irsf7_first_N=touchdown['first_N'],
                    irsf7_left_mm=old['before']['path_mm'][4])

    def score(row):
        hz = int(1000 / row['dt_ms'])
        for role, case in (('before', BASE), ('after', key)):
            row[role+'_index_onset'] = native_onset(case, hz, row[role+'_touchdown'])
        return goals(row)

    ancestry = dict(hold_limit_case=cove.prior.BASE,
                    retained_case=prior.prior.prior.prior.BASE,
                    force_limit_case=prior.prior.prior.BASE, impact_limit_case=prior.prior.BASE)
    require(all(base[k] == new[k] == v for k, v in ancestry.items())
            and base['before_unload_sha256'] == new['before_unload_sha256']
            and all(a['hold_limits'] == b['hold_limits']
                    for a, b in zip(base['pairs'], new['pairs'], strict=True)),
            'different historical handoff or cut limits')
    report = cove.paired(key, base, new, baseline=BASE, ancestor=prior.BASE,
                         prior_goals=prior.goals, limits=limits, score=score, stage='maple')
    report.update(ancestry, left_index_limit_case=prior.BASE)
    return report


def certify(key):
    return stored(key + '_maple', comparison(key, *previous(key, certify_raw=True)), True)


def verify(key):
    return stored(key + '_maple', comparison(key, *previous(key)), False)


if __name__ == '__main__':
    verify(sys.argv[1])
