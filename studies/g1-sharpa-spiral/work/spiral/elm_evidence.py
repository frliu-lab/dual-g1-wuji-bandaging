"""Verify both complete left-hand trajectories and native tension and clearance."""
import json
import sys

import numpy as np
import dawn_evidence as prior
from dawn_evidence import HZ, ROOT, WINDOW, read, require, fine_peak_change

BASE = 'oakk1'
RELEASES = ((6.40, 6.60), (10.40, 10.60))


def profile(q):
    """RMS over the 22 left finger joints. Bin by difference center, not video frames."""
    require(q.shape == (16001, 22) and np.isfinite(q).all(), 'whole left hand required')
    jerk = np.diff(q, n=3, axis=0) * 500.**3
    center = (np.arange(len(jerk)) + 1.5) / 500
    power = np.mean(jerk**2, axis=1)
    require(0 < power.sum() < np.inf, 'degenerate joint record')
    segments = np.split(power, np.searchsorted(center, np.arange(.5, 32., .5)))
    release = [(center >= t0) & (center < t1) for t0, t1 in RELEASES]
    return dict(full=float(np.sqrt(power.mean())), samples=len(power),
                bins=[float(np.sqrt(x.mean())) for x in segments],
                counts=list(map(len, segments)),
                release_rms=[float(np.sqrt(power[i].mean())) for i in release],
                release_energy_share=float(power[release[0] | release[1]].sum()/power.sum()))


def goals(row):
    old, new = row['before'], row['after']
    dt = row['dt_ms']
    require(dt in (.50, .25), 'step')
    cut = row['after_precut']
    # Both peak limits stay below the results before the oakk1 improvement.
    return dict(full_rms=0. < new['left_stats']['full'] < old['left_stats']['full'],
                native_gap=row['after_solver_gap_mm'] > row['before_solver_gap_mm'] > 0.,
                sampled_gap=new['gap_mm'] > old['gap_mm'] > 0.,
                cut=cut['hz'] == 1000 / dt and cut['nonpositive_steps'] == 0 and
                    cut['min_N'] > (row['before_precut']['min_N'] if dt == .50 else .0341834),
                winding=new['min_N'] > (.120 if dt == .50 else .118),
                fourth=0. < row['after_native']['peak'] < (18000 if dt == .50 else 26000),
                fourth_slip=0. <= row['after_middle']['path_mm'] <= .01,
                slip=0. <= new['path_mm'][1] < 4.10 and 0. <= new['path_mm'][4] < .10,
                axial=0. <= new['drift_mm'] < 2.90,
                support=row['after_support']['unsupported'] == 0)


def comparison(key, old, new):
    require(key != BASE, 'different trials required')
    result = dict(case=key, baseline=BASE, config=new['config'], passed=True,
                  full_rms_hz=500, bin_s=.5, release_windows_s=list(map(list, RELEASES)),
                  window_s=list(WINDOW), pairs=[])
    for hz, suffix, i in zip(HZ, ('', 'Half'), range(2), strict=True):
        row = dict(dt_ms=1000/hz)
        for role, case, src in (('before', BASE, old), ('after', key, new)):
            require(src['case'] == case and src['baseline'] == prior.BASE and src['passed']
                    and len(src['pairs']) == 2, 'earlier full release')
            entry = src['pairs'][i]
            require(entry['dt_ms'] == 1000/hz and entry['gates'] == prior.goals(entry)
                    and all(entry['gates'].values()), 'earlier release gates')
            for k, value in entry.items():
                if k == 'after' or k.startswith('after_'):
                    row[role + k[5:]] = value
            with np.load(ROOT/(case+'_left'+suffix+'.npz')) as data:
                summary = profile(data[case+suffix])
            np.testing.assert_allclose(summary['full'], row[role]['left_stats']['full'],
                                       rtol=1.e-10, atol=0.)
            row[role+'_profile'] = summary
        row['precut'] = row['after_precut']
        row['solver_gap_mm'] = row['after_solver_gap_mm']
        row['gates'] = goals(row)
        result['passed'] &= all(row['gates'].values())
        result['pairs'].append(row)
        print(key+suffix, 'elm failed', [k for k,v in row['gates'].items() if not v])
    result['fine_peak_change_pct'] = fine_peak_change(result)
    return result


def verify(key):
    result = comparison(key, prior.verify(BASE), prior.verify(key))
    require(result['passed'] and read(key+'_elm') == result, 'invalid elm release')
    return result


def certify(key):
    require(key != BASE, 'cannot replace baseline')
    result = comparison(key, prior.verify(BASE), prior.certify(key))
    require(result['passed'], 'elm comparison failed')
    (ROOT/(key+'_elm.json')).write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    require(read(key+'_elm') == result, 'archive')
    return result


if __name__ == '__main__':
    verify(sys.argv[1])
