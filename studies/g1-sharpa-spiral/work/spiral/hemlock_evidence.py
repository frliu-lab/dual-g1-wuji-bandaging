"""Fourth transfer, measured before resampling, with matched two-rate controls."""
import json
import sys
import numpy as np

from fir_evidence import ROOT, WINDOW, read, verify as verify_fir
from fir_archive import require, validate_trials

BASE = 'stonefir1'
FINE_RMS_LIMIT = 1.05


def contact_events(trace, hz):
    """Count left index contacts. The force and signed gap use N and mm."""
    require(hz in (2000, 4000) and trace.shape == (round(7.96*hz),6)
            and np.isfinite(trace).all(), 'incomplete contact trace')
    a, b = (round((t-5.6)*hz) for t in WINDOW)
    active = trace[:,1] > 0.
    require(not active[a-1] and active[b-1] and np.all(trace[:,1]>=0.), 'handoff contact endpoints')
    # Preserve single-step contacts, even when invisible at 500 Hz.
    edges = np.flatnonzero(np.diff(np.r_[False,active[a:b],False])).reshape(-1,2)+a
    events = []
    for i, stop in edges:
        events.append(dict(start_s=5.6+int(i)/hz, stop_exclusive_s=5.6+int(stop)/hz,
                           duration_ms=1000*int(stop-i)/hz,
                           approach_mm_s=float((trace[i-1,3]-trace[i,3])*hz),
                           first_N=float(trace[i,1]), peak_N=float(trace[i:stop,1].max())))
    return dict(events=events, recontacts=len(events)-1,
                free_after_onset_ms=float(np.count_nonzero(~active[edges[0,0]:b]))*1000/hz,
                max_approach_mm_s=max(x['approach_mm_s'] for x in events))


def goals(pair):
    """A shorter peak on either clock cannot compensate for a failure on the other."""
    dt = pair['dt_ms']
    require(dt in (.50, .25), 'unexpected step')
    before, after = pair['before_native'], pair['after_native']
    row = pair['after']
    floor = .120 if dt == .50 else .118
    return dict(
        native_peak=0. <= after['peak'] < before['peak'],
        native_rms=(0. <= after['rms'] < before['rms'] if dt == .50 else
                    0. <= after['rms'] <= FINE_RMS_LIMIT * before['rms']),
        native_clearance=pair['solver_gap_mm'] > pair['before_solver_gap_mm'] > 0.,
        sampled_clearance=row['gap_mm'] > pair['before']['gap_mm'] > 0.,
        right_index=0. <= row['path_mm'][1] < 4.20,
        left_index=0. <= row['path_mm'][4] < .10,
        axial=0. <= row['drift_mm'] < 2.90,
        winding=(floor < row['min_N'] <= row['p01_N'] <= row['max_N'] <= .85
                 and row['p01_N'] > .12 and 0. <= row['std_N'] < .130),
        intact=pair['precut']['nonpositive_steps'] == 0 and pair['precut']['min_N'] > 0.)


def checked(case):
    # This recomputes native third differences, 500 Hz metrics, contact slip
    # integrals and winding minima from the compact archived arrays.
    doc = verify_fir(case)
    require(doc['case'] == case and doc['passed'] is True and
            tuple(doc['window_s']) == WINDOW and len(doc['pairs']) == 2, 'prior comparison')
    validate_trials(case, doc)
    audit = read(case + '_audit')['config']
    require(doc['config']['dense_pads'] == 1 and all(
        audit.get(k) == v for k, v in doc['config'].items() if k != 'dense_pads'),
        'configuration and solver record disagree')
    return doc


def compare(key):
    require(key != BASE, 'need a new paired trial')
    base, current = checked(BASE), checked(key)
    result = dict(case=key, baseline=BASE, config=current['config'], window_s=list(WINDOW),
                  fourth_max_ratio=FINE_RMS_LIMIT, pairs=[], passed=True)
    for i, suffix in enumerate(('', 'Half')):
        hz = (2000, 4000)[i]
        pair = dict(dt_ms=1000 / hz, precut=current['pairs'][i]['precut'])
        for role, source in (('before', base), ('after', current)):
            src = source['pairs'][i]
            require(src['dt_ms'] == pair['dt_ms'] and src['gates']
                    and all(src['gates'].values()), 'prior gates')
            for ext in ('', '_native', '_fourth', '_mean', '_common', '_load', '_left_mm',
                        '_right_mm', '_solver_gap_mm', '_floor'):
                pair[role + ext] = src['after' + ext]
            with np.load(ROOT / (source['case']+'_glide.npz')) as z:
                trace = z[source['case']+suffix+'_release']
                np.testing.assert_allclose(trace[::hz//500,1],z[source['case']+suffix+'_normal'][:,4],
                                           atol=1.e-10,rtol=0.)
                pair[role+'_touchdown'] = contact_events(trace,hz)
            peak, raw = pair[role + '_native'], pair[role + '_mean']
            require(raw['samples'] == hz and pair[role + '_common']['samples'] == 500
                    and peak['peak'] == raw['peak'] and peak['rms'] == raw['rms']
                    and 36 <= peak['joint'] < 58 and WINDOW[0] <= peak['time_s'] < WINDOW[1],
                    'fourth transfer clocks or left joint')
        pair['solver_gap_mm'] = pair['after_solver_gap_mm']
        pair['gates'] = goals(pair)
        result['passed'] &= all(pair['gates'].values())
        result['pairs'].append(pair)
        print(key + suffix, 'failed', [k for k, ok in pair['gates'].items() if not ok])
    return result


def verify(key):
    result = compare(key)
    require(result['passed'] and result == read(key + '_hemlock'), 'changed fourth transfer')
    return result


def certify(key):
    from fir_evidence import certify as certify_fir
    require(key != BASE, 'need a new paired trial')
    certify_fir(key)
    report = compare(key)
    require(report['passed'], 'fourth transfer, grip, clearance or tension failed')
    path = ROOT / (key + '_hemlock.json')
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    require(read(key + '_hemlock') == report, 'saved comparison')
    return report


if __name__ == '__main__':
    verify(sys.argv[1])
