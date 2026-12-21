"""Fourth-transfer slip from the native left middle pad increments."""
import json
import sys

import numpy as np

import hemlock_evidence as prior
from hemlock_evidence import ROOT, WINDOW, read, require

BASE = 'fogrise1'
JERK_RATIO = 1.10
SLIP_RATIO = .70
HZ = (2000, 4000)


def middle(path, hz):
    """Each row is a distance in mm over [t, t+dt). Prefix zero is at 11.70 s."""
    require(hz in HZ and path.shape == (round(7.96 * hz), 6)
            and np.isfinite(path).all() and (path >= 0.).all(), 'invalid pad increments')
    first, stop = (round((t - 5.6) * hz) for t in WINDOW)
    increments = path[:, 5]
    # Integrate every step before selecting display timestamps, preserving short slips.
    full = np.r_[0., np.cumsum(increments[first:stop], dtype=np.float64)]
    profile = full[::hz // 1000]
    require(len(full) == hz + 1 and len(profile) == 1001 and profile[-1] == full[-1]
            and np.isfinite(full).all(), 'middle window')
    total = float(increments.sum())
    np.testing.assert_allclose(increments[:first].sum() + full[-1] + increments[stop:].sum(),
                               total, rtol=1.e-12, atol=1.e-12)
    return dict(path_mm=float(full[-1]), profile_mm=profile.tolist(), whole_mm=total)


def archived_middle(case, suffix, hz, row):
    """Use both public archives. Their step increments must agree exactly."""
    name = case + suffix
    require((suffix, hz) in (('', 2000), ('Half', 4000)), 'incorrect solver grid')
    with (np.load(ROOT / (case + '_poise.npz')) as poise,
          np.load(ROOT / (case + '_glide.npz')) as glide):
        path = poise[name + '_slip']
        np.testing.assert_array_equal(path, glide[name + '_path'])
    result = middle(path, hz)
    np.testing.assert_allclose(path.sum(0), row['path_mm'], atol=1.e-12, rtol=1.e-12)
    return result


def raw_clocks(case):
    """Before publication bind each compact distance row to its native solver interval."""
    with np.load(ROOT / (case + '_poise.npz')) as packet:
        for suffix, hz in zip(('', 'Half'), HZ, strict=True):
            name = case + suffix
            with np.load(ROOT / (name + '.npz')) as raw:
                n = round(7.96 * hz)
                slips = raw['slip_log']
                require(raw['dt'].item() == 1. / hz and slips.shape == (n, 2, 6),
                        'native slip grid')
                np.testing.assert_allclose(raw['force_stats'][:, 0], 5.6 + np.arange(n) / hz,
                                           rtol=0., atol=1.e-10)
                np.testing.assert_array_equal(slips[:, 0], packet[name + '_slip'])


def goals(pair):
    """The previous complete gates have already run independently against stonefir1."""
    old, new = pair['before_middle'], pair['after_middle']
    a, b = pair['before_native'], pair['after_native']
    touch = pair['after_touchdown']
    return dict(
        fourth_middle=old['path_mm'] > 0. and 0. <= new['path_mm'] <= SLIP_RATIO * old['path_mm'],
        whole_middle=0. <= new['whole_mm'] < old['whole_mm'],
        native_clearance=pair['after_solver_gap_mm'] > pair['before_solver_gap_mm'] > 0.,
        sampled_clearance=pair['after']['gap_mm'] > pair['before']['gap_mm'] > 0.,
        uninterrupted_index=touch['recontacts'] == 0 and touch['free_after_onset_ms'] == 0.,
        native_peak=0. <= b['peak'] <= JERK_RATIO * a['peak'],
        native_rms=0. <= b['rms'] <= JERK_RATIO * a['rms'])


def comparison(key, base, current):
    require(key != BASE, 'need a new paired trial')
    for case, source in ((BASE, base), (key, current)):
        require(source['case'] == case and source['baseline'] == prior.BASE
                and source['passed'] is True and len(source['pairs']) == 2
                and tuple(source['window_s']) == WINDOW, 'previous release')
    result = dict(case=key, baseline=BASE, config=current['config'], window_s=list(WINDOW),
                  fourth_max_ratio=JERK_RATIO, middle_max_ratio=SLIP_RATIO,
                  middle_profile_hz=1000, pairs=[], passed=True)
    for i, suffix in enumerate(('', 'Half')):
        hz = HZ[i]
        pair = dict(dt_ms=1000 / hz, precut=current['pairs'][i]['precut'])
        for role, source in (('before', base), ('after', current)):
            row = source['pairs'][i]
            require(row['dt_ms'] == pair['dt_ms'] and row['gates'] == prior.goals(row)
                    and all(row['gates'].values()), 'prior gates')
            for field, value in row.items():
                if field == 'after' or field.startswith('after_'):
                    pair[role + field[5:]] = value
            pair[role + '_middle'] = archived_middle(source['case'], suffix, hz, pair[role])
        pair['solver_gap_mm'] = pair['after_solver_gap_mm']
        pair['gates'] = goals(pair)
        result['passed'] &= all(pair['gates'].values())
        result['pairs'].append(pair)
        print(key + suffix, 'middle mm', pair['before_middle']['path_mm'],
              pair['after_middle']['path_mm'], 'failed', [k for k, v in pair['gates'].items() if not v])
    return result


def compare(key):
    require(key != BASE, 'need a new paired trial')
    return comparison(key, prior.verify(BASE), prior.verify(key))


def verify(key):
    result = compare(key)
    require(result['passed'] and result == read(key + '_juniper'), 'changed middle comparison')
    return result


def certify(key):
    require(key != BASE, 'need a new paired trial')
    report = comparison(key, prior.verify(BASE), prior.certify(key))
    require(report['passed'], 'middle slip, thumb clearance, index contact or jerk failed')
    raw_clocks(key)
    path = ROOT / (key + '_juniper.json')
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    require(read(key + '_juniper') == report, 'saved comparison')
    return report


if __name__ == '__main__':
    verify(sys.argv[1])
