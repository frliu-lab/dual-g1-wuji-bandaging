"""Compare matched solver grids against hollyj1 after replaying all prior checks."""
import hashlib
import json
import sys

import numpy as np

import juniper_evidence as prior
from bower_evidence import cut_projection, tension
from catch_evidence import fourth
from juniper_contact import check as contact_check
from juniper_evidence import HZ, ROOT, WINDOW, read, require
from reserve_evidence import metrics

BASE = 'hollyj1'
MIDDLE_LIMIT_MM = .01
RETREAT = slice(4080, 4111)  # 8.160 to 8.220 s inclusive at 500 Hz


def pad_motion(samples):
    """Count all relative motion in a fixed interval, even below friction saturation."""
    x = np.asarray(samples, dtype=float)
    require(x.shape == (31, 5) and np.isfinite(x).all(), 'incomplete pad interval')
    require(x[:, 1].min() > .5 and x[:, 2:].min() > .8, 'pad released too early')
    return dict(travel_mm=float(np.abs(np.diff(x[:, 0])).sum()),
                index_min_N=float(x[:, 1].min()), index_mean_N=float(x[:, 1].mean()),
                receiver_min_N=float(x[:, 2:].min()))


def retreat(report, bind_raw=False):
    key = report['case']
    doc = dict(t0_s=8.16, t1_s=8.22, hz=500, case=key, baseline=BASE,
               fields=['right_index_mm', 'right_index_N', 'left_thumb_N', 'left_index_N',
                       'left_middle_N'], samples={})
    stored = None if bind_raw else read(key + '_retreat')
    for pair, suffix in zip(report['pairs'], ('', 'Half'), strict=True):
        for role, case in (('before', BASE), ('after', key)):
            name = case + suffix
            if bind_raw:
                with np.load(ROOT / (name + '.npz')) as raw:
                    np.testing.assert_allclose(raw['t'][RETREAT] + 5.6,
                                               np.arange(4080, 4111)/500, rtol=0., atol=1.e-10)
                    rows = np.c_[1000 * raw['h'][RETREAT, 1], raw['fn'][RETREAT][:, [1, 3, 4, 5]]].tolist()
            else:
                rows = stored['samples'][name]
            pair[role + '_retreat'] = pad_motion(rows)
            doc['samples'][name] = rows
        pair['gates']['retreat_travel'] = pair['after_retreat']['travel_mm'] < pair['before_retreat']['travel_mm']
        report['passed'] &= pair['gates']['retreat_travel']
    if bind_raw:
        (ROOT / (key + '_retreat.json')).write_text(json.dumps(doc, allow_nan=False) + '\n')
    else:
        require(doc == stored, 'retreat interval or column mismatch')
    report['retreat_sha256'] = hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()
    return report


def goals(pair):
    """No averaging across integration rates or substituting the 500 Hz minimum."""
    dt = pair['dt_ms']
    require(dt in (.50, .25), 'unexpected solver step')
    a, b = pair['before'], pair['after']
    x, y = pair['before_precut'], pair['after_precut']
    checks = dict(
        right_index=0. <= b['path_mm'][1] < a['path_mm'][1],
        native_clearance=pair['after_solver_gap_mm'] > pair['before_solver_gap_mm'] > 0.,
        sampled_clearance=b['gap_mm'] > a['gap_mm'] > 0.,
        fourth_middle=0. <= pair['after_middle']['path_mm'] <= MIDDLE_LIMIT_MM,
        precut=(x['hz'] == y['hz'] == 1000 / dt
                and x['nonpositive_steps'] == y['nonpositive_steps'] == 0
                and y['min_N'] > x['min_N'] > 0.))
    if dt == .50:
        checks['coarse_fourth_rms'] = 0. <= pair['after_native']['rms'] < pair['before_native']['rms']
        checks['coarse_full_rms'] = 0. <= b['left_stats']['full'] < a['left_stats']['full']
    return checks


def traces(case, suffix):
    """Lossless evidence shared with prior stages, including both sides of 13.56 s."""
    require(suffix in ('', 'Half'), 'solver rate suffix')
    name = case + suffix
    with (np.load(ROOT / (case + '_poise.npz')) as wind,
          np.load(ROOT / (case + '_bower.npz')) as cut,
          np.load(ROOT / (case + '_catch.npz')) as hand,
          np.load(ROOT / (case + '_left' + suffix + '.npz')) as common,
          np.load(ROOT / (case + '_seat.npz')) as seat):
        support = seat[name]
        landing = common[name + '_landing']
        sample = support[::8 if suffix else 4]
        np.testing.assert_array_equal(sample[:, 1], landing[:, 0])
        np.testing.assert_array_equal(sample[:, 2], landing[:, 1:].sum(1))
        return dict(force=wind[name + '_force'], precut=cut[name + '_precut'],
                    slip=wind[name + '_slip'], cmc=cut[name], fourth=hand[name],
                    left=common[name], seat=support)


def match_raw(name, hz, data):
    """At certification only, bind all lossless channels to the original rollout."""
    with np.load(ROOT / (name + '.npz')) as raw:
        require(raw['dt'].item() == 1. / hz, 'solver clock')
        expected = dict(force=raw['force_stats'][:, 1], precut=raw['uncut_projection'],
                        slip=raw['slip_log'][:, 0], cmc=raw['cmc_history'],
                        fourth=raw['fourth_left'], left=raw['q'][:, 36:58],
                        seat=raw['seat_history'])
        for channel, values in expected.items():
            np.testing.assert_array_equal(data[channel], values, err_msg=name + ' ' + channel)
        stop = int(np.flatnonzero(raw['logkey'][:, 2] == 11)[0])
        common = np.r_[data['force'][::hz // 500], data['precut'][::hz // 500]]
        np.testing.assert_array_equal(common, raw['tension'][2800:stop])


def replay(name, hz, row, data):
    """Recompute extrema at all integration steps and RMS on its own clock."""
    end = read(name + '_audit')['cut_end_s']
    cut = cut_projection(data['precut'], hz, end)
    wind = tension(data['force'], 1. / hz)
    require(cut == row['precut'] and wind == row['after_load'], 'signed reel projection')
    require(fourth(data['fourth'], hz) == row['after_native'], 'native left jerk')
    full = metrics(data['left'])['full']
    np.testing.assert_allclose(full, row['after']['left_stats']['full'], rtol=1.e-10, atol=0.)
    np.testing.assert_allclose(data['slip'].sum(0), row['after']['path_mm'], rtol=1.e-12, atol=1.e-12)
    require(prior.middle(data['slip'], hz) == row['after_middle'], 'left middle slip')
    # Include off-grid samples even when a perturbation does not change a minimum.
    digests = {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in data.items()}
    return dict(sha256=digests, full_rms_rad_s3=full, wind_to_cut_min_N=min(wind['min_N'], cut['min_N']),
                wind_to_cut_samples=len(data['force']) + len(data['precut']))


def comparison(key, base, current, *, bind_raw=False):
    require(key != BASE, 'need a new paired trial')
    contact = {}
    for case, source in ((BASE, base), (key, current)):
        require(source['case'] == case and source['baseline'] == prior.BASE
                and source['passed'] is True and len(source['pairs']) == 2
                and tuple(source['window_s']) == WINDOW, 'previous release')
        contact[case] = read(case + '_contact')
        contact_check(case, contact[case])
    report = dict(case=key, baseline=BASE, config=current['config'], window_s=list(WINDOW),
                  middle_limit_mm=MIDDLE_LIMIT_MM, middle_profile_hz=1000,
                  full_rms_hz=500, precut_start_s=13.56, passed=True, pairs=[])
    for i, suffix in enumerate(('', 'Half')):
        hz = HZ[i]
        pair = dict(dt_ms=1000 / hz, precut=current['pairs'][i]['precut'])
        for role, source in (('before', base), ('after', current)):
            case = source['case']
            name = case + suffix
            row = source['pairs'][i]
            require(row['dt_ms'] == pair['dt_ms'] and row['gates'] == prior.goals(row)
                    and all(row['gates'].values()), 'prior gates')
            for field, value in row.items():
                if field == 'after' or field.startswith('after_'):
                    pair[role + field[5:]] = value
            pair[role + '_precut'] = row['precut']
            pair[role + '_support'] = contact[case]['samples'][name]['support']
            data = traces(case, suffix)
            if bind_raw:
                match_raw(name, hz, data)
            pair[role + '_replay'] = replay(name, hz, row, data)
        pair['solver_gap_mm'] = pair['after_solver_gap_mm']
        pair['gates'] = goals(pair)
        report['passed'] &= all(pair['gates'].values())
        report['pairs'].append(pair)
        print(key + suffix, 'failed', [k for k, v in pair['gates'].items() if not v])
    return report


def compare(key):
    require(key != BASE, 'need a new paired trial')
    return retreat(comparison(key, prior.verify(BASE), prior.verify(key)))


def verify(key):
    report = compare(key)
    require(report['passed'] and report == read(key + '_cedron'), 'changed paired comparison')
    return report


def certify(key):
    require(key != BASE, 'need a new paired trial')
    report = comparison(key, prior.verify(BASE), prior.certify(key), bind_raw=True)
    retreat(report, bind_raw=True)
    require(report['passed'], 'slip, thumb clearance, pre-cut projection or jerk failed')
    path = ROOT / (key + '_cedron.json')
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    require(read(key + '_cedron') == report, 'saved comparison')
    return report


if __name__ == '__main__':
    verify(sys.argv[1])
