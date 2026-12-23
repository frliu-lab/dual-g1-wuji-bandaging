"""Check the fourth catch against ashu2 on both solver clocks."""
import hashlib
import json
import sys
from functools import cache
from io import BytesIO

import numpy as np

import ash_evidence as prior
import cedron_evidence as cedron
import dawn_evidence as dawn
import elm_evidence as elm
import hemlock_evidence as hemlock
import juniper_evidence as juniper
from ash_evidence import HZ, ROOT, WINDOW, WINDOWS, fine_peak_change, read, require
from ash_metrics import verify_common

BASE = 'ashu2'
LAYERS = {prior: 'ash', elm: 'elm', dawn: 'dawn', cedron: 'cedron', juniper: 'juniper'}


def goals(row):
    dt = row['dt_ms']
    require(dt in (.50, .25), 'solver rate')
    fine = dt == .25
    a, b = row['before'], row['after']
    fourth = row['after_native']
    cut = row['after_precut']
    touch = row['after_touchdown']
    tests = dict(
        left_full=0. < b['left_stats']['full'] < a['left_stats']['full'],
        solver_gap=row['after_solver_gap_mm'] > row['before_solver_gap_mm'] > 0.,
        common_gap=b['gap_mm'] > a['gap_mm'] > 0.,
        catch4=0. < fourth['peak'] < (row['before_native']['peak'] if fine else 18000.),
        fourth_rms=0. < fourth['rms'] < (592.0588146366931 if fine else 830.6182143427901),
        uninterrupted_index=touch['recontacts'] == 0 and touch['free_after_onset_ms'] == 0.,
        index_slip=0. <= b['path_mm'][1] < 4.10 and 0. <= b['path_mm'][4] < .10,
        middle4=0. <= row['after_middle']['path_mm'] <= .01,
        axial=0. <= b['drift_mm'] < 2.90,
        winding=((.118 if fine else .120) < b['min_N'] <= b['p01_N'] <= b['max_N'] <= .85
                 and b['p01_N'] > .12 and 0. <= b['std_N'] < .130),
        before_cut=(cut['hz'] == 1000 / dt and cut['nonpositive_steps'] == 0
                    and cut['min_N'] > (.042015212437 if fine else .043948612)),
    )
    # Keep the same upper limits as ash. The displayed "before" values are ashu2.
    for i, event in enumerate(('first', 'third')):
        for grid in ('common', 'native'):
            for metric in ('peak', 'rms'):
                value = row['after_release'][grid][i][metric]
                limit = row['release_limits'][grid][i][metric]
                tests[f'{event}_{grid}_{metric}'] = 0. < value < limit
    return tests


def stored(label, result, write):
    require(result['passed'] is True, label + ' failed')
    if write:
        (ROOT / (label + '.json')).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    require(read(label) == result, label + ' archive mismatch')
    return result


def previous(key, *, certify_raw=False, references=()):
    """Replay each distinct (stage, trial) once in this call. No persistent cache.

    The two reports have many identical ancestors. Use each stage's existing
    comparison on its two verified inputs, including the raw-only certification
    steps. The older hemlock chain runs through its original entry points.
    Append optional read-only references using the same call-local cache.
    """
    references = tuple(references)
    require(key not in references and key != BASE and key != hemlock.BASE
            and all(key != layer.BASE for layer in LAYERS),
            'need a new paired trial')

    @cache
    def checked(layer, name):
        write = certify_raw and name == key
        if layer is hemlock:
            return hemlock.certify(name) if write else hemlock.verify(name)
        base = checked(layer.prior, layer.BASE)
        current = checked(layer.prior, name)
        if layer is cedron:
            report = cedron.comparison(name, base, current, bind_raw=write)
            cedron.retreat(report, bind_raw=write)
        elif layer is prior:
            # ash owns these arrays. Never overwrite an existing observation.
            create = write and not (ROOT / (name + '_unload.npz')).exists()
            report = prior.comparison(name, base, current, raw=create)
        else:
            report = layer.comparison(name, base, current)
            if layer is juniper and write:
                juniper.raw_clocks(name)
        return stored(name + '_' + LAYERS[layer], report, write)

    return tuple(checked(prior, name) for name in (BASE, key, *references))


def check_unload(source, *, raw=False):
    """Bind both padded native windows to ash and to the 500 Hz record."""
    case = source['case']
    packet = (ROOT / (case + '_unload.npz')).read_bytes()
    require(hashlib.sha256(packet).hexdigest() == source['unload_sha256'], 'unload packet digest')
    require(source['baseline'] == prior.BASE and source['passed'] is True
            and source['full_rms_hz'] == 500 and tuple(source['window_s']) == WINDOW
            and source['release_windows_s'] == list(map(list, WINDOWS)), 'ash report')
    with np.load(BytesIO(packet), allow_pickle=False) as data:
        for hz, suffix, row in zip(HZ, ('', 'Half'), source['pairs'], strict=True):
            name = case + suffix
            require(row['dt_ms'] == 1000 / hz and prior.goals(row) == row['gates']
                    and all(row['gates'].values()), 'ash gates')
            observed = data[name]
            with np.load(ROOT / (case + '_left' + suffix + '.npz')) as common:
                require(verify_common(observed, hz, common[name]) == row['after_release'],
                        'first or third handoff')
            if raw:
                with (ROOT / (name + '.npz')).open('rb') as stream:
                    require(hashlib.file_digest(stream, 'sha256').hexdigest() == row['after']['sha256'],
                            'rollout digest')
                    stream.seek(0)
                    with np.load(stream, allow_pickle=False) as z:
                        require(z['dt'].item() == 1. / hz, 'rollout clock')
                        np.testing.assert_array_equal(observed, z['unload_left'], strict=True)
        return tuple(data[prior.BASE + suffix] for suffix in ('', 'Half'))


def comparison(key, base, new, *, raw=False):
    require(key != BASE and base['case'] == BASE and new['case'] == key, 'trial identity')
    # Both ash packets carry elmd0. Require identical native samples, including
    # the margins outside the time intervals used for the two metrics.
    old_limits = check_unload(base, raw=raw)
    limits = check_unload(new, raw=raw)
    for old, current in zip(old_limits, limits, strict=True):
        np.testing.assert_array_equal(old, current, strict=True)
    result = dict(case=key, baseline=BASE, config=new['config'], passed=True,
                  window_s=list(WINDOW), release_windows_s=list(map(list, WINDOWS)),
                  full_rms_hz=500, release_limit_case=prior.BASE,
                  before_unload_sha256=base['unload_sha256'],
                  unload_sha256=new['unload_sha256'], pairs=[])
    for old, current in zip(base['pairs'], new['pairs'], strict=True):
        require(old['before_release'] == current['before_release'], 'changed release limits')
        row = dict(dt_ms=current['dt_ms'], release_limits=old['before_release'])
        for role, entry in (('before', old), ('after', current)):
            for field, value in entry.items():
                if field == 'after' or field.startswith('after_'):
                    row[role + field[5:]] = value
        row['precut'] = row['after_precut']
        row['solver_gap_mm'] = row['after_solver_gap_mm']
        row['gates'] = goals(row)
        result['passed'] &= all(row['gates'].values())
        result['pairs'].append(row)
        print(key, row['dt_ms'], 'bay failed', [k for k, ok in row['gates'].items() if not ok])
    result['fine_peak_change_pct'] = fine_peak_change(result)
    return result


def certify(key):
    reports = previous(key, certify_raw=True)
    return stored(key + '_bay', comparison(key, *reports, raw=True), True)


def verify(key):
    return stored(key + '_bay', comparison(key, *previous(key)), False)


if __name__ == '__main__':
    verify(sys.argv[1])
