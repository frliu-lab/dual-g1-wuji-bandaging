"""Independently replay the candidate and bayf4 from the compact public arrays."""
import hashlib
import json
import sys

import numpy as np

from bay_contact import measure
from bower_evidence import surface
from cove_evidence import BASE, HZ, ROOT, WINDOW, goals, read, require


def cut_timing(values, hz, start, end, summary):
    """Signed reel projection from end of winding up to, but excluding, separation."""
    require(hz in HZ and 13.56 <= start < end and 19. < end < 22., 'cut interval')
    origin = round(13.56 * hz)
    stop = round(end * hz)
    require(abs(end * hz - stop) < 1.e-7 and values.shape == (stop - origin,)
            and np.isfinite(values).all() and np.all(values > 0.), 'signed native cut interval')
    index = int(np.argmin(values))
    minimum = float(values[index])
    require(summary == dict(samples=len(values), hz=hz, end_exclusive_s=end,
                            min_N=minimum, common_min_N=float(values[::hz//500].min()),
                            time_s=13.56 + index/hz, nonpositive_steps=0), 'changed pre-cut minimum')
    last = values[-(hz//100):]
    return dict(start_cut_s=start, end_exclusive_s=end, hz=hz, samples=len(values),
                min_N=minimum, min_s=summary['time_s'], lead_ms=(len(values)-index)*1000./hz,
                common_min_N=summary['common_min_N'],
                below_50mN_ms=int(np.count_nonzero(values < .050))*1000./hz,
                final_10ms_min_N=float(last.min()), final_10ms_mean_N=float(last.mean()))


def validate_pair(case, report):
    """Require the same controller and physics at the two rates, including defaults."""
    record = read(case + '_record')
    require(all(record[key] is True for key in ('complete', 'paired_wbc_pass',
            'full_rate_transfer_check', 'both_hands_clear_100hz', 'reel_surface_check',
            'reel_node_check', 'unbroken_tension_check')), 'incomplete task')
    configs = []
    checks = []
    for suffix, hz, row, pair in zip(('', 'Half'), HZ, record['cases'], report['pairs'], strict=True):
        name = case + suffix
        audit = read(name + '_audit')
        config = dict(audit['config'])
        require(row['name'] == name and audit['time_s'] == 32.
                and config.pop('dt') == audit['dt'] == 1./hz
                and pair['dt_ms'] == row['dt_ms'] == 1000./hz
                and row['sha256'] == audit['sha256']
                and row['checked_steps'] == audit['checked_steps'] == round(32.12 * hz) + 1,
                'wrong run or duration')
        require(audit['pass'] is True and len(audit['gates']) == 16
                and all(passed is True for passed in audit['gates'].values())
                and row['passes_numerical_gates'] and not row['failed']
                and row['clear'] and row['both_hands_clear_100hz']
                and row['rigid_pairs'] == audit['rigid_pairs'] == row['visible_intersection_frames'] == 0
                and row['intervals_s'] == audit['overlaps_s'] and len(row['intervals_s']) == 4
                and audit['final_columns_cut'] == 11, 'incomplete transfer or unverified contacts')
        configs.append(config)
        checks.append(audit)
    require(configs[0] == configs[1], 'mismatched control parameters')
    return checks


def measure_run(case, suffix, hz, audit, pair, role):
    name = case + suffix
    pose = pair[role]
    require(audit['sha256'] == pose['sha256'], 'mixed trials')
    result = measure(case, suffix, hz, pair[role + '_native'])
    event, = pair[role + '_touchdown']['events']
    require(result['index_contact_interruption_ms'] == 0.
            and result['index_first_N'] == event['first_N']
            and result['index_force_peak_N'] == event['peak_N'], 'index contact')
    with np.load(ROOT/(case + '_bower.npz'), allow_pickle=False) as archive:
        force = archive[name + '_precut']
        cmc = archive[name]
    hashes = pair[role + '_replay']['sha256']
    require(hashlib.sha256(force.tobytes()).hexdigest() == hashes['precut']
            and hashlib.sha256(cmc.tobytes()).hexdigest() == hashes['cmc'], 'signed force or gap data')
    result['precut'] = cut_timing(force, hz, audit['cut_start_s'], audit['cut_end_s'],
                                  pair[role + '_precut'])
    gap = surface(name, hz, cmc, pose)
    require(gap == pair[role + '_solver_gap_mm'], 'native minimum gap')
    mesh = read(name + '_cmc')
    result['thumb_palm'] = dict(min_mm=gap, common_mm=mesh['common_mm'], hz=hz,
                                time_s=mesh['time_s'], frames=mesh['frames'],
                                faces=mesh['faces'], geoms=mesh['geoms'])
    return result


def replay(key, write, *, baseline, stage, score, measure_one):
    report = read(key + '_' + stage)
    require(report['passed'] is True and report['baseline'] == baseline and report['case'] == key
            and tuple(report['window_s']) == WINDOW, 'release')
    trials = (('before', baseline), ('after', key))
    audits = {role: validate_pair(case, report) for role, case in trials}
    out = dict(trial=key, baseline=baseline, window_s=list(WINDOW), pairs=[])
    for i, (suffix, hz, pair) in enumerate(zip(('', 'Half'), HZ, report['pairs'], strict=True)):
        require(score(pair) == pair['gates'] and all(pair['gates'].values()), 'comparison gates')
        row = dict(dt_ms=1000/hz)
        for role, name in trials:
            row[role] = measure_one(name, suffix, hz, audits[role][i], pair, role)
        out['pairs'].append(row)
    if write:
        (ROOT/(key + '_impact.json')).write_text(json.dumps(out, indent=2, allow_nan=False) + '\n')
    require(read(key + '_impact') == out, 'contact measurements')
    return out


def check(key, write=False):
    return replay(key, write, baseline=BASE, stage='cove', score=goals, measure_one=measure_run)


if __name__ == '__main__':
    check(sys.argv[1])
