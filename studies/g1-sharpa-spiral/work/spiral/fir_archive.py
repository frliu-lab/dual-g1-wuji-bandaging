"""Offline review of the released measurements and film hashes.

The public archive has two robot videos. Optional --local-reference verifies
the other five local files, including the human comparison, against the frame
checks made during rendering. No reference footage is fetched here.
"""
import argparse
import hashlib

import numpy as np

from canopy_archive import GATES, require
from fir_evidence import ROOT, BASE, WINDOW, read, verify

PHYSICS = ('mass', 'inertia', 'toolmass', 'toolmu', 'mu', 'density', 'bend',
           'stiffness', 'adhesion', 'edge_k', 'mid_k', 'dist_k', 'guard', 'unilateral', 'refine')


def shell_check(record):
    targets = {'roll', 'forearm', 'elbow'}
    require(record['samples'] == 16001 and record['hz'] == 500 and
            abs(record['dt_s'] - .002) < 1.e-10 and record['sampled_shell_clear'] and
            set(record['minimum']) == targets and len(record['links']) == 56, 'shell coverage')
    for tag in targets:
        rows = [x[tag] for x in record['links'].values()]
        require(all(r['penetrating_samples'] == 0 and 0 < r['lower_mm'] <= r['gap_mm'] + 1.e-8
                    and 0 <= r['worst_index'] < 16001 for r in rows)
                and record['minimum'][tag]['all_lower_mm'] == min(r['lower_mm'] for r in rows),
                'shell lower bound ' + tag)


def geometry(data):
    palm = data('palm')
    counts = palm['checked_by_mesh']
    require(palm['frames_intersecting'] == 0 and palm['clear'] and
            (palm['frames'], palm['hz'], palm['pairs_per_frame']) == (16001, 500, 52) and
            len(counts) == 52 and set(counts.values()) == {16001}, 'palm coverage')
    require(set(palm['installation']) == {'left_thumb_CMC_VL', 'right_thumb_CMC_VL'} and
            all(m['direct_parent'] and m['rest_triangle_pairs'] > 0
                for m in palm['installation'].values()), 'mounting exceptions')
    dense = data('dense')
    require(dense['clear'] and dense['samples'] == 16001 and dense['hz'] == 500
            and set(dense['hands']) == {'left', 'right'}
            and not any(v['crossings_by_link'] for v in dense['hands'].values()), 'hand/web')
    for side in ('left', 'right', 'left_thumb'):
        mesh = data(side)
        require(mesh['clear'] and mesh['mesh'] == 'nip' and mesh['refine'] >= 3 and
                mesh['samples'] == 3201 and mesh['intersecting_samples'] == 0, side)
    web = data('web')['penetration_mm']
    hub = data('hub')['full']
    require(data('hands')['hand_clear'] and len(web) == 800 and max(web) == 0.
            and hub['samples'] == 3201 and hub['hz'] == 100
            and hub['over_0p01mm'] == 0, 'hand / roll / cloth')
    shell_check(data('shell'))
    frames = 0
    for block in data('self')['blocks']:
        mesh = block['mesh']
        require(block['start'] == frames and mesh['stride_500hz'] == 1 and mesh['frames'] > 0
                and all(mesh[s]['frames_intersecting'] == 0 for s in ('interdigit', 'opposite'))
                and mesh['finger_palm']['peak_mm'] == 0., 'hand self-contact')
        frames += mesh['frames']
    require(frames == 16001, 'self-contact coverage')


def validate_trials(key, report):
    paired = read(key + '_record')
    match = read(key + '_pair')
    require(all(paired[k] is True for k in ('complete', 'paired_wbc_pass', 'unbroken_tension_check',
            'full_rate_transfer_check', 'both_hands_clear_100hz', 'reel_node_check', 'reel_surface_check'))
            and match['complete'] and match['paired_wbc_pass']
            and len(paired['cases']) == len(report['pairs']) == 2, 'paired run')
    require(paired['max_reel_delta_mm'] == match['max_roll_difference_mm'] < .5 and
            paired['max_tool_delta_mm'] == match['max_tool_difference_mm'] < .5, 'step agreement')
    old = read(BASE + '_audit')['config']
    shared = None
    for i, suffix in enumerate(('', 'Half')):
        name = key + suffix
        case = paired['cases'][i]
        step = (.5, .25)[i]
        row = report['pairs'][i]['after']
        ref = row['sha256']
        require(case['name'] == name and case['sha256'] == match[name]['sha256'] == ref
                and case['dt_ms'] == report['pairs'][i]['dt_ms'] == step, 'run digest or timestep')

        def data(field):
            record = read(name + '_' + field)
            require(record['sha256'] == ref, field + ' digest')
            return record

        audit = data('audit')
        params = audit['config'].copy()
        require(params.pop('dt') == audit['dt'] == step * .001 and audit['time_s'] == 32.
                and all(params[k] == old[k] for k in PHYSICS), 'time or physics')
        if i == 0:
            shared = params
        require(params == shared, 'different parameters across integration rates')
        require(audit['pass'] and set(audit['gates']) == GATES and
                all(v is True for v in audit['gates'].values()) and case['passes_numerical_gates']
                and not case['failed'] and case['clear'], 'complete task')
        require(audit['checked_steps'] == case['checked_steps'] == (64241, 128481)[i] and
                audit['rigid_pairs'] == case['rigid_pairs'] == 0 and
                len(audit['overlaps_s']) == 4 and audit['overlaps_s'] == case['intervals_s'] and
                audit['min_overlap_ms'] == case['min_overlap_ms'] >= 220, 'integration')
        require(case['loaded_axial_both_rates_pass'] and row['drift_mm'] ==
                case['peak_loaded_axial_mm'] == max(case['loaded_axial_500hz_mm'],
                                                     case['loaded_axial_solver_mm']) < 2.90 and
                case['winding_tension_N'] == [row['min_N'], row['max_N']] and
                case['low_tension']['nonpositive_steps'] == 0, 'axial error or winding tension')
        geometry(data)
        print(name, len(GATES), 'task checks, 16001 poses,', audit['checked_steps'], 'physics steps')


def check_trough(samples, force, hz):
    """Compare every plotted 10 ms flank with the archived solver-rate signal."""
    half = hz // 100
    j = int(force.argmin())
    require(half <= j < len(force) - half and
            np.array_equal(samples, force[j - half:j + half + 1]), 'trough samples')


def chart(qa, report):
    require(qa['trial'] == report['case'] and qa['baseline'] == report['baseline'] == BASE
            and qa['jerk_hz'] == qa['slip_hz'] == qa['tension_hz'] == [2000, 4000]
            and qa['gap_window_s'] == [0., 32.] and qa['gap_hz'] == 500
            and qa['slip_window_s'] == qa['tension_window_s'] == [5.6, 13.56]
            and qa['slip_pad'] == 'right_index' and qa['displayed_dt_ms'] == .5
            and tuple(qa['jerk_window_s']) == WINDOW and qa['trough_half_span_ms'] == 10,
            'comparison metadata')
    limits = []
    for role in ('before', 'after'):
        runs = qa[role]['native']
        curves = qa[role]['troughs_N']
        require(len(runs) == len(curves) == 2, 'comparison rates')
        case = BASE if role == 'before' else report['case']
        for i, view in enumerate(runs):
            pair = report['pairs'][i]
            row = pair[role]
            require(view['hz'] == (2000, 4000)[i] and view['min_N'] == row['min_N']
                    and abs(view['tension_s'] - pair[role + '_load']['time_s']) < 1.e-9
                    and view['gap_mm'] == row['gap_mm'] and view['gap_s'] == row['gap_s']
                    and abs(view['right_index_mm'] - row['path_mm'][1]) < 1.e-9
                    and view['peak'] == pair[role + '_native'], 'comparison chart data')
            with np.load(ROOT / (case + '_poise.npz')) as arc:
                force = arc[case + ('Half' if i else '') + '_force']
                check_trough(curves[i], force, view['hz'])
            limits.extend(curves[i])
    require(qa['trough_limits_N'] == [np.floor(10 * min(limits)) / 10,
                                      np.ceil(10 * max(limits)) / 10], 'trough chart scale')


def validate(key, local=False):
    report = verify(key)
    validate_trials(key, report)
    folder = ROOT / (key + '_verified')
    movies = [('grip', 'Grip.mp4', 370, 0), ('robot', 'G1_Sharpa_spiral.mp4', 800, 0)]
    if local:
        movies.extend([('grip', 'Sharpa_grip_release.mp4', 370, 0),
                       ('robot', 'Sharpa_WBC.mp4', 800, 0),
                       ('sync', 'Human_G1_Sharpa_WBC.mp4', 800, 200),
                       ('sync', 'Human_G1_Sharpa_sync_8s.mp4', 200, 200),
                       ('transfer', 'Human_G1_Sharpa_transfer.mp4', 160, 160)])
    for label, filename, count, matches in movies:
        qa = read(key + '_verified/' + label + '_checks')
        if label == 'grip':
            chart(qa, report)
        rows = qa['files'] if isinstance(qa, dict) else qa
        item, = [r for r in rows if r['file'] == filename]
        require(item['frames'] == count and item['fps'] == 25 and item['min_panel_mean'] > 40.
                and item['min_panel_std'] > 10. and item['source_matches'] == matches
                and (not matches or 0 <= item['worst_source_frame_mae'] < 9.)
                and hashlib.sha256((folder / filename).read_bytes()).hexdigest() == item['sha256'],
                filename)
        if label == 'transfer':
            p, q = report['pairs']
            require(item['simulation_sha256'] == p['after']['sha256'] and
                    item['fine_sha256'] == q['after']['sha256'] and item['speed'] == .25 and
                    item['transfer_number'] == 4 and item['distinct_reference_frames'] == 40 and
                    tuple(item['jerk_window_s']) == WINDOW and item['left_finger_rms_rad_s3'] ==
                    [p['after_native']['rms'], q['after_native']['rms']], 'transfer overlay')
        print(filename, count, 'frames verified')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('key')
    parser.add_argument('--local-reference', action='store_true')
    args = parser.parse_args()
    validate(args.key, args.local_reference)
