"""Offline checks for the solver traces, plotted limits and movie hashes."""
import argparse
import hashlib

import numpy as np

from catch_evidence import SAMPLES, fourth
from fir_archive import check_trough
from hemlock_evidence import BASE, ROOT, WINDOW, read, require, verify


def jerk_limits(q, hz, expected):
    """Recreate the peak envelope and the per-sample RMS over all 22 joints."""
    require(fourth(q, hz) == expected, 'peak location or RMS')
    t = SAMPLES[0] + (np.arange(len(q) - 3) + 1.5) / hz
    keep = (t >= WINDOW[0]) & (t < WINDOW[1])
    j = np.diff(q, n=3, axis=0)[keep] * float(hz)**3
    return float(np.abs(j).max()), float(np.sqrt(np.mean(j*j, axis=1)).max())


def chart(qa, report):
    require(qa['trial'] == report['case'] and qa['baseline'] == report['baseline'] == BASE
            and qa['jerk_hz'] == qa['slip_hz'] == qa['tension_hz'] == [2000, 4000]
            and qa['gap_window_s'] == [0., 32.] and qa['gap_hz'] == 500
            and qa['slip_window_s'] == qa['tension_window_s'] == [5.6, 13.56]
            and qa['slip_pad'] == 'right_index' and qa['displayed_dt_ms'] == .50
            and tuple(qa['jerk_window_s']) == WINDOW and qa['trough_half_span_ms'] == 10
            and qa['jerk_measure'] == 'peak_and_rms_left_22', 'comparison metadata')
    limits, troughs = [], []
    for role, case in (('before', BASE), ('after', report['case'])):
        require(qa[role]['touchdown'] == [p[role+'_touchdown'] for p in report['pairs']],
                'index contact time bars')
        views = qa[role]['native']
        curves = qa[role]['troughs_N']
        require(len(views) == len(curves) == 2, 'comparison rates')
        with (np.load(ROOT / (case + '_poise.npz')) as forces,
              np.load(ROOT / (case + '_catch.npz')) as angles):
            for i, view in enumerate(views):
                hz = (2000, 4000)[i]
                name = case + ('Half' if i else '')
                pair = report['pairs'][i]
                row = pair[role]
                require(view['hz'] == hz and view['min_N'] == row['min_N']
                        and abs(view['tension_s'] - pair[role + '_load']['time_s']) < 1.e-9
                        and view['gap_mm'] == row['gap_mm'] and view['gap_s'] == row['gap_s']
                        and abs(view['right_index_mm'] - row['path_mm'][1]) < 1.e-9
                        and view['peak'] == pair[role + '_native'], 'comparison chart data')
                check_trough(curves[i], forces[name + '_force'], hz)
                troughs.extend(curves[i])
                limits.append(jerk_limits(angles[name], hz, view['peak']))
    require(qa['trough_limits_N'] == [np.floor(10 * min(troughs)) / 10,
                                      np.ceil(10 * max(troughs)) / 10], 'trough chart scale')
    for index, label, bin_width in ((0, 'peak', 5000.), (1, 'rms', 1000.)):
        end = max(row[index] for row in limits)
        require(qa[label + '_limit_rad_s3'] == bin_width * max(1., np.ceil(end / bin_width)),
                label + ' chart scale')


def transfer(item, report, overlap):
    p, q = report['pairs']
    require(item['simulation_sha256'] == p['after']['sha256']
            and item['fine_sha256'] == q['after']['sha256']
            and item['speed'] == .25 and item['transfer_number'] == 4
            and item['distinct_reference_frames'] == 40
            and item['reference_frame_range'] == [146, 186]
            and item['source_range_s'] == [80.84, 82.44]
            and item['simulation_range_s'] == [11.44, 13.04]
            and item['shared_load_s'] == overlap
            and item['jerk_hz'] == item['tension_hz'] == [2000, 4000]
            and item['tension_window_s'] == [5.6, 13.56]
            and tuple(item['jerk_window_s']) == WINDOW
            and item['winding_minima_N'] == [r['after']['min_N'] for r in (p, q)],
            'transfer synchronization')
    for metric in ('peak', 'rms'):
        require(item['left_finger_' + metric + '_rad_s3'] ==
                [r['after_native'][metric] for r in (p, q)], metric + ' overlay')


def validate(key, local=False):
    report = verify(key)
    folder = ROOT / (key + '_verified')
    grip = read(key + '_verified/grip_checks')
    chart(grip, report)
    movies = [('grip', 'Grip.mp4', 370, 0), ('robot', 'G1_Sharpa_spiral.mp4', 800, 0)]
    if local:
        movies.extend([('grip', 'Sharpa_grip_release.mp4', 370, 0),
                       ('robot', 'Sharpa_WBC.mp4', 800, 0),
                       ('sync', 'Human_G1_Sharpa_WBC.mp4', 800, 200),
                       ('sync', 'Human_G1_Sharpa_sync_8s.mp4', 200, 200),
                       ('transfer', 'Human_G1_Sharpa_transfer.mp4', 160, 160)])
    for label, filename, count, matches in movies:
        rows = grip['files'] if label == 'grip' else read(key + '_verified/' + label + '_checks')
        item, = [r for r in rows if r['file'] == filename]
        size = [960, 540] if filename in ('Grip.mp4', 'G1_Sharpa_spiral.mp4') else [1920, 1080]
        require(item['frames'] == count and item['fps'] == 25 and item['size'] == size
                and item['min_panel_mean'] > 40. and item['min_panel_std'] > 10.
                and item['source_matches'] == matches
                and (not matches or 0 <= item['worst_source_frame_mae'] < 9.)
                and hashlib.sha256((folder / filename).read_bytes()).hexdigest() == item['sha256'],
                filename)
        if label == 'transfer':
            transfer(item, report, read(key + '_audit')['overlaps_s'][3])
        print(filename, count, 'frames verified')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('key')
    parser.add_argument('--local-reference', action='store_true')
    args = parser.parse_args()
    validate(args.key, args.local_reference)
