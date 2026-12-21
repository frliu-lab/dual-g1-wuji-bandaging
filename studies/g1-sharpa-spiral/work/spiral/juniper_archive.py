"""Validate middle pad traces, comparison charts and movie identities offline."""
import argparse
import hashlib

import numpy as np

from hemlock_archive import jerk_limits, transfer as check_transfer
from fir_archive import check_trough
from juniper_evidence import BASE, HZ, ROOT, WINDOW, read, require, verify


def middle_chart(qa, report):
    require(tuple(qa['middle_window_s']) == WINDOW and tuple(qa['middle_hz']) == HZ
            and qa['middle_pad'] == 'left_middle' and qa['middle_display_hz'] == 100,
            'middle chart metadata')
    largest = 0.
    for role in ('before', 'after'):
        rows = [p[role + '_middle'] for p in report['pairs']]
        require(qa[role]['middle'] == rows, 'middle chart samples')
        largest = max(largest, *(x['path_mm'] for x in rows))
    require(qa['middle_limit_mm'] == .02 * max(1., np.ceil(largest / .02)), 'middle chart scale')


def chart(qa, report):
    require(qa['trial'] == report['case'] and qa['baseline'] == report['baseline'] == BASE
            and len(qa['clips']) == 4 and tuple(qa['clips'][0]) == WINDOW
            and all(a < b for a, b in qa['clips'])
            and sum(round(100 * (b - a)) for a, b in qa['clips']) == 370
            and tuple(qa['fourth_window_s']) == WINDOW and qa['steps_ms'] == [.5, .25]
            and tuple(qa['native_samples']) == HZ
            and qa['jerk_hz'] == qa['slip_hz'] == qa['tension_hz'] == [2000, 4000]
            and qa['gap_window_s'] == [0., 32.] and qa['gap_hz'] == 500
            and qa['slip_window_s'] == qa['tension_window_s'] == [5.6, 13.56]
            and qa['slip_pad'] == 'right_index' and qa['displayed_dt_ms'] == .50
            and tuple(qa['jerk_window_s']) == WINDOW and qa['trough_half_span_ms'] == 10
            and qa['jerk_measure'] == 'peak_and_rms_left_22', 'comparison metadata')
    middle_chart(qa, report)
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
    check_transfer(item, report, overlap)
    require(tuple(item['middle_window_s']) == WINDOW and tuple(item['middle_hz']) == HZ,
            'middle transfer clocks')
    for role in ('before', 'after'):
        require(item[role + '_middle_mm'] == [r[role + '_middle']['path_mm'] for r in report['pairs']],
                'middle transfer totals')


def validate(key, local=False):
    from juniper_contact import check
    check(key, read(key+'_contact'))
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
