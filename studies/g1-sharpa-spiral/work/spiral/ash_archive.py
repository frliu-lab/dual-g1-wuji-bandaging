"""Replay both releases and verify the plotted values and all requested movies."""
import argparse
import hashlib

import numpy as np

import cedron_archive as prior
from dawn_touch import record
from ash_evidence import BASE, HZ, ROOT, WINDOW, fine_peak_change, read, require, verify

MOVIES = (
    ('grip', 'Grip.mp4', 500, 0),
    ('robot', 'G1_Sharpa_spiral.mp4', 800, 0),
    ('grip', 'Sharpa_grip_release.mp4', 500, 0),
    ('robot', 'Sharpa_WBC.mp4', 800, 0),
    ('sync', 'Human_G1_Sharpa_WBC.mp4', 800, 200),
    ('sync', 'Human_G1_Sharpa_sync_8s.mp4', 200, 200),
    ('transfer', 'Human_G1_Sharpa_transfer.mp4', 160, 160),
    ('unload', 'Human_G1_Sharpa_unload.mp4', 240, 240),
)


def peak_label(item, report):
    require(item['fine_peak_change_pct'] == report['fine_peak_change_pct']
            == fine_peak_change(report), 'fine peak change')
    for i, pair in enumerate(report['pairs']):
        old, new = [pair[k]['left_stats']['full'] for k in ('before','after')]
        require(item['full_rms_change_pct'][i] == 100.*(new/old-1.) and
                item['precut_change_mN'][i] == 1000.*(pair['after_precut']['min_N']
                                                     - pair['before_precut']['min_N']) and
                item['solver_gap_change_um'][i] == 1000.*(pair['after_solver_gap_mm']
                                                         - pair['before_solver_gap_mm']), 'overlay deltas')


def chart(qa, report, baseline=BASE):
    require(qa['trial'] == report['case'] and qa['baseline'] == report['baseline'] == baseline
            and qa['clips'] == prior.CLIPS
            and sum(round(100 * (b - a)) for a, b in qa['clips']) == 500
            and tuple(qa['fourth_window_s']) == WINDOW and qa['steps_ms'] == [.5, .25]
            and tuple(qa['native_samples']) == HZ
            and qa['jerk_hz'] == qa['slip_hz'] == qa['tension_hz'] == list(HZ)
            and qa['gap_window_s'] == [0., 32.] and qa['gap_hz'] == 500
            and qa['slip_window_s'] == qa['tension_window_s'] == [5.6, 13.56]
            and qa['slip_pad'] == 'right_index' and qa['displayed_dt_ms'] == .50
            and tuple(qa['jerk_window_s']) == WINDOW and qa['trough_half_span_ms'] == 10
            and qa['jerk_measure'] == 'peak_and_rms_left_22', 'comparison metadata')
    peak_label(qa, report)
    top = 0.
    for role in ('before', 'after'):
        expected = [p[role+'_profile']['bins'] for p in report['pairs']]
        np.testing.assert_allclose(qa[role]['full_rms_bins_rad_s3'], expected, rtol=1.e-11, atol=0.)
        top = max(top, np.max(expected))
    require(qa['full_rms_bin_s'] == .5 and
            qa['full_rms_limit_rad_s3'] == 50.*max(1., np.ceil(top/50.)), 'RMS axis')
    prior.middle_chart(qa, report)
    prior.overlays(qa, report)
    prior.tail_chart(qa, report)
    limits, troughs = [], []
    for role, case in (('before', baseline), ('after', report['case'])):
        values = qa[role]
        require(values['retreat_mm'] == [p[role + '_retreat']['travel_mm'] for p in report['pairs']]
                and values['touchdown'] == [p[role+'_touchdown'] for p in report['pairs']],
                'pad motion or index contact')
        with (np.load(ROOT / (case + '_poise.npz')) as forces,
              np.load(ROOT / (case + '_catch.npz')) as angles):
            for hz, suffix, pair, view, curve in zip(HZ, ('', 'Half'), report['pairs'],
                                                     values['native'], values['troughs_N'], strict=True):
                name = case + suffix
                row = pair[role]
                require(view['hz'] == hz and view['min_N'] == row['min_N']
                        and abs(view['tension_s'] - pair[role + '_load']['time_s']) < 1.e-9
                        and view['gap_mm'] == row['gap_mm'] and view['gap_s'] == row['gap_s']
                        and abs(view['right_index_mm'] - row['path_mm'][1]) < 1.e-9
                        and view['peak'] == pair[role + '_native'], 'comparison chart data')
                prior.check_trough(curve, forces[name + '_force'], hz)
                troughs.extend(curve)
                limits.append(prior.jerk_limits(angles[name], hz, view['peak']))
    require(qa['trough_limits_N'] == [np.floor(10 * min(troughs)) / 10,
                                      np.ceil(10 * max(troughs)) / 10], 'trough chart scale')
    for index, label, width in ((0, 'peak', 5000.), (1, 'rms', 1000.)):
        end = max(row[index] for row in limits)
        require(qa[label + '_limit_rad_s3'] == width * max(1., np.ceil(end / width)),
                label + ' chart scale')


def transfer(item, report, overlap, baseline=BASE):
    require(item['baseline'] == baseline and item['trial'] == report['case']
            and item['full_rms_window_s'] == [0.,32.] and item['full_rms_hz'] == 500
            and tuple(item['solver_gap_hz']) == HZ, 'sync metadata')
    for role in ('before','after'):
        require(item[role+'_solver_gap_mm'] == [p[role+'_solver_gap_mm'] for p in report['pairs']]
                and item[role+'_full_rms_rad_s3'] ==
                [p[role]['left_stats']['full'] for p in report['pairs']], 'sync values')
    prior.transfer(item, report, overlap)
    peak_label(item, report)
    require(item['slip_window_s'] == [5.6, 13.56] and item['slip_hz'] == list(HZ)
            and item['precut_start_s'] == 13.56 and item['precut_hz'] == list(HZ)
            and item['precut_display_unit'] == 'mN', 'transfer timing or force unit')


def check_events(metrics,report,role):
    require(len(metrics)==2 and all(len(grid)==2 for grid in metrics),'two intervals on two grids')
    for grid,row in zip(metrics,report['pairs'],strict=True):
        for event,saved in zip(grid,row[role+'_release']['common'],strict=True):
            require(event.keys()==saved.keys(),'unload measures')
            for name,value in event.items():
                np.testing.assert_allclose(value,saved[name],rtol=1.e-12,atol=1.e-12)


def validate(key, local=False, *, verify_report=verify, baseline=BASE):
    report = verify_report(key)
    require(report['case']==key and report['baseline']==baseline and report['passed'], 'release identity')
    record(key)
    folder = ROOT / (key + '_verified')
    grip = read(key + '_verified/grip_checks')
    chart(grip, report, baseline)
    for role in ('before','after'):
        check_events(grip[role]['unload'],report,role)
    require(grip['unload_windows_s']==report['release_windows_s'] and grip['unload_hz']==500,
            'unload chart time grid')
    for i, (label, filename, frames, matches) in enumerate(MOVIES if local else MOVIES[:2]):
        rows = grip['files'] if label == 'grip' else read(key + '_verified/' + label + '_checks')
        item, = [r for r in rows if r['file'] == filename]
        size = [960, 540] if i < 2 else [1920, 1080]
        require(item['frames'] == frames and item['fps'] == 25 and item['size'] == size
                and item['min_panel_mean'] > 40. and item['min_panel_std'] > 10.
                and item['source_matches'] == matches
                and (not matches or 0 <= item['worst_source_frame_mae'] < 9.)
                and hashlib.sha256((folder / filename).read_bytes()).hexdigest() == item['sha256'],
                filename)
        if label == 'unload':
            require(item['baseline']==baseline and item['trial']==key and item['unload_hz']==500
                    and item['unload_windows_s']==report['release_windows_s']
                    and item['speed']==.25 and item['distinct_reference_frames']==60
                    and item['simulation_sha256']==report['pairs'][0]['after']['sha256']
                    and item['fine_sha256']==report['pairs'][1]['after']['sha256']
                    and item['reference_frame_ranges']==[[7,37],[107,137]]
                    and item['simulation_ranges_s']==[[5.88,7.08],[9.88,11.08]]
                    and item['shared_load_s']==[read(key+'_audit')['overlaps_s'][i] for i in (0,2)],
                    'unload synchronization')
            for role in ('before','after'):
                check_events(item[role],report,role)
        if label == 'transfer':
            transfer(item, report, read(key + '_audit')['overlaps_s'][3], baseline)
        print(filename, frames, 'frames verified')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('key')
    parser.add_argument('--local-reference', action='store_true')
    args = parser.parse_args()
    validate(args.key, args.local_reference)
