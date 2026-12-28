"""Time the full-body views from actual handovers and the reach for the scissors."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import cedar_body_movie as replay
from cedar_body_movie import HUMAN, ROOT, TICKS, fingerprint, reference_info, require, validate
from willow_evidence import read


def stage_labels(info, handoffs):
    """Use the 500 Hz first/last loaded ticks for duration, never count video frames."""
    require(len(handoffs) == 4 and [h['overlap_s'] for h in handoffs] == info['winding']['overlap_s'],
            'handoffs and body audit disagree')
    bounds = np.array([h['overlap_s'] for h in handoffs])
    ticks = np.rint(bounds * 500).astype(int)
    require(np.array_equal(ticks / 500., bounds) and np.all(np.diff(ticks.ravel()) > 0)
            and ticks.min() >= TICKS[HUMAN.start] and ticks.max() <= TICKS[HUMAN.stop-1],
            'handoff timing')
    ms = (ticks[:,1] - ticks[:,0]) * 2
    require(np.all(ms > 80) and ms.tolist() == [h['duration_ms'] for h in handoffs],
            'handoff durations')
    labels = info['stages'].copy()
    for i in HUMAN:
        n = int(np.count_nonzero(ticks[:,1] < TICKS[i]))
        if n < 4 and TICKS[i] >= ticks[n,0]:
            require(labels[i] == f'第 {n+1} 次交接', 'handoff frame mismatch')
            labels[i] += f'   ·   {ms[n]} ms'
        else:
            require(labels[i] in ('左手持卷','右手持卷'), 'grasp frame mismatch')
            labels[i] += f'   ·   已交接 {n} 次'
    return labels


def reach_trace(series, bridge):
    """Match pelvis, waist, knee and foot motion with the fine-grid body audit."""
    first, last = (round(500*bridge[k]) for k in ('start_s','end_s'))
    window = series[first:last+1]
    require(0 <= first < last < len(series) and len(window) == bridge['samples'],
            'reach timeline')
    angles = np.ptp(window[:,[7,4,3,0,1,2]],axis=0)
    np.testing.assert_allclose(angles, [bridge['pelvis_roll_range_deg'],
                               *bridge['waist_yaw_roll_pitch_range_deg'],
                               *bridge['knee_range_deg_LR']], atol=1.e-7, rtol=0.)
    np.testing.assert_allclose(window[:,5:7].min(axis=0), bridge['min_normal_N_LR'],
                               atol=1.e-6, rtol=0.)
    return dict(first_tick=first, last_tick=last, hz=500, sha256=fingerprint(window))


def prepare(key, compare):
    z, info, series, poses = replay.prepare(key, compare, reference=False)
    report = read(key+'_body')
    row = report['pairs'][1]
    require(report['case'] == key and report['passed'] is True and report['sample_hz'] == 500
            and row['case'] == key+'Half' and row['dt_ms'] == info['displayed_dt_ms'] == .25
            and row['sha256'] == info['simulation_sha256'], 'full-body recording mismatch')
    handoffs = row['winding']['handoffs']
    info.update(stages=stage_labels(info,handoffs), handoff_ms=[h['duration_ms'] for h in handoffs],
                shears_motion=reach_trace(series,row['bridge']))
    return z,info,series,poses


def verify_pair(dest, info, robot_only):
    validate(dest,info)
    if not robot_only:
        validate(dest,reference_info(info))


def verify(key, *, compare, robot_only=False):
    _,info,_,_ = prepare(key,compare)
    verify_pair(ROOT/(key+'_verified'),info,robot_only)


def run(key, *, compare, robot_only=False):
    z,info,series,poses = prepare(key,compare)
    dest = ROOT/(key+'_verified')
    with TemporaryDirectory(dir=dest,prefix='body-') as tmp:
        work = Path(tmp)
        replay.render(work,z,info,series,poses,robot_only=robot_only)
        for path in work.iterdir():
            path.replace(dest/path.name)
    verify_pair(dest,info,robot_only)


if __name__ == '__main__':
    from willow_movie import comparison
    parser = argparse.ArgumentParser()
    parser.add_argument('key')
    parser.add_argument('--robot-only',action='store_true')
    parser.add_argument('--verify-only',action='store_true')
    args = parser.parse_args()
    (verify if args.verify_only else run)(args.key,compare=comparison,robot_only=args.robot_only)
