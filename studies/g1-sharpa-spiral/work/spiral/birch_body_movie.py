"""Attach the measured post-cut motion to both continuous 32 s replays."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from birch_evidence import read, require
from birch_body import FOLLOW
from willow_body_movie import ROOT, prepare as body_inputs, reach_trace, replay, verify_pair


def follow_trace(series, follow):
    """Recover 300 ms torso travel from the displayed 500 Hz angle histories."""
    require((follow['start_s'],follow['end_s']) == FOLLOW and follow['windows'] == 5351,
            'post-cut window')
    record = reach_trace(series, follow)
    angles = series[record['first_tick']:record['last_tick']+1,[7,4,3,0]]
    distance = np.r_[0.,np.linalg.norm(np.diff(angles,axis=0),axis=1).cumsum()]
    windows = distance[150:] - distance[:-150]
    np.testing.assert_allclose(windows.min(),follow['min_window_travel_deg'],atol=1.e-7,rtol=0.)
    require(len(windows)==follow['windows'] and windows.min()>0. and follow['min_window_travel_deg']>0.,
            'torso stopped after cut')
    return dict(record,window_ms=300,windows=len(windows),min_travel_deg=follow['min_window_travel_deg'])


def prepare(key, compare):
    z,info,series,poses = body_inputs(key,compare)
    fine = read(key+'_body')['pairs'][1]
    require(fine['case']==key+'Half' and fine['sha256']==info['simulation_sha256'],
            'post-cut simulation identity')
    info['postcut_motion'] = follow_trace(series, fine['follow'])
    return z,info,series,poses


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
    from birch_movie import comparison
    parser = argparse.ArgumentParser()
    parser.add_argument('key')
    parser.add_argument('--robot-only',action='store_true')
    parser.add_argument('--verify-only',action='store_true')
    args = parser.parse_args()
    (verify if args.verify_only else run)(args.key,compare=comparison,robot_only=args.robot_only)
