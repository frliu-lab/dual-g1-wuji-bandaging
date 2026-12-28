"""Bind both index paths and the two first-contact impulses to one simulation."""
from functools import partial
import hashlib
import math
import sys

import numpy as np

import cove_motion
import iris_motion
import larch_motion as prior
from maple_evidence import BASE, HZ, REFERENCES, ROOT, WINDOW, goals, read, require

BOUNDS = (prior.ORIGIN, 7.10, 9.10, *WINDOW, 13.56)


def right_index_slip(path, hz, whole_mm):
    """Account for every native increment, including travel outside the fourth catch."""
    n = round((BOUNDS[-1]-BOUNDS[0])*hz)
    require(hz in HZ and path.shape == (n, 6)
            and np.isfinite(path).all() and (path >= 0.).all(), 'invalid right index path')
    slip = path[:, 1]
    total = math.fsum(slip)
    require(math.isclose(total, whole_mm, abs_tol=1.e-12, rel_tol=1.e-12),
            'right index cumulative distance mismatch')
    intervals = []
    for a, b in zip(BOUNDS[:-1], BOUNDS[1:], strict=True):
        window = slip[round((a-BOUNDS[0])*hz):round((b-BOUNDS[0])*hz)]
        intervals.append(dict(start_s=a, end_exclusive_s=b, samples=len(window),
                              path_mm=math.fsum(window)))
    require(sum(v['samples'] for v in intervals) == n, 'incomplete winding window')
    return dict(hz=hz, samples=n, whole_mm=total, intervals=intervals,
                before_fourth_mm=math.fsum(i['path_mm'] for i in intervals[:3]),
                fourth_mm=intervals[3]['path_mm'], after_fourth_mm=intervals[4]['path_mm'],
                trace_sha256=hashlib.sha256(slip.tobytes()).hexdigest())


def measure_run(case, suffix, hz, audit, pair, role, *, bind_raw=False):
    # The previous layer checks the native release and all six paths against
    # the raw simulation, the compact archives and the stored sample digests.
    result = prior.measure_run(case, suffix, hz, audit, pair, role, bind_raw=bind_raw)
    require(result['index_onset'] == pair[role+'_index_onset'], 'index impulse record mismatch')
    with np.load(ROOT/(case+'_glide.npz'), allow_pickle=False) as packet:
        path = packet[case+suffix+'_path']
    require(hashlib.sha256(path.tobytes()).hexdigest() == pair[role+'_replay']['sha256']['slip'],
            'right index samples changed')
    result['right_index_slip'] = right_index_slip(path, hz, pair[role]['path_mm'][1])
    return result


def check(key, write=False):
    require(key not in REFERENCES, 'need a new paired trial')
    previous = prior.check(BASE)
    out = cove_motion.replay(key, write, baseline=BASE, stage='maple', score=goals,
                             measure_one=partial(measure_run, bind_raw=write))
    for old, new in zip(previous['pairs'], out['pairs'], strict=True):
        require(all(old['after'][k] == new['before'][k] for k in ('index_onset','index_slip')),
                'different lrck2 contact trace')
    # prior.check(BASE) has validated both historical contact archives.
    iris = read(previous['baseline']+'_impact')
    iris_motion.check_impulse(dict(out['pairs'][0], before=iris['pairs'][0]['before']))
    prior.check_travel(dict(out['pairs'][1], before=previous['pairs'][1]['before']))
    return out


if __name__ == '__main__':
    check(sys.argv[1])
