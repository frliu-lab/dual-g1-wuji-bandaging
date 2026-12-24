"""Cross-check 500 Hz RMS over the continuous run and within the marked handoffs."""
import hashlib
import sys

import numpy as np

import cove_motion as prior
from reed_evidence import BASE, ROOT, WINDOW, WINDOWS, goals, require


def left_rms(q):
    require(q.shape == (16001, 22) and np.isfinite(q).all(), 'complete 500 Hz left hand')
    # Difference only once over the full run, including the margins of each
    # interval. A third difference lies at i + 1.5 samples.
    j = np.diff(q, n=3, axis=0) * 500.**3
    t = (np.arange(len(j)) + 1.5) / 500
    power = (j*j).sum(axis=1)
    total = float(power.sum())
    require(0. < total < np.inf, 'invalid motion energy')
    out = dict(hz=500, samples=len(power), joints=22,
               rms_rad_s3=float(np.sqrt(total/j.size)), windows=[])
    for start, end in (*WINDOWS, WINDOW):
        keep = (t >= start) & (t < end)
        x = j[keep]
        out['windows'].append(dict(start_s=start, end_s=end, samples=len(x),
                                   rms=float(np.sqrt(np.mean(x*x))), peak=float(np.max(np.abs(x))),
                                   energy_share=float(power[keep].sum()/total)))
    return out


def measure_run(case, suffix, hz, audit, pair, role):
    result = prior.measure_run(case, suffix, hz, audit, pair, role)
    with np.load(ROOT/(case + '_left' + suffix + '.npz'), allow_pickle=False) as data:
        q = data[case + suffix]
    require(hashlib.sha256(q.tobytes()).hexdigest() == pair[role + '_replay']['sha256']['left'],
            'left joint data')
    stats = left_rms(q)
    np.testing.assert_allclose(stats['rms_rad_s3'], pair[role]['left_stats']['full'],
                               rtol=1.e-12, atol=0.)
    events = (*pair[role + '_release']['common'], pair[role + '_fourth'])
    for item, target in zip(stats['windows'], events, strict=True):
        np.testing.assert_allclose([item['rms'], item['peak']], [target['rms'], target['peak']],
                                   rtol=1.e-12, atol=0.)
    result['left_jerk'] = stats
    return result


def check(key, write=False):
    require(key != BASE, 'need a new paired trial')
    prior.check(BASE)
    return prior.replay(key, write, baseline=BASE, stage='reed', score=goals, measure_one=measure_run)


if __name__ == '__main__':
    check(sys.argv[1])
