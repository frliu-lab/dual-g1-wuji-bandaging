"""Audit the 500 Hz left-hand energy budget and native fourth peak separately."""
from functools import partial
import hashlib
import math
import sys

import numpy as np

import cove_motion
import iris_motion
import larch_motion
import maple_motion
import willow_motion as prior
from birch_evidence import BASE, HZ, REFERENCES, ROOT, WINDOW, WINDOWS, goals, read, require

RATE = 500
# Fixed boundaries apply to both trials and both grids. The two short
# release windows and the full fourth handoff match the prior release.
EDGES = (0., 5.6, *WINDOWS[0], *WINDOWS[1], *WINDOW, 13.56, 20.70, 25.66, 32.)


def full_left(q):
    """Partition the unfiltered third difference once, including phase transitions."""
    require(q.shape == (32 * RATE + 1, 22) and np.isfinite(q).all(), 'full 32 s left hand')
    jerk = np.diff(q, n=3, axis=0) * float(RATE)**3
    power = np.mean(jerk**2, axis=1)
    total = math.fsum(power)
    require(0. < total < math.inf, 'invalid jerk energy')
    centers = (np.arange(len(jerk)) + 1.5) / RATE
    phases = []
    for a, b in zip(EDGES[:-1], EDGES[1:], strict=True):
        mask = (centers >= a) & (centers < b)
        segment = power[mask]
        phases.append(dict(start_s=a, end_exclusive_s=b, samples=len(segment),
                           rms_rad_s3=float(np.sqrt(segment.mean())),
                           fraction=math.fsum(segment) / total))
    require(sum(p['samples'] for p in phases) == len(jerk)
            and math.isclose(math.fsum(p['fraction'] for p in phases), 1., rel_tol=1.e-12),
            'incomplete left hand partition')
    return dict(hz=RATE, samples=len(jerk), joints=q.shape[1], phases=phases,
                sha256=hashlib.sha256(q.tobytes()).hexdigest(),
                rms_rad_s3=float(np.sqrt(np.mean(jerk**2))))


def audit_left(q, pair, role):
    left = full_left(q)
    stored = pair[role + '_replay']
    profile = pair[role + '_profile']
    require(left['sha256'] == stored['sha256']['left']
            and left['samples'] == profile['samples']
            and all(math.isclose(left['rms_rad_s3'], value, rel_tol=1.e-12)
                    for value in (profile['full'], stored['full_rms_rad_s3'],
                                  pair[role]['left_stats']['full'])), 'whole-hand RMS or trace')
    return left


def measure_run(case, suffix, hz, audit, pair, role, *, bind_raw=False):
    result = maple_motion.measure_run(case, suffix, hz, audit, pair, role, bind_raw=bind_raw)
    name = case + suffix
    with np.load(ROOT / (case + '_left' + suffix + '.npz'), allow_pickle=False) as packet:
        q = packet[name]
    if bind_raw:
        with np.load(ROOT / (name + '.npz'), allow_pickle=False) as raw:
            np.testing.assert_array_equal(q, raw['q'][:, 36:58], strict=True)
            np.testing.assert_allclose(raw['t'] + 5.60, np.arange(len(q))/RATE, rtol=0., atol=1.e-10)
    result['full_left'] = audit_left(q, pair, role)
    return result


def check_improvements(coarse):
    """Use instantaneous joint peak at 2 kHz and the whole record at 500 Hz."""
    require(coarse['dt_ms'] == 1000. / HZ[0], 'coarse solver clock')
    old, new = (coarse[k] for k in ('before', 'after'))
    for hand in (old, new):
        record = hand['full_left']
        impact = hand['fourth_native']
        whole = impact['whole']
        require(record['hz'] == RATE and record['samples'] == 32 * RATE - 2
                and record['joints'] == impact['joints'] == 22, 'full 500 Hz record')
        require(impact['hz'] == hand['hz'] == whole['samples'] == HZ[0]
                and (whole['start_s'], whole['end_s']) == WINDOW
                and whole['peak'] == max(x['peak'] for x in hand['jerk_rad_s3'].values()),
                'native fourth peak')
    require(0. < new['full_left']['rms_rad_s3'] < old['full_left']['rms_rad_s3'] < math.inf,
            'coarse full RMS did not decrease')
    require(0. < new['fourth_native']['whole']['peak']
            < old['fourth_native']['whole']['peak'] < math.inf,
            'coarse fourth peak did not decrease')


def check(key, write=False):
    require(key not in REFERENCES, 'need a new paired trial')
    previous = prior.check(BASE)
    out = cove_motion.replay(key, write, baseline=BASE, stage='birch', score=goals,
                             measure_one=partial(measure_run, bind_raw=write))
    for old, new in zip(previous['pairs'], out['pairs'], strict=True):
        history = {k: v for k, v in new['before'].items() if k != 'full_left'}
        require(old['after'] == history, 'different wlc3 contact trace')
    coarse, fine = out['pairs']
    check_improvements(coarse)
    # prior.check has replayed the historical comparisons against cdi0, mpm2
    # and irsf7. Apply those same limits to this trial's native measurements.
    prior.check_touch_and_peak(dict(coarse, before=previous['pairs'][0]['before']))
    cedar = read(previous['baseline'] + '_impact')
    iris_motion.check_impulse(dict(coarse, before=cedar['pairs'][0]['before']))
    require(0. <= fine['after']['index_slip']['whole_mm']
            < cedar['pairs'][1]['before']['index_slip']['whole_mm'],
            'fine left index travel reached mpm2')
    larch = read(maple_motion.BASE + '_impact')
    larch_motion.check_travel(dict(fine, before=larch['pairs'][1]['before']))
    return out


if __name__ == '__main__':
    check(sys.argv[1])
