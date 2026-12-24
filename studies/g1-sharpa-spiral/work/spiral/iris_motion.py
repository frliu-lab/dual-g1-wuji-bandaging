"""Resolve the first loaded left index sample and the next 10/20 ms at native rate."""
from functools import partial
import hashlib
import math
import sys

import numpy as np

import cove_motion
import fern_motion as prior
from iris_evidence import BASE, HZ, ROOT, WINDOW, goals, require


def onset(trace, hz, summary):
    """Measure from the native force trace without thresholding or resampling."""
    require(hz in HZ and trace.shape == (round(7.96 * hz), 6)
            and np.isfinite(trace).all(), 'native index contact trace')
    origin = 5.60
    a, b = (round((t - origin) * hz) for t in WINDOW)
    force, axial, gap = trace[:, 1:4].T
    loaded = force > 0.
    require(np.all(force >= 0.) and not loaded[a-1] and loaded[b-1],
            'invalid fourth contact endpoints or force')
    i = a + int(np.argmax(loaded[a:b]))
    require(i + hz//50 <= b and loaded[i:b].all(), 'short or interrupted fourth contact')
    # nip_sim uses a finite cylinder. A negative gap by itself may be
    # outside the cylinder ends and does not establish a load.
    require(np.all(gap[loaded] < 0.) and np.all(np.abs(axial[loaded]) < 59.),
            'force without index pad overlap')
    speed = float((gap[i-1] - gap[i]) * hz)
    event = dict(start_s=origin + i/hz, stop_exclusive_s=origin + b/hz,
                 duration_ms=1000*(b-i)/hz, approach_mm_s=speed, first_N=float(force[i]),
                 peak_N=float(force[i:b].max()))
    require(summary == dict(events=[event], recontacts=0, free_after_onset_ms=0.,
                            max_approach_mm_s=speed), 'native index touchdown mismatch')
    out = dict(hz=hz, first_index=i, start_s=event['start_s'], first_N=event['first_N'],
               approach_mm_s=speed, gap_before_mm=float(gap[i-1]), gap_at_mm=float(gap[i]),
               axial_mm=float(axial[i]), axial_mm_s=float(trace[i, 4]),
               trace_sha256=hashlib.sha256(trace.tobytes()).hexdigest())
    for ms in (10, 20):
        # Sum the actual integrator steps over [onset, onset + ms).
        window = force[i:i + ms*hz//1000]
        out[f'samples_{ms}ms'] = len(window)
        out[f'peak_{ms}ms_N'] = float(window.max())
        out[f'impulse_{ms}ms_mNs'] = math.fsum(window) * 1000. / hz
    return out


def measure_run(case, suffix, hz, audit, pair, role, *, bind_raw=False):
    result = prior.measure_run(case, suffix, hz, audit, pair, role)
    name = case + suffix
    with np.load(ROOT/(case + '_glide.npz'), allow_pickle=False) as packet:
        trace = packet[name + '_release']
        normal = packet[name + '_normal'][:, 4]
    if bind_raw:
        path = ROOT/(name + '.npz')
        with path.open('rb') as stream:
            require(hashlib.file_digest(stream, 'sha256').hexdigest() == audit['sha256'],
                    'raw contact archive mismatch')
        with np.load(path, allow_pickle=False) as raw:
            np.testing.assert_array_equal(trace, raw['release_trace'], strict=True)
    result['index_onset'] = onset(trace, hz, pair[role + '_touchdown'])
    np.testing.assert_allclose(trace[::hz//500, 1], normal, atol=1.e-10, rtol=0.)
    return result


def check_impulse(coarse):
    """A later contact within a single sample must not win on timing alone."""
    before, after = (coarse[role]['index_onset'] for role in ('before','after'))
    require(coarse['dt_ms'] == .5 and before['hz'] == after['hz'] == 2000, 'impulse clock')
    for ms in (10, 20):
        field = f'impulse_{ms}ms_mNs'
        require(0. < after[field] < before[field] < math.inf,
                f'coarse left index impulse did not drop in {ms} ms')


def check(key, write=False):
    require(key != BASE, 'need a new paired trial')
    prior.check(BASE)
    out = cove_motion.replay(key, write, baseline=BASE, stage='iris', score=goals,
                             measure_one=partial(measure_run, bind_raw=write))
    check_impulse(out['pairs'][0])
    return out


if __name__ == '__main__':
    check(sys.argv[1])
