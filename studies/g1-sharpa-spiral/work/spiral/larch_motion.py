"""Recompute native left index slip, touchdown impulses and ungated axial travel."""
from functools import partial
import hashlib
import math
import sys

import numpy as np

import cove_motion
import iris_motion as prior
from larch_evidence import BASE, HZ, REFERENCES, ROOT, WINDOW, goals, require

ORIGIN = 5.60
TRAVEL_WINDOW = (11.920, 11.970)
MEAN_WINDOW = (11.940, 11.942)


def index_slip(trace, path, hz, whole_mm):
    """Each distance increment covers [t,t+dt). Preserve every solver step."""
    require(hz in HZ and trace.shape == path.shape == (round(7.96*hz), 6)
            and np.isfinite(trace).all() and np.isfinite(path).all()
            and (path >= 0.).all(), 'invalid native slip data')
    normal, speed, factor = trace[:, (1, 4, 5)].T
    require((normal >= 0.).all() and (factor >= 0.).all() and (factor <= 1.).all(),
            'invalid pad force or friction factor')
    # Independently reproduce nip_sim's load and axial saturation tests.
    active = (normal > .5) & (factor < .999)
    distance = np.abs(speed) / hz
    np.testing.assert_allclose(path[:, 4], distance*active, atol=1.e-14, rtol=1.e-12)
    slip = path[:, 4]
    total = math.fsum(slip)
    require(math.isclose(total, whole_mm, abs_tol=1.e-12, rel_tol=1.e-12),
            'cumulative left index slip mismatch')

    def span(bounds):
        return slice(*(round((t-ORIGIN)*hz) for t in bounds))

    fourth, travel, mean = map(span, (WINDOW, TRAVEL_WINDOW, MEAN_WINDOW))
    return dict(hz=hz, samples=len(slip), whole_mm=total,
                before_fourth_mm=math.fsum(slip[:fourth.start]),
                fourth_mm=math.fsum(slip[fourth]),
                after_fourth_mm=math.fsum(slip[fourth.stop:]),
                saturated_ms=int(active.sum())*1000./hz,
                fourth_saturated_ms=int(active[fourth].sum())*1000./hz,
                ungated_window_s=list(TRAVEL_WINDOW), ungated_path_mm=math.fsum(distance[travel]),
                mean_window_s=list(MEAN_WINDOW), mean_abs_axial_mm_s=float(np.abs(speed[mean]).mean()),
                mean_normal_N=float(normal[mean].mean()))


def measure_run(case, suffix, hz, audit, pair, role, *, bind_raw=False):
    result = prior.measure_run(case, suffix, hz, audit, pair, role, bind_raw=bind_raw)
    name = case + suffix
    with np.load(ROOT/(case+'_glide.npz'), allow_pickle=False) as glide, \
            np.load(ROOT/(case+'_poise.npz'), allow_pickle=False) as poise:
        trace, path = glide[name+'_release'], glide[name+'_path']
        np.testing.assert_array_equal(path, poise[name+'_slip'], strict=True)
    require(hashlib.sha256(path.tobytes()).hexdigest() == pair[role+'_replay']['sha256']['slip'],
            'slip trace digest')
    if bind_raw:
        with np.load(ROOT/(name+'.npz'), allow_pickle=False) as raw:
            require(raw['dt'].item() == 1./hz, 'raw slip clock')
            np.testing.assert_array_equal(path, raw['slip_log'][:, 0], strict=True)
            np.testing.assert_allclose(raw['force_stats'][:, 0], ORIGIN + np.arange(len(path))/hz,
                                       atol=1.e-10, rtol=0.)
    result['index_slip'] = index_slip(trace, path, hz, pair[role]['path_mm'][4])
    return result


def check_travel(fine):
    """Reject a smaller tally caused only by crossing the load threshold."""
    old, new = (fine[r]['index_slip'] for r in ('before','after'))
    require(fine['dt_ms'] == .25 and old['hz'] == new['hz'] == 4000, 'fine travel clock')
    for field in ('fourth_mm','ungated_path_mm','mean_abs_axial_mm_s'):
        require(0. <= new[field] < old[field] < math.inf, 'no fine improvement in ' + field)


def check(key, write=False):
    require(key not in REFERENCES, 'need a new paired trial')
    earlier = prior.check(BASE)
    out = cove_motion.replay(key, write, baseline=BASE, stage='larch', score=goals,
                             measure_one=partial(measure_run, bind_raw=write))
    for old, new in zip(earlier['pairs'], out['pairs'], strict=True):
        require(old['after']['index_onset'] == new['before']['index_onset'],
                'different irsf7 index onset')
    # Retain the 10 ms and 20 ms coarse impulse ceilings set by fnqg1.
    prior.check_impulse(dict(out['pairs'][0], before=earlier['pairs'][0]['before']))
    check_travel(out['pairs'][1])
    return out


if __name__ == '__main__':
    check(sys.argv[1])
