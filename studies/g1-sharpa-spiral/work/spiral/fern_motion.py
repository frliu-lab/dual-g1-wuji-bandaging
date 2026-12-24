"""Recompute the full native fourth handoff, including both sides of the early spike."""
import hashlib
import sys

import numpy as np

import cove_motion
import reed_motion as prior
from catch_evidence import SAMPLES
from fern_evidence import BASE, HZ, ROOT, WINDOW, goals, require


def fourth_profile(q, hz):
    """Resolve 11.70–12.70 s without phase shifts from one-sided differencing."""
    require(hz in HZ and q.shape == (round((SAMPLES[1]-SAMPLES[0])*hz), 22)
            and np.isfinite(q).all(), 'native fourth handoff')
    jerk = np.abs(np.diff(q, n=3, axis=0))*float(hz)**3
    t = SAMPLES[0] + (np.arange(len(jerk)) + 1.5)/hz

    def stats(a, b):
        keep = (a <= t) & (t < b)
        x = jerk[keep]
        require(x.shape == (round((b-a)*hz), 22), 'incomplete handoff interval')
        i, j = np.unravel_index(x.argmax(), x.shape)
        return dict(start_s=a, end_s=b, samples=len(x), peak=float(x[i,j]),
                    time_s=float(t[keep][i]), joint=36+int(j),
                    rms=float(np.sqrt(np.mean(x*x))))

    # The old middle-finger probe occupies only the central bin. Recompute
    # the maxima over *all* 22 joints, before and after it as well.
    edges = (WINDOW[0], 11.925, 11.987, WINDOW[1])
    bins = [stats(a, b) for a, b in zip(edges, edges[1:])]
    whole = stats(*WINDOW)
    require(sum(x['samples'] for x in bins) == whole['samples'] == hz
            and max(x['peak'] for x in bins) == whole['peak'], 'handoff coverage')
    return dict(hz=hz, joints=22, whole=whole, bins=bins)


def exchange_gap(history, hz, whole_mm):
    """Measure the fourth handoff itself even if the global minimum moved earlier."""
    from bower_surface import GEOMS, Boxes, mesh, scan, transforms, build
    require(hz in HZ and history.shape==(round((SAMPLES[1]-SAMPLES[0])*hz),22)
            and np.isfinite(history).all(), 'invalid native handoff for clearance')
    m = build('bare')
    ids = [m.geom(g).id for g in GEOMS]
    a, b = (Boxes(*mesh(m,g)) for g in ids)
    offset = round((WINDOW[0]-SAMPLES[0])*hz)
    n = round((WINDOW[1]-WINDOW[0])*hz)
    q = np.tile(m.qpos0,(n,1))
    q[:,29:31] = history[offset:offset+n,:2]
    rot,x = transforms(m,q,ids)
    R = rot[:,0].transpose(0,2,1)@rot[:,1]
    t = np.einsum('ni,nij->nj',x[:,0]-x[:,1],rot[:,1])
    # First find a strict upper bound from the common samples, then
    # include all intervening poses when checking for a smaller distance.
    stride = hz//500
    common, _, _, _ = scan(a,b,R[::stride],t[::stride],.000080)
    radius = common.min()+1.e-7
    v,faces,crossings,_ = scan(a,b,R,t,radius)
    k = int(v.argmin())
    require(0. < v[k] < radius and not crossings and faces[k].min() >= 0
            and v[k]*1.e3 >= whole_mm-1.e-10, 'invalid exchange gap')
    np.testing.assert_allclose(v[::stride].min(),common.min(),atol=1.e-12,rtol=0.)
    return dict(hz=hz, samples=n, min_mm=float(v[k]*1.e3), time_s=WINDOW[0]+k/hz,
                common_mm=float(common.min()*1.e3),faces=faces[k].tolist())


def measure_run(case, suffix, hz, audit, pair, role):
    result = prior.measure_run(case, suffix, hz, audit, pair, role)
    name = case + suffix
    with np.load(ROOT/(case+'_catch.npz'), allow_pickle=False) as raw:
        q = raw[name]
    require(hashlib.sha256(q.tobytes()).hexdigest() == pair[role+'_replay']['sha256']['fourth'],
            'native fourth trajectory')
    with np.load(ROOT/(case+'_left'+suffix+'.npz'), allow_pickle=False) as packet:
        shared = packet[name][round(SAMPLES[0]*500):round(SAMPLES[1]*500)]
    np.testing.assert_array_equal(q[::hz//500], shared, strict=True)
    profile = fourth_profile(q, hz)
    reference = pair[role+'_native']
    require(all(profile['whole'][field] == reference[field]
                for field in ('joint', 'time_s', 'peak', 'rms')), 'native peak or RMS mismatch')
    result['fourth_native'] = profile
    result['exchange_gap'] = exchange_gap(q, hz, result['thumb_palm']['min_mm'])
    return result


def check(key, write=False):
    require(key != BASE, 'need a new paired trial')
    prior.check(BASE)
    return cove_motion.replay(key, write, baseline=BASE, stage='fern',
                              score=goals, measure_one=measure_run)


if __name__ == '__main__':
    check(sys.argv[1])
