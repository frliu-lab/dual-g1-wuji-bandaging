"""Paired trajectory checks using only archived data and NumPy."""
import json
import sys
import numpy as np
from handoff_evidence import ROOT, check
from reserve_evidence import metrics, landing
from shift_evidence import index_metrics

BASE = 'floatin4'
EDGES = (5.60, 7., 9., 11., 13.56)

def segments(path, dt):
    if dt not in (.0005, .00025) or path.shape != (round(7.96/dt), 6):
        raise ValueError('incorrect step or truncated winding')
    if not np.isfinite(path).all() or (path < 0.).any():
        raise ValueError('invalid axial motion')
    ix = [round((t - EDGES[0])/dt) for t in EDGES]
    values = [float(path[i:j, 1].sum()) for i,j in zip(ix, ix[1:])]
    np.testing.assert_allclose(sum(values), path[:,1].sum(), atol=1.e-11)
    return values

def high_rms(q,window=None):
    # Independent cross-check by inverse transform in joint space.
    if q.shape != (16001,22) or not np.isfinite(q).all():
        raise ValueError('left joint record')
    j = np.diff(q, n=3, axis=0) * 500**3
    band = np.fft.rfft(j, axis=0)
    band[np.fft.rfftfreq(len(j), .002) <= 25.] = 0.
    signal = np.fft.irfft(band, n=len(j), axis=0)
    if window is not None:
        # Keep the full-record DFT. Select times after the inverse transform.
        start,stop = window
        if not 0. <= start < stop <= 32.:
            raise ValueError('invalid time interval')
        clock = (np.arange(len(signal))+1.5)*.002
        signal = signal[(clock>=start)&(clock<stop)]
        if not len(signal):
            raise ValueError('empty time interval')
    return float(np.sqrt(np.mean(signal**2)))

def improves(a,b):
    u,v = a['left_stats'],b['left_stats']
    return dict(right_index=b['path_mm'][1] < a['path_mm'][1],
                total=sum(b['path_mm']) < sum(a['path_mm']),
                left_fast=v['high'] < u['high'], left_full=v['full'] < u['full'],
                thumb_min=b['gap_mm'] > a['gap_mm'],
                left_index=b['path_mm'][4] < .21 and b['index']['third_mm'] <= .001,
                drag=b['index']['travel_mm'] < .65,
                axial=b['drift_mm'] < 2.90,
                tension=b['min_N'] > .11 and b['p01_N'] > .12
                        and b['max_N'] <= .85 and b['std_N'] < .130)

def read(name):
    return json.loads((ROOT/(name+'.json')).read_text())

def verify(key):
    check(key,baseline=BASE,stage='poise')
    info = read(key+'_poise')
    if tuple(info['edges_s']) != EDGES:
        raise ValueError('incorrect event windows')
    with np.load(ROOT/(key+'_poise.npz')) as pack:
        for i,suffix in enumerate(('', 'Half')):
            pair = info['pairs'][i]
            dt = pair['dt_ms']*.001
            for run,role in ((BASE,'before'),(key,'after')):
                name = run+suffix
                row = pair[role]
                prior = read(run+'_shift')
                if not (prior['passed'] and all(prior['pairs'][i]['gates'].values()) and
                        prior['pairs'][i]['after'] == row):
                    raise ValueError('prior comparison or mismatched run')
                gap = read(name+'_reservegap')
                if not (gap['clear'] and gap['frames']==16001 and gap['frames_intersecting']==0
                        and gap['min_mm']==row['gap_mm'] and gap['sha256']==row['sha256']
                        and gap['window_check']['min_mm']==row['window_mm']):
                    raise ValueError('thumb surface record')
                with np.load(ROOT/(run+'_left'+suffix+'.npz')) as left:
                    q = left[name]
                    np.testing.assert_array_equal(q[::20], pack[name+'_q25'][:,22:])
                    for k,val in metrics(q).items():
                        np.testing.assert_allclose(val,row['left_stats'][k],rtol=1.e-9)
                    np.testing.assert_allclose(high_rms(q),row['left_stats']['high'],rtol=1.e-9)
                    if landing(left[name+'_landing']) != row['landing']:
                        raise ValueError('table contact')
                path = pack[name+'_slip']
                np.testing.assert_allclose(segments(path,dt), pair[role+'_right_mm'],rtol=1.e-10)
                with np.load(ROOT/(run+'_glide.npz')) as log:
                    np.testing.assert_array_equal(path,log[name+'_path'])
                    for k,val in index_metrics(path,log[name+'_release'],dt).items():
                        np.testing.assert_allclose(val,row['index'][k],rtol=1.e-10)
                print(name,'right/left (mm)',np.round(path.sum(0)[[1,4]],6),
                      'left >25 Hz',round(row['left_stats']['high'],4),'gap (mm)',round(gap['min_mm'],6))
            gates = improves(pair['before'],pair['after'])
            if not all(gates.values()) or gates != pair['gates']:
                raise ValueError('paired improvement')

if __name__ == '__main__':
    verify(sys.argv[1])
