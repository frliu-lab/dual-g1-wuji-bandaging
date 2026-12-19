"""Reproduce handoff statistics and left hand jerk independently with NumPy."""
from pathlib import Path
import json
import sys
import numpy as np

root = Path(__file__).resolve().parents[2]/'outputs/video_retarget/feed'

def rms_visible(q):
    if q.shape != (801,22) or not np.isfinite(q).all():
        raise ValueError('Expected 32 s of actual finger positions at 25 Hz')
    return float(np.sqrt(np.mean(np.diff(q,3,axis=0)**2))*25**3)

def third_contact(offset, normal, scale):
    """500 Hz sensitivity to load thresholds. Includes rolling and pad deformation."""
    window = slice(1700,2700)  # 9 to 11 s measured from the start of the clip
    distance = np.abs(np.diff(offset[window,4]))
    f = normal[window,4]
    low = np.minimum(f[1:],f[:-1])
    saturated = scale[window][1:] < .999
    paths = [float(distance[(low>cut)&saturated].sum()) for cut in (0.,.2,.3,.4,.5)]
    weighted = float(np.sum(distance[saturated]*low[saturated]))
    return paths, weighted

def check(key):
    report = json.loads((root/(key+'_velvet.json')).read_text())
    if (not report['passed'] or report['case'] != key or report['baseline'] != 'petal1'
            or [p['dt_ms'] for p in report['pairs']] != [.5,.25]):
        raise ValueError('Expected matched step sizes')
    with np.load(root/(key+'_soft.npz')) as data:
        for j,pair in enumerate(report['pairs']):
            if not pair['gates'] or not all(pair['gates'].values()):
                raise ValueError('Invalid gates')
            for phase,stem in [('before','petal1'),('after',key)]:
                k = stem+('Half' if j else '')
                row = pair[phase]
                path = data[k+'_path']
                f = data[k+'_force']
                n = 15920*(j+1)
                if path.shape != (n,6) or f.shape != (n,) or not np.isfinite(path).all() or path.min() < 0:
                    raise ValueError('Invalid trace')
                edges = np.array([2800,6800,10800,13300])*(j+1)
                np.testing.assert_allclose([v.sum() for v in np.split(path[:,4],edges)],row['left_index_intervals_mm'])
                np.testing.assert_allclose([f.min(), np.quantile(f,.01),f.std(),f.max(),path[:,4].sum(),path.sum()],
                    [row['min_N'],row['p01_N'],row['winding_std_N'],row['max_N'],row['path_by_pad_mm'][4],row['axial_path_mm']])
                a = row['motion']['left']
                raw = data[k+'_jerk2']
                if raw.shape != (15998,) or not np.isfinite(raw).all() or raw.min() < 0:
                    raise ValueError('Invalid jerk energy')
                np.testing.assert_allclose(np.sqrt(raw.mean()),a['raw_500Hz_jerk_rad_s3'])
                np.testing.assert_allclose(rms_visible(data[k+'_visible']),a['rms_jerk_rad_s3'])
                loaded = data[k+'_normal'] > .5
                np.testing.assert_allclose(np.max(np.abs(data[k+'_offset_mm'])*loaded),row['winding_500hz_max_mm'])
                event = data[k+'_peak']
                np.testing.assert_allclose(event[3],row['max_drift_mm'])
                if event[2] <= .5 or not 5.6 <= event[0] < 13.56 or not 0 <= event[1] < 6:
                    raise ValueError('Invalid peak contact')
                print(k, 'handoff 3, mm',row['left_index_intervals_mm'][2],'jerk',np.sqrt(raw.mean()))
                paths,weighted = third_contact(data[k+'_offset_mm'],data[k+'_normal'],data[k+'_factor'])
                print(k,'pad motion at 0/.2/.3/.4/.5 N, mm',np.round(paths,4),'load weighted N mm',round(weighted,5))

if __name__ == '__main__':
    check(sys.argv[1])

