"""Matched longitudinal slip, load and jerk checks over two complete simulated trials."""
import json
import sys
import numpy as np
from axis_check import profile, read
from feather_check import verify as check_feather, supplement
from nip_release import load_pair, folder, require
from winding_support import TransferSupport
from velvet_evidence import check

def improves(prior, before, after):
    a, b = before['motion']['left'], after['motion']['left']
    return dict(
        third=after['left_index_intervals_mm'][2] < min(.6, prior['left_index_intervals_mm'][2],
                                                       before['left_index_intervals_mm'][2]),
        left=after['path_by_pad_mm'][4] < before['path_by_pad_mm'][4],
        all_pads=after['axial_path_mm'] < before['axial_path_mm'],
        peak=after['max_drift_mm'] < before['max_drift_mm'],
        jerk_25=b['rms_jerk_rad_s3'] < a['rms_jerk_rad_s3'],
        jerk_500=b['raw_500Hz_jerk_rad_s3'] < a['raw_500Hz_jerk_rad_s3'],
        jerk_10hz_filter=b['filtered_jerk_rad_s3'] < a['filtered_jerk_rad_s3'],
        tension_floor=after['min_N'] >= .10 and after['p01_N'] >= .12,
        tension_peak=after['max_N'] <= .85,
        tension_std=after['winding_std_N'] <= before['winding_std_N']*1.02,
    )

def trace(name, bundle):
    row = profile(name,bundle)
    supplement(name,row,bundle)
    with np.load(folder/(name+'.npz')) as z:
        q = z['q'][:,36:58]
        require(q.shape==(16001,22) and np.isfinite(q).all(),'left hand samples')
        bundle[name+'_visible'] = q[::20]
        bundle[name+'_jerk2'] = np.mean((np.diff(q,3,axis=0)*500**3)**2,axis=1)
        bundle[name+'_peak'] = z['slip_event']
        row['peak_time_s'], row['peak_digit'], row['peak_load_N'], _ = z['slip_event'].tolist()
    return row

def verify(key):
    current = check_feather(key)
    load_pair('petal1')
    ref = read('petal1_feather')
    require(ref['passed'] and ref['case']=='petal1' and current['passed'],'unverified comparison')
    def fixed(c):
        return {k:v for k,v in c.items() if k not in TransferSupport.names}
    require(fixed(current['config'])==fixed(ref['config']),'different references or physics')
    report = dict(case=key,baseline='petal1',config=current['config'],bins_s=ref['bins_s'],pairs=[],passed=True)
    data = {}
    for j,suffix in enumerate(('', 'Half')):
        before = trace('petal1'+suffix,data)
        after = trace(key+suffix,data)
        old = ref['pairs'][j]
        pair = current['pairs'][j]
        require(before['sha256']==old['after']['sha256'] and after['sha256']==pair['after']['sha256']
                and old['before']['sha256']==pair['before']['sha256'],'trial mismatch')
        after['hand_hull_mm'] = pair['after']['hand_hull_mm']
        gates = improves(pair['before'],before,after)
        gates['feather'] = all(pair['gates'].values())
        report['pairs'].append(dict(dt_ms=pair['dt_ms'],before=before,after=after,gates=gates))
        report['passed'] &= all(gates.values())
        print(key+suffix,'failed',[k for k,v in gates.items() if not v])
    (folder/(key+'_velvet.json')).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    require(report['passed'],'slip, axial deviation, jerk and tension')
    np.savez_compressed(folder/(key+'_soft.npz'),**data)
    check(key)
    return report

if __name__ == '__main__':
    verify(sys.argv[1])

