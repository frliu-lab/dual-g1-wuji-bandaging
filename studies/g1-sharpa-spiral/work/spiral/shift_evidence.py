"""Independent paired comparison. Needs the two archived control records and NumPy."""
import json, sys
import numpy as np
from handoff_evidence import ROOT, FIXED, check, energy, jerk
from glide_evidence import unload
from reserve_evidence import metrics, landing

BASE='restpad0'

def index_metrics(slip,trace,dt):
    n=round(7.96/dt)
    if slip.shape!=(n,6) or not np.isfinite(slip).all() or (slip<0).any():
        raise ValueError('invalid friction trace')
    # Count actual integration steps on a common elapsed-time clock.
    intervals=[]
    for start,end in ((5.6,7.),(7.,9.),(9.,FIXED[0]),FIXED,(FIXED[1],13.56)):
        i,j=[round((t-5.6)/dt) for t in (start,end)]
        intervals.append(float(slip[i:j,4].sum()))
    np.testing.assert_allclose(sum(intervals),slip[:,4].sum(),rtol=1e-10)
    final=unload(trace,dt)[1]
    return dict(segments_mm=intervals,third_mm=intervals[3],
                travel_mm=final['contact_motion_mm'],duration_ms=final['duration_ms'],
                impulse_Nms=final['impulse_Nms'],rim_clearance_ms=final['free_before_rim_ms'])

def improves(a,b):
    lhs,rhs=a['index'],b['index']
    tests={k:b[k][1]<a[k][1] for k in ('fixed_500','fixed_25','third_10hz')}
    tests.update(full_gap=b['gap_mm']>a['gap_mm'],third_gap=b['window_mm']>a['window_mm'],
                 loaded_index=b['path_mm'][4]<a['path_mm'][4],
                 third_slip=rhs['third_mm']<lhs['third_mm'],
                 third_release=rhs['travel_mm']<lhs['travel_mm'],
                 total_slip=sum(b['path_mm'])<=sum(a['path_mm']),
                 low_offset=b['drift_mm']<2.90,
                 winding=b['min_N']>.10 and b['max_N']<=.85 and b['std_N']<=a['std_N']*1.02)
    return tests

def verify(key):
    check(key,baseline=BASE,stage='shift')
    doc=json.loads((ROOT/(key+'_shift.json')).read_text())
    with np.load(ROOT/(key+'_shift.npz')) as pack:
        for suffix,pair in zip(('','Half'),doc['pairs'],strict=True):
            for stem,phase in ((BASE,'before'),(key,'after')):
                name=stem+suffix
                row=pair[phase]
                with np.load(ROOT/(stem+'_left'+suffix+'.npz')) as left:
                    q=left[name]
                    measured=metrics(q)
                    for k,v in measured.items():
                        np.testing.assert_allclose(v,row['left_stats'][k],rtol=1.e-10)
                    if landing(left[name+'_landing'])!=row['landing']:
                        raise ValueError('table contact')
                    for hz in (25,500):
                        data=q[::500//hz]
                        value=jerk(energy(np.tile(data,(1,2)),hz),hz,FIXED)[1]
                        np.testing.assert_allclose(value,row['fixed_'+str(hz)][1],rtol=1.e-10)
                gap=json.loads((ROOT/(name+'_reservegap.json')).read_text())
                if not (gap['clear'] and gap['sha256']==row['sha256'] and
                        gap['frames']==16001 and gap['min_mm']==row['gap_mm'] and
                        gap['window_check']['min_mm']==row['window_mm']):
                    raise ValueError('gap record')
                with np.load(ROOT/(stem+'_glide.npz')) as source:
                    np.testing.assert_array_equal(pack[name+'_slip'],source[name+'_path'])
                    data=index_metrics(pack[name+'_slip'],source[name+'_release'],pair['dt_ms']*.001)
                    for field,v in data.items():
                        np.testing.assert_allclose(v,row['index'][field],rtol=1.e-10)
                print(name,'left RMS, index slip, third slip and release (mm)',
                      row['fixed_500'][1],row['path_mm'][4],data['third_mm'],data['travel_mm'])
            if not all(improves(pair['before'],pair['after']).values()):
                raise ValueError('third transfer comparison')

if __name__=='__main__':verify(sys.argv[1])

