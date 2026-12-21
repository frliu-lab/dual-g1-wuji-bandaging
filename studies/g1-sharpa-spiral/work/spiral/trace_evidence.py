"""Check the first exchange directly from solver-rate axial slip increments."""
import sys
import numpy as np
from poise_evidence import ROOT, EDGES, read, segments, high_rms, verify as prior

BASE='airway3'
FIRST=EDGES[:2]

def first_exchange(path,dt):
    intervals=segments(path,dt)
    n=round((FIRST[1]-FIRST[0])/dt)
    # Verify the total against three adjacent intervals on the same clock.
    bounds=(5.60,6.50,6.60,7.00)
    offsets=[round((t-FIRST[0])/dt) for t in bounds]
    grouped=[float(path[i:j,1].sum()) for i,j in zip(offsets,offsets[1:])]
    np.testing.assert_allclose(sum(grouped),intervals[0],atol=1.e-10)
    cumulative=np.r_[0.,np.cumsum(path[:n,1])]
    if not np.isfinite(cumulative).all() or not (np.diff(cumulative)>=0.).all():
        raise ValueError('invalid first transfer path')
    return intervals,grouped,cumulative

def contact_stats(samples,saturated,dt):
    """500 Hz pad position/force and native per-step saturation duration."""
    if (samples.shape!=(701,2) or not np.isfinite(samples).all() or
        saturated.shape!=(round(1.40/dt),) or not np.isfinite(saturated).all() or
        np.any(~np.isin(saturated,[0.,dt*1000]))):
        raise ValueError('invalid first-contact samples')
    load,h=samples.T
    active=load>.5
    if not active.any() or min(load)<0.:
        raise ValueError('no receiver')
    edges=active[1:] & active[:-1]
    pos=np.flatnonzero(active)
    return dict(start_s=float(5.6+pos[0]/500),loaded_samples=len(pos),
                uninterrupted=bool(active[pos[0]:].all()),
                first_offset_mm=float(h[pos[0]]+29.),max_abs_mm=float(abs(h[active]+29.).max()),
                mean_load_N=float(load[active].mean()),peak_N=float(load.max()),
                loaded_centre_travel_mm=float(abs(np.diff(h))[edges].sum()),
                saturated_ms=float(saturated.sum()))

def improves(pair):
    a,b=pair['before'],pair['after']
    return dict(first_index=pair['after_right_mm'][0] < pair['before_right_mm'][0],
                full_index=b['path_mm'][1]<a['path_mm'][1],
                left_high=b['left_stats']['high'] < a['left_stats']['high'],
                left_full=b['left_stats']['full'] < a['left_stats']['full'],
                gap=b['gap_mm']>a['gap_mm'],
                left_index=b['path_mm'][4]<.21 and b['index']['third_mm']<=.001,
                total=sum(b['path_mm'])<sum(a['path_mm']),
                axial=b['drift_mm']<2.90,
                tension=.11<b['min_N'] and b['p01_N']>.12 and b['max_N']<=.85 and b['std_N']<.130)

def verify(key):
    prior(key)
    doc=read(key+'_trace')
    if (doc['baseline']!=BASE or doc['case']!=key or not doc['passed']
            or tuple(doc['edges_s'])!=EDGES or len(doc['pairs'])!=2):
        raise ValueError('unverified pair')
    for i,(suffix,step) in enumerate((('',.5),('Half',.25))):
        pair=doc['pairs'][i]
        for role,group in (('before',BASE),('after',key)):
            name=group+suffix
            report=read(group+'_poise')
            src=report['pairs'][i]
            row=pair[role]
            if not (report['passed'] and report['case']==group and all(src['gates'].values())
                    and src['after']==row and pair['dt_ms']==src['dt_ms']==step):
                raise ValueError('unmatched prior comparison')
            with np.load(ROOT/(group+'_poise.npz')) as packet:
                path=packet[name+'_slip']
                bins,partial,cumulative=first_exchange(path,step*.001)
                np.testing.assert_allclose(path.sum(0),row['path_mm'])
                np.testing.assert_allclose(bins,pair[role+'_right_mm'])
                np.testing.assert_allclose(partial,pair[role+'_split_mm'])
                np.testing.assert_allclose(cumulative[-1],bins[0])
            with np.load(ROOT/(key+'_trace.npz')) as detail:
                contact=contact_stats(detail[name+'_load_h'],detail[name+'_duration'],step*.001)
                if contact!=pair[role+'_contact'] or not contact['uninterrupted']:
                    raise ValueError('first contact continuity')
            with np.load(ROOT/(group+'_left'+suffix+'.npz')) as data:
                np.testing.assert_allclose(high_rms(data[name]),row['left_stats']['high'])
            gap=read(name+'_reservegap')
            if not (gap['clear'] and gap['sha256']==row['sha256'] and gap['min_mm']==row['gap_mm']):
                raise ValueError('thumb mesh mismatch')
            print(name,'first / all right mm, left >25 Hz, gap mm',
                  np.round([bins[0],row['path_mm'][1],row['left_stats']['high'],row['gap_mm']],6))
        tests=improves(pair)
        if tests!=pair['gates'] or not all(tests.values()):
            raise ValueError('paired first exchange')

if __name__=='__main__':
    verify(sys.argv[1])
