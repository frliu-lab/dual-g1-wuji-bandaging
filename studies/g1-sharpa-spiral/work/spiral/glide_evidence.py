"""Replay withdrawal diagnostics using the compressed arrays and NumPy only."""
from pathlib import Path
import json
import sys
import numpy as np

WORK = Path(__file__).resolve().parents[2]/'outputs/video_retarget/feed'

def unload(trace, dt):
    """Integrate all normal loads, including soft contact in the release windows."""
    if (dt not in (.0005,.00025) or trace.shape != (round(7.96/dt),6)
            or not np.isfinite(trace).all()):
        raise ValueError('invalid release trace')
    grip, force, h, gap, axial_speed, ratio = trace.T
    if min(grip.min(),force.min(),ratio.min()) < 0. or max(grip.max(),ratio.max()) > 1.:
        raise ValueError('unphysical contact trace')
    intervals = np.flatnonzero(np.diff(np.r_[False,grip==0.,False])).reshape(-1,2)
    if len(intervals)!=2:
        raise ValueError('release count')
    results = []
    for expected,(i,j) in zip((.84,4.84),intervals):
        if abs(i*dt-expected) > .01 or (j-i)*dt < .30:
            raise ValueError('release gate')
        stop = (i+j)//2
        steps = np.arange(i,stop)
        hit = steps[force[steps]>0.]
        last = int(hit[-1])+1 if len(hit) else i
        # Require physical radial clearance while still within the finite reel.
        # Rim exit alone must not count as the end of drag.
        rim = steps[np.abs(h[steps])>=59.]
        if not len(rim):
            raise ValueError('no axial departure')
        edge = int(rim[0])
        prev = trace[max(i-1,last-1)]
        results.append(dict(
            start_s=5.6+int(i)*dt, duration_ms=1000*dt*len(hit),
            off_s=5.6+dt*last, last_loaded_h_mm=float(prev[2]),
            free_before_rim_ms=1000*dt*(edge-last),
            radial_gap_at_rim_mm=float(gap[edge]),
            contact_motion_mm=float(np.abs(axial_speed[hit]).sum()*dt),
            saturated_mm=float(np.abs(axial_speed[hit][ratio[hit]<.999]).sum()*dt),
            force_weighted_Nmm=float(np.dot(force[hit],np.abs(axial_speed[hit]))*dt),
            impulse_Nms=float(force[hit].sum()*dt*1000)))
    return results

def check(key):
    report = json.loads((WORK/(key+'_glide.json')).read_text())
    if (report['case']!=key or not report['passed'] or report['baseline']!='velvet2'
            or [p['dt_ms'] for p in report['pairs']]!=[.5,.25]):
        raise ValueError('paired data')
    with np.load(WORK/(key+'_glide.npz')) as bundle:
        for j,pair in enumerate(report['pairs']):
            if not pair['gates'] or not all(pair['gates'].values()):
                raise ValueError('release comparison')
            suffix = 'Half' if j else ''
            name = key+suffix
            dt = pair['dt_ms']*.001
            measured = unload(bundle[name+'_release'],dt)
            for event,ref in zip(measured,pair['after']['release_detail'],strict=True):
                for k,v in event.items():
                    np.testing.assert_allclose(v,ref[k],rtol=1.e-9,atol=1.e-10)
            for phase,stem in [('before','velvet2'), ('after',key)]:
                k = stem+suffix
                row = pair[phase]
                f = bundle[k+'_force']
                if len(f)!=round(7.96/dt) or not np.isfinite(f).all():
                    raise ValueError('force samples')
                np.testing.assert_allclose([f.min(),np.quantile(f,.01),f.max(),f.std()],
                    [row[x] for x in ('min_N','p01_N','max_N','winding_std_N')])
                normal = bundle[k+'_normal'][:,4]
                h = bundle[k+'_offset_mm'][:,4]
                free = bundle[k+'_grip']==0.
                events = np.flatnonzero(np.diff(np.r_[False,free,False])).reshape(-1,2)
                for (i,end), ref in zip(events,row['drag']['events'][::2],strict=True):
                    sl = slice(i-1,(i+end)//2+1)
                    low = np.minimum(normal[sl][1:],normal[sl][:-1])
                    move = np.abs(np.diff(h[sl]))
                    mask = low>0
                    np.testing.assert_allclose([move[mask].sum(),move[mask&(low<=.5)].sum(),2*mask.sum()],
                        [ref[x] for x in ('path_mm','weak_mm','contact_ms')],atol=1.e-9)
                np.testing.assert_allclose(bundle[k+'_path'].sum(axis=0),row['path_by_pad_mm'])
                print(k,'release mm',row['drag']['release_mm'],'tension floor',f.min())

if __name__=='__main__':
    check(sys.argv[1])

