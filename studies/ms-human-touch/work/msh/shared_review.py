"""Check EPL tendon continuity and compare motion on the two solver clocks."""
import hashlib
import json

import numpy as np
import mujoco as mj
from scipy.ndimage import gaussian_filter1d

from alternate import scene
from shared import DIR, PREVIOUS


def summary(m,trace,hz):
    """Sample every simulation state. Do not smooth force or contact metrics."""
    t, q, v = trace['t'], trace['q'], trace['v']
    c, f = trace['cone_ratio'][:,0,4], trace['raw']
    events = [float(trace[k+'_start']) for k in ('lift','return','reshift','rerelease')]
    lift, come, swap, release = events
    returning = (t>=come)&(f[:,1].max(1)>0.)
    t0 = t[np.flatnonzero(returning)[0]]
    bimanual = (f.max(2)>0).all(axis=1)
    active = (c>=1.-1.e-6)&(f[:,0,4]>0.)
    masks = {
        'closing': t<lift,
        'carrying': (t>=lift)&(t<swap),
        'receiving': (t>=t0)&(t<swap+.2),
        'unloading': t>=swap,
        'bimanual': bimanual,
        'whole': t>=0.}
    # Report peaks and time at the boundary including weak release drag.
    exposure = {}
    trace_speed = trace['slip_speed'][:,0,4]
    vert = trace['support'][:,1]
    for name,mask in masks.items():
        ii=np.flatnonzero(mask&active)
        exposure[name]=dict(duration_ms=float(len(ii)*1e3/hz),
            first_s=float(t[ii[0]]) if ii.size else None,
            last_s=float(t[ii[-1]]) if ii.size else None,
            peak_ratio=float(c[mask].max()),
            r5_slip_at_limit_mm=float(trace_speed[ii].sum()*1.e3/hz),
            left_vertical_min_at_limit_N=float(vert[ii].min()) if ii.size else None,
            max_normal_at_limit_N=float(f[ii,0,4].max(initial=0.)))
    # Check the actual tendon path from the stored pose, not inferred joint bounds.
    d = mj.MjData(m)
    ids = [m.actuator(s+'EPL').id for s in ('','L_')]
    tendons = m.actuator_trnid[ids,0]
    assert np.all(m.actuator_trntype[ids]==mj.mjtTrn.mjTRN_TENDON)
    lengths = np.empty((len(t),2))
    for i,pose in enumerate(q):
        d.qpos[:]=pose
        mj.mj_fwdPosition(m,d)
        lengths[i]=d.ten_length[tendons]
    jump=np.max(np.abs(np.diff(lengths,axis=0)),axis=0)*1.e3
    assert np.isfinite(lengths).all()
    motion = {}
    hand=v[:,np.r_[20:42,62:84]]
    vf=gaussian_filter1d(hand, .020*hz,axis=0,mode='nearest')
    jerk=np.gradient(np.gradient(vf,1./hz,axis=0),1./hz,axis=0)
    for key,win in [('whole',t>=0.), ('return_to_release',(t>=come)&(t<release)),
                    ('right_unload',(t>=swap)&(t<release))]:
        # Same temporal bandwidth on the two clocks. Angles are in radians.
        motion[key]=dict(peak_speed_rad_s=float(abs(hand[win]).max()),
            right_little_peak_rad_s=float(abs(v[win,38:42]).max()),
            rms_jerk_rad_s3=float(np.sqrt(np.mean(jerk[win]**2))))
    return dict(peak_EPL_step_mm=jump.tolist(),r5_saturation=exposure,
                motion=motion,peak_normal_N=float(f.max()),first_left_touch_s=float(t0),
                right_little_slip_mm=float(trace['slip_speed'][:,0,4].sum()*1000./hz))


def main():
    report=dict(hand_order=['right','left'],velocity_filter_sigma_s=.020,records=[])
    for base,task in [(PREVIOUS,'alternate'),(DIR,'shared')]:
        doc=json.loads((base/f'verified_{task}.json').read_text(encoding='utf-8'))
        for row in doc['trials']:
            hz=row['hz']
            path=base/f'accepted_{hz}.npz'
            with path.open('rb') as f:
                digest=hashlib.file_digest(f,'sha256').hexdigest()
            if digest!=row['events']['trace_sha256'] or row['failures'] or row['audit']['failures']:
                raise ValueError('Unverified motion')
            with np.load(base/'grasp.npz') as plan, np.load(path) as z:
                m,_,_,_=scene(hz,dict(plan))
                metrics=summary(m,z,hz)
            print(task,hz,metrics['peak_EPL_step_mm'],metrics['motion'],
                  metrics['r5_saturation']['whole']['duration_ms'],flush=True)
            if task=='shared' and (max(metrics['peak_EPL_step_mm'])>=1.0 or
                    metrics['r5_saturation']['receiving']['duration_ms'] or
                    metrics['r5_saturation']['carrying']['duration_ms']):
                raise ValueError('Tendon discontinuity or friction saturation in support')
            report['records'].append(dict(task=task,hz=hz,sha256=digest,**metrics))
    (DIR/'comparison.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
