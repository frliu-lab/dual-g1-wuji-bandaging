"""Measure timing and smoothness on accepted physical states, without rendering."""
import hashlib
import json
import numpy as np

from soft import DIR, PREVIOUS
from soft_reflex import sel


def summary(z,hz):
    t=z['t']
    raw=z['raw']
    f=raw[:,0,4]
    active=f>0
    cuts=np.flatnonzero(np.diff(np.r_[0,active,0])).reshape(-1,2)
    v=z['v']
    a=z['applied']
    hand=np.r_[20:42,62:84]
    assert not a[:,hand].any() and not a[:,84:].any()
    assert not z['unexpected']
    arm=a[:,sel]
    report=dict(
        contact_intervals_s=[[float(t[i]),float(t[j-1])] for i,j in cuts],
        right_little_duration_s=float(active.sum()/hz),
        peak_finger_force_N=float(raw[:,:,:5].max()),
        min_loaded_normal_N=float(f[active].min()),
        peak_digit_rad_s=float(np.abs(v[:,hand]).max()),
        peak_raw_digit_acceleration_rad_s2=float(abs(np.diff(v[:,hand],axis=0)).max()*hz),
        order=sel.tolist(),
        peak_adjacent_arm_torque_change_Nm=float(abs(np.diff(arm,axis=0)).max()),
        phases={})
    # Splits follow load/contact events, including all samples after separation.
    times=[0.,float(z['lift_start']),float(z['hold_start']),float(z['return_start']),
           float(z['reshift_start']),float(z['rerelease_start']),
           float(z['rewithdraw_start']),t[-1]+1./hz]
    names=['closing','lift','transfer','return','unloading','opening','withdrawal']
    ratio=z['cone_ratio'][:,0,4]
    slip=z['slip_speed'][:,0,1]
    dv=np.diff(v[:,hand],axis=0,prepend=v[:1,hand])*hz
    change=np.diff(arm,axis=0,prepend=arm[:1])
    for name,lo,hi in zip(names,times,times[1:]):
        take=(t>=lo)&(t<hi)
        report['phases'][name]=dict(
            begin_s=float(lo),last_s=float(t[take][-1]),
            right_index_slip_mm=float(np.sum(slip[take])*1.e3/hz),
            right_little_saturated_steps=int((ratio[take]>=1.-1.e-6).sum()),
            peak_adjacent_arm_torque_change_Nm=float(abs(change[take]).max()),
            arm_speed_rad_s=float(abs(v[take][:,sel]).max()),
            peak_digit_speed_rad_s=float(abs(v[take][:,hand]).max()),
            rms_raw_digit_acceleration_rad_s2=float(np.sqrt(np.mean(dv[take]**2))))
    return report


def main():
    report=[]
    for name,folder in [('shared',PREVIOUS),('soft',DIR)]:
        doc=json.loads((folder/f'verified_{name}.json').read_text(encoding='utf-8'))
        assert not doc['failures']
        for row in doc['trials']:
            hz=row['hz']
            with (folder/f'accepted_{hz}.npz').open('rb') as f:
                digest=hashlib.file_digest(f,'sha256').hexdigest()
                assert digest==row['events']['trace_sha256']
                f.seek(0)
                with np.load(f) as z:
                    s=summary(z,hz)
            if name=='soft':
                motion=row['audit']['soft']
                for section,hand in [('whole','right'), ('whole','left'), ('unloading','both')]:
                    before=motion['baseline']['motion'][section][hand]
                    after=motion['current']['motion'][section][hand]
                    if after['rms_jerk_rad_s3'] >= before['rms_jerk_rad_s3']:
                        raise RuntimeError(f'Jerk did not improve at {hz} Hz in {section} for {hand}')
                if (motion['current']['motion']['unloading']['both']['peak_jerk_rad_s3'] >=
                        motion['baseline']['motion']['unloading']['both']['peak_jerk_rad_s3']):
                    raise RuntimeError(f'Peak jerk did not improve during release at {hz} Hz')
                assert sum(v['right_little_saturated_steps'] for v in s['phases'].values())==0
                assert len(s['contact_intervals_s'])==1
            print(name,hz,s['contact_intervals_s'],s['peak_adjacent_arm_torque_change_Nm'])
            report.append(dict(name=name,hz=hz,digest=digest,**s))
    (DIR/'soft_review.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
