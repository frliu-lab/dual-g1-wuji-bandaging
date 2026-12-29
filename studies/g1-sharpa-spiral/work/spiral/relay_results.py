"""Publish aggregate summaries only. Per-frame human and fit data stay local."""
import argparse
import numpy as np
from relay_plan import SOURCE,QFILE,LM,FEED,BASE,OUT,sha,savejson,TICKS,GRID,PROFILES
from relay_accept import protection,read,require,archive
from relay_quality import judge


def attribution(key, angles, baseline, series, hz):
    """Actual palm-local tracking of the free mapping, not human ground truth."""
    from auto_sharpa import fk_hands
    from occl_approach import approach_gap
    tip=[4,8,12,16,20]
    out={}
    with np.load(FEED/(key+'_ref.npz')) as ref, np.load(QFILE) as track:
        desired=track['fk'][:,:,tip]
        actual=fk_hands(angles[:,:,7:])[:,:,tip]
        before=fk_hands(baseline[:,:,7:])[:,:,tip]
        free=(ref['mask']>.1)&(track['confidence']>0.)
        with np.load(FEED/'bte1.npz') as planned:
            anchor=planned['q'][TICKS].reshape(-1,2,29)
        for h,side in enumerate(('right','left')):
            valid=free[:,h]
            def distance(p,q):
                return np.linalg.norm(p[valid,h]-q[valid,h],axis=-1)*1000
            err=[float(distance(p,desired).mean()) for p in (before,actual)]
            movement=distance(before,actual)
            out[side]=dict(visible_free=int(valid.sum()),
                mean_tip_distance_to_free_map_mm_old_new=err,
                max_tip_motion_relative_to_old_mm=float(movement.max()))
            def offset(q,section):
                return float(np.sqrt(np.mean((q[valid,h,section]-anchor[valid,h,section])**2)))
            for section,name in [(slice(0,7),'arm'),(slice(7,None),'hand')]:
                out[side][name+'_rms_difference_from_bte1_rad_old_new']=[
                    offset(q,section) for q in (baseline,angles)]
    old,g=series['release_trace'][np.rint(np.array([6.278,6.282])*hz).astype(int),3]
    preview=float(series.get('approach_predict_ms',0.))
    predicted=approach_gap(old,g,preview)
    from relay_servo import parse,smooth
    lo,hi,_,_=parse(str(series['pad_servo']))
    out['feedback_blend']=smooth((predicted-lo)/(hi-lo))
    out['preview']=dict(measured_gap_mm=float(g),velocity_mm_s=float((g-old)/.004),
        lookahead_ms=preview,adjusted_gap_mm=float(predicted))
    return out


def occlusion_tests(mapping):
    """Re-track after hiding one block. Vary boundaries before aggregating."""
    from occl_landmarks import COLUMNS
    from relay_infer import _validation
    with np.load(LM) as z:
        raw=z['measured_xyz'][:,1]
        confidence=z['confidence'][:,1]
        proposals={k:z[k] for k in COLUMNS}
    gaps=np.diff(np.flatnonzero(np.r_[True,confidence>0.,True]))-1
    longest=int(gaps.max())
    period=mapping['completion']['cycle_frames']
    out=dict(longest_frames=longest,measured=int((confidence>0.).sum()),blocks=[])
    previous=read(OUT.parent/'occl'/(BASE+'_results.json'))['occlusion_tests']['blocks']
    for length in (16,longest):
        shifts=[0,length//4,length//2,3*length//4]
        runs=[_validation(raw,confidence,period,proposals,length,d) for d in shifts]
        if length==16:
            require(runs[0]==mapping['completion']['validation_retracked'],'inconsistent validation')
        entries=[r['scores'] for r in runs]
        means={model:{k:float(np.mean([r[model][k] for r in entries]))
                     for k in entries[0][model]} for model in entries[0]}
        old=next(b for b in previous if b['frames']==length)
        require(old['shifts']==shifts and all(r['cycle'][metric]<b['cycle'][metric]
            for r,b in zip(entries,old['by_shift'],strict=True)
            for metric in ('mpjpe_mm','tips_mm','frame_p95_mm')),'masked pose regression')
        out['blocks'].append(dict(frames=length,shifts=shifts,mean_over_shifts=means,by_shift=entries,
            previous_mean=old['mean_over_shifts']['cycle']))
    return out


def setdown(z,hz):
    """Independent evidence of the transfer of load from hand to table."""
    t,stand,pads,vz=z['seat_history'].T
    require(len(t)==round(.7*hz) and np.all(np.isfinite(z['seat_history']))
            and np.allclose(np.diff(t),1./hz,atol=1.e-10,rtol=0.),'set-down timing')
    support=np.flatnonzero(stand>.001)
    contact=np.flatnonzero(pads>.001)
    require(len(support)>0 and len(contact)>0,'missing hand or table force')
    interval=(t>=24.05-1.e-8)&(t<=24.16+1.e-8)
    fraction=None
    if 'level_feedback' in z and z['level_feedback']:
        from relay_servo import level_fraction
        fraction=level_fraction(z['axis'][round(23.14*500),1])
        require(abs(fraction-float(z['seat_fraction']))<1.e-10,'misaligned seat feedback')
    return dict(tilt_fraction=fraction,table_first_load_s=float(t[support[0]]),last_pad_force_s=float(t[contact[-1]]),
                min_table_N_24_05_to_24_16=float(stand[interval].min()),
                unloaded_ms_24_05_to_24_16=1000.*float(np.sum(stand[interval]<=.001))/hz,
                min_table_N_after_24_05=float(stand[t>=24.05-1.e-8].min()),
                max_abs_vertical_speed_mm_s=1000.*float(abs(vz).max()),
                during_interval='23.90 s to 24.60 s, 0.001 N detection threshold')


def motion_profile(z):
    """Measure coordinated motion on the same 8 s interval at 500 Hz.
    Filtering here is diagnostic only. No pose or movie is smoothed.
    """
    from scipy.signal import butter,sosfiltfilt
    body=z['body_q']
    arm=z['q'].reshape(-1,2,29)[:,:,:7]
    groups=dict(waist=body[:,19:22],right_arm=arm[:,0],left_arm=arm[:,1],
                knees=body[:,[10,16]])
    sos=butter(4,8.,fs=500.,output='sos')
    summary={}
    for group,samples in groups.items():
        y=sosfiltfilt(sos,samples,axis=0)[2800:6801]
        span=np.ptp(y,axis=0)
        jerk=np.diff(y,n=3,axis=0)*500**3
        rms=float(np.mean(jerk**2)**.5)
        summary[group]=dict(span_deg=np.rad2deg(span).tolist(),
            speed_rms_rad_s=float(np.mean((np.diff(y,axis=0)*500)**2)**.5),
            rms_jerk_below_8hz=rms,jerk_over_rms_range=rms/float(np.mean(span**2)**.5))
    return summary


def package(key):
    report=archive(key,'auto')
    require(report['case']==key and report['passed'] and report['baseline_files']==protection()
            and report['landmarks_sha256']==sha(LM) and report['mapping_sha256']==sha(QFILE)
            and report['source_sha256']==sha(SOURCE) and report['naturalness']==judge(report['checks'])
            and all(c['passed'] for c in report['naturalness']),'decision mismatch')
    mapping=read(OUT/'mapping.json')
    arms=read(OUT/(key+'_plan.json'))
    control=archive(key,'record')
    require(arms['ref_sha256']==sha(FEED/(key+'_ref.npz'))==report['ref_sha256']
            and control['complete'] and report['pair']['complete'],'paired evidence')
    local={}
    for i,suffix in enumerate(('','Half')):
        name=key+suffix
        src=FEED/(name+'.npz')
        tag='fine' if i else 'coarse'
        require(sha(src)==report['sha256'][i]==archive(name,'audit')['sha256'],'wrong trial')
        with np.load(src) as z,np.load(FEED/(BASE+suffix+'.npz')) as b:
            report['checks'][i]['setdown']={title:setdown(trace,round(1./float(trace['dt'])))
                for title,trace in [('baseline',b),('retarget',z)]}
            local[tag+'_qpos']=z['body_q'][TICKS]
            local[tag+'_angles_rad']=z['q'][TICKS].reshape(200,2,29)
            local[tag+'_control_angles_rad']=b['q'][TICKS].reshape(200,2,29)
            local[tag+'_tripod_N']=z['fn'][TICKS].reshape(200,2,3)
            local[tag+'_roll_m']=z['x'][TICKS]
            report['checks'][i]['body_motion']={title:motion_profile(trace) for title,trace
                in [('baseline',b),('retarget',z)]}
            report['checks'][i]['attribution']=attribution(key,local[tag+'_angles_rad'],
                local[tag+'_control_angles_rad'],z,round(1./float(z['dt'])))
        report['checks'][i]['thumb_palm_min_mm']=archive(name,'cmc')['min_mm']
        report['checks'][i]['gates']=archive(name,'audit')['gates']
        report['checks'][i]['surface']=dict(hand_cloth_clear=archive(name,'dense')['clear'],
            shell_clear=archive(name,'shell')['sampled_shell_clear'],
            both_hands_clear_100hz=control['cases'][i]['both_hands_clear_100hz'])
    names=[item['names'] for item in mapping['metrics']['hands']]
    with np.load(LM) as h,np.load(QFILE) as m:
        # Human coordinates are wrists at the origin, in estimated camera axes.
        local.update(wrist_relative_completed_m=m['fit_xyz'],fit_weight=m['fit_weight'],sides=h['sides'],observed=h['observed'],confidence=h['confidence'],
                     orientation_observed=h['orientation_observed'],wrist_relative_m=h['xyz'],
                     uv_px=h['uv'],hand_joint_names=names,unconstrained_rad=m['q'],
                     source_s=75+GRID,simulation_s=TICKS/500,source_sha256=sha(SOURCE),
                     convention='right then left, each has 7 arm and 22 hand joints, in radians')
        require(np.array_equal(h['confidence'],m['confidence']),'mask mismatch')
        coverage=dict(right=int(h['observed'][:,0].sum()),left=int(h['observed'][:,1].sum()),
            both=int(h['observed'].all(1).sum()),orientation=h['orientation_observed'].sum(0).tolist(),
            frame_count=200,fps=25,coordinate_frame=str(h['coordinates']))
    require(np.allclose(local['source_s']-75,GRID,atol=1.e-12,rtol=0.),'bad clock')
    dest=OUT/(key+'_aligned.npz')
    np.savez_compressed(dest,**local)
    with np.load(dest,allow_pickle=False) as z:
        for field,value in local.items(): np.testing.assert_array_equal(z[field],value)
    report.update(occlusion_tests=occlusion_tests(mapping),
                  completion=mapping['completion'],coverage=coverage,hand_fit=mapping['metrics']['hands'],
                  plan=arms,public_includes_human_frames=False)
    savejson(OUT/(key+'_results.json'),report)
    print(key,coverage,sha(dest))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('key',choices=list(PROFILES))
    package(p.parse_args().key)
