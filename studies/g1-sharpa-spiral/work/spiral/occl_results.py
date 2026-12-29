"""Publish aggregate summaries only. Per-frame human and fit data stay local."""
import argparse
import numpy as np
from occl_plan import SOURCE,QFILE,LM,FEED,BASE,OUT,sha,savejson,TICKS,GRID,PROFILES
from occl_accept import protection,read,require,archive
from occl_quality import judge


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
        for h,side in enumerate(('right','left')):
            valid=free[:,h]
            def distance(p,q):
                return np.linalg.norm(p[valid,h]-q[valid,h],axis=-1)*1000
            err=[float(distance(p,desired).mean()) for p in (before,actual)]
            movement=distance(before,actual)
            out[side]=dict(visible_free=int(valid.sum()),
                mean_tip_distance_to_free_map_mm_old_new=err,
                max_tip_motion_relative_to_old_mm=float(movement.max()))
    old,g=series['release_trace'][np.rint(np.array([6.278,6.282])*hz).astype(int),3]
    preview=float(series.get('approach_predict_ms',0.))
    predicted=approach_gap(old,g,preview)
    out['preview']=dict(measured_gap_mm=float(g),velocity_mm_s=float((g-old)/.004),
        lookahead_ms=preview,adjusted_gap_mm=float(predicted))
    return out


def occlusion_tests(mapping):
    """Re-track after hiding one block. Vary boundaries before aggregating."""
    from occl_landmarks import COLUMNS
    from occl_infer import _validation
    with np.load(LM) as z:
        raw=z['measured_xyz'][:,1]
        confidence=z['confidence'][:,1]
        proposals={k:z[k] for k in COLUMNS}
    gaps=np.diff(np.flatnonzero(np.r_[True,confidence>0.,True]))-1
    longest=int(gaps.max())
    period=mapping['completion']['cycle_frames']
    out=dict(longest_frames=longest,measured=int((confidence>0.).sum()),blocks=[])
    for length in (16,longest):
        shifts=[0,length//4,length//2,3*length//4]
        runs=[_validation(raw,confidence,period,proposals,length,d) for d in shifts]
        if length==16:
            require(runs[0]==mapping['completion']['validation_retracked'],'inconsistent validation')
        entries=[r['scores'] for r in runs]
        means={model:{k:float(np.mean([r[model][k] for r in entries]))
                     for k in entries[0][model]} for model in entries[0]}
        out['blocks'].append(dict(frames=length,shifts=shifts,mean_over_shifts=means,by_shift=entries))
    return out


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
            local[tag+'_qpos']=z['body_q'][TICKS]
            local[tag+'_angles_rad']=z['q'][TICKS].reshape(200,2,29)
            local[tag+'_control_angles_rad']=b['q'][TICKS].reshape(200,2,29)
            local[tag+'_tripod_N']=z['fn'][TICKS].reshape(200,2,3)
            local[tag+'_roll_m']=z['x'][TICKS]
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
