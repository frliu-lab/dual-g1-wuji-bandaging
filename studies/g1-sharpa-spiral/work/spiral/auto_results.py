"""Publish aggregate summaries only. Per-frame human and fit data stay local."""
import argparse
import numpy as np
from auto_plan import SOURCE,QFILE,LM,FEED,BASE,OUT,sha,savejson,TICKS,GRID,PROFILES
from auto_accept import protection,read,require,archive
from auto_quality import judge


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
        report['checks'][i]['thumb_palm_min_mm']=archive(name,'cmc')['min_mm']
        report['checks'][i]['gates']=archive(name,'audit')['gates']
        report['checks'][i]['surface']=dict(hand_cloth_clear=archive(name,'dense')['clear'],
            shell_clear=archive(name,'shell')['sampled_shell_clear'],
            both_hands_clear_100hz=control['cases'][i]['both_hands_clear_100hz'])
    names=[item['names'] for item in mapping['metrics']['hands']]
    with np.load(LM) as h,np.load(QFILE) as m:
        # Human coordinates are wrists at the origin, in estimated camera axes.
        local.update(sides=h['sides'],observed=h['observed'],confidence=h['confidence'],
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
    report.update(coverage=coverage,hand_fit=mapping['metrics']['hands'],
                  plan=arms,public_includes_human_frames=False)
    savejson(OUT/(key+'_results.json'),report)
    print(key,coverage,sha(dest))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('key',choices=list(PROFILES))
    package(p.parse_args().key)
