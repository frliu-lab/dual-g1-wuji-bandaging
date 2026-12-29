"""Paired simulation acceptance and an independent check that video moves both hands.

No shared summary, reference clip or baseline is overwritten. Raw dynamics and
video-derived tracks remain local. The passed field covers simulation only.
"""
import argparse
import json
import numpy as np
from relay_quality import direct,judge
from relay_plan import (TICKS,FEED,OUT,SOURCE,LM,QFILE,BASE,PROFILES,
                       observation,config,sha,savejson)


def require(cond,why):
    if not cond: raise ValueError(why)


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def archive(name,suffix):
    return read(FEED/(name+'_'+suffix+'.json'))


def protection():
    r=archive(BASE,'record')
    movies=FEED/(BASE+'_verified')
    result={a['name']:sha(FEED/(a['name']+'.npz')) for a in r['cases']}
    require(len(result)==2 and r['complete'] and
            all(a['sha256']==result[a['name']] for a in r['cases']),'changed baseline')
    for filename in ['Human_G1_Sharpa_body.mp4','G1_Sharpa_body.mp4']:
        result[filename]=sha(movies/filename)
    pin=OUT/'protected.json'
    if pin.exists():require(result==read(pin),'control changed')
    else:savejson(pin,result)
    return result


def alignment(before,actual,target,conf,mask,dq,carry):
    """All visible free samples, even low gain and rejected reach corrections."""
    def rmsdeg(x):return float(np.rad2deg(np.sqrt(np.mean(x*x))))
    result=[]
    for h,side in enumerate(('right','left')):
        b=before[:,h,7:]
        a=actual[:,h,7:]
        visible=conf[:,h]>0
        valid=visible&(mask[:,h]>.1)
        u=target[:,h]
        change=a-b
        active=np.max(abs(change),axis=-1)>.01
        cmd=dq[:,h,7:]
        mean=float(np.sum(change*cmd)/max(1.e-12,np.sum(cmd**2)))
        arm=actual[:,h,:7]-before[:,h,:7]
        arm_change=float(np.max(abs(arm[valid])))
        err0=rmsdeg((b-u)[valid])
        err1=rmsdeg((a-u)[valid])
        require(valid.sum()>=10 and (valid&active).sum()>=6 and .6<mean<1.4
                and err1<err0 and arm_change>.001,side+' motion transfer failure')
        result.append(dict(side=side,seen=int(visible.sum()),observed_free=int(valid.sum()),
            changed_observed_free=int((valid&active).sum()),
            observed_carry=int((visible&(carry[:,h]>1.e-5)).sum()),
            gain_along_finger_command=mean,max_finger_change_deg=float(np.rad2deg(abs(change).max())),
            max_arm_change_deg=float(np.rad2deg(arm_change)),
            free_q_rmse_to_sharpa_prior_deg=[err0,err1],
            free_q_improvement_pct=100*(1.-err1/err0)))
    return result


def inspect_motion(key,fine):
    name=key+('Half' if fine else '')
    base=BASE+('Half' if fine else '')
    hz=4000 if fine else 2000
    prior=FEED/(base+'.npz')
    raw=FEED/(name+'.npz')
    plan=FEED/(key+'_ref.npz')
    receipt=read(OUT/(name+'_run.json'))
    audit=archive(name,'audit')
    digest=sha(raw)
    sig=sha(LM)
    require(receipt==dict(case=name,sha256=digest,ref_sha256=sha(plan),
            mapping_sha256=sha(QFILE),landmarks_sha256=sig),'stale run')
    require(audit['sha256']==digest and audit['dt']==1/hz and audit['pass']
            and len(audit['gates'])>=16 and all(audit['gates'].values()),'task gates')
    with np.load(raw) as z, np.load(prior) as b, np.load(QFILE) as h, np.load(plan) as p:
        for k,v in config(key).items():
            require(z[k].item()==v,'parameter mismatch '+k)
        require(str(p['source_sha256'])==sha(SOURCE)==str(h['source_sha256']) and
                str(h['landmarks_sha256'])==sig and str(p['mapping_sha256'])==sha(QFILE)
                and str(p['baseline_sha256'])==sha(FEED/(BASE+'.npz')),'wrong source')
        _,conf,_=observation()
        np.testing.assert_array_equal(conf,h['confidence'])
        target=h['q']
        with np.load(FEED/(BASE+'_ref.npz')) as old:
            dq=(p['dq'][140:340]-old['dq'][140:340]).reshape(200,2,29)
        before=b['q'][TICKS].reshape(200,2,29)
        after=z['q'][TICKS].reshape(200,2,29)
        result=alignment(before,after,target,conf,p['mask'],dq,p['carry'])
        with np.load(FEED/'bte1.npz') as orig:
            initial=orig['q'][TICKS].reshape(200,2,29)
        for side,item in enumerate(result):
            valid=(conf[:,side]>0)&(p['mask'][:,side]>.1)
            def effected(trajectory):
                v=np.max(abs(trajectory[:,side,7:]-initial[:,side,7:]),axis=-1)>.01
                return int((valid&v).sum())
            item['visible_free_motion_frames_old_new']=[effected(before),effected(after)]
            if side==1:
                require(effected(after)>=effected(before) and item['free_q_improvement_pct']>.5,
                        'missing change in left tracking')
        pairs={}
        for label,r in [('baseline',b),('retarget',z)]:
            q=r['q'].reshape(-1,2,29)
            jerk=np.diff(q[:,:,7:],axis=0,n=3)*500**3
            speed=np.diff(q[:,:,7:],axis=0)*500
            pairs[label]=dict(**direct(r,hz),max_axial_mm=float(r['max_loaded_axial_mm']),
                slip_mm_RL_tripods=r['slip_log'][:,0].sum(axis=0).tolist(),
                tension_min_max_N=[float(r['tension_low']),float(r['tension_high'])],
                uncut_min_N=float(r['uncut_projection'].min()),
                jerk_rms_rad_s3_RL=np.sqrt(np.mean(jerk**2,axis=(0,2))).tolist(),
                speed_max_rad_s_RL=abs(speed).max(axis=(0,2)).tolist())
        require(0<pairs['retarget']['uncut_min_N'] and 0<pairs['retarget']['tension_min_max_N'][0]
                and pairs['retarget']['max_axial_mm']<5. and not int(z['bad_pairs']),'task regression')
    from birch_body import extract,measure,SHAPES,PARAMS
    saved=extract(name,hz,audit['config'],digest)
    trace={k:saved[name+'_'+k] for k in SHAPES}
    gains=tuple(audit['config'][k] for k in PARAMS)
    stats=measure(trace,hz,gains,audit['whole_body'])
    require([d['overlap_s'] for d in stats['winding']['handoffs']]==audit['overlaps_s']
            and len(audit['overlaps_s'])==4 and audit['min_overlap_ms']>80,'contact sync')
    return dict(name=name,hz=hz,sha256=digest,transfer=result,controller=stats,
                overlaps=audit['overlaps_s'],measured=pairs,turns=audit['min_turns'],
                after_release_s=audit['release_s'],retained=audit['min_bonds_after_press'])


def compare(key):
    """Same end-point and roll comparison as nip_validate, no shared export."""
    import dex_report
    from nip_record import record
    dex_report.folder=FEED
    names=key,key+'Half'
    pair={name:dex_report.series(name) for name in names}
    configs=[]
    for name in names:
        cfg=archive(name,'audit')['config']
        configs.append({k:v for k,v in cfg.items() if k!='dt'})
        exact=archive(name,'left_thumb')
        require(exact['sha256']==pair[name]['sha256'] and exact['samples']==3201 and exact['clear'],
                'thumb crossing')
        for suffix in ('left','right','web','hands','dense','hub','self','palm','gap',
                       'reservegap','cmc','shell'):
            r=archive(name,suffix)
            require(r.get('sha256',exact['sha256'])==exact['sha256'],'mixed logs '+suffix)
        require(archive(name,'shell')['sampled_shell_clear'] and archive(name,'cmc')['clear']
                and archive(name,'dense')['clear'],'mesh veto')
    require(configs[0]==configs[1],'different paired inputs')
    def ends(z):
        tool=z['tool']
        angle=tool[:,12:13]
        mat=tool[:,3:12].reshape(-1,3,3)
        axis=np.sin(angle)*mat[:,:,0]+np.cos(angle)*mat[:,:,1]
        return np.stack([tool[:,:3],tool[:,:3]+.17*mat[:,:,1],tool[:,:3]+.17*axis],1)
    def dist(a,b):return float(1000.*np.linalg.norm(a-b,axis=-1).max())
    with np.load(FEED/(key+'.npz')) as a,np.load(FEED/(key+'Half.npz')) as b:
        pair['max_roll_difference_mm']=dist(a['x'],b['x'])
        pair['max_tool_difference_mm']=dist(ends(a),ends(b))
    pair['paired_wbc_pass']=all(pair[k]['wbc_pass'] for k in names) and max(
        pair['max_roll_difference_mm'],pair['max_tool_difference_mm'])<.5
    pair['complete']=pair['paired_wbc_pass'] and all(pair[k]['complete'] for k in names)
    pair['complete']=record(key,pair)['complete']
    savejson(FEED/(key+'_pair.json'),pair)
    require(pair['complete'],'incomplete paired audit')
    return {k:v for k,v in pair.items() if k not in names}


def validate(key,screen=False):
    control=protection()
    with np.load(QFILE) as motion, np.load(LM) as points:
        np.testing.assert_array_equal(points['confidence'],motion['confidence'])
        np.testing.assert_array_equal(points['xyz'][points['observed']],motion['fit_xyz'][points['observed']])
        miss=~points['observed'][:,1]
        require(np.all(motion['fit_weight'][miss,1]>0) and not points['confidence'][miss,1].any()
                and np.sum(points['observed'][:,1])>73 and np.sum(points['observed'].all(1))>54,'left track coverage')
    tracks=read(OUT/'mapping.json')
    require(tracks['sha256']==sha(QFILE) and tracks['landmarks']==sha(LM)
            and tracks['video']==sha(SOURCE) and
            not any(x['collision_frames'] for x in tracks['metrics']['hands']),'hand map audit')
    val=tracks['completion']['validation']['scores']
    require(val['cycle']['mpjpe_mm']<val['linear']['mpjpe_mm'],'held-out imputation')
    old=read(OUT.parent/'occl'/'mapping.json')
    for metric in ('mpjpe_mm','tips_mm','frame_p95_mm'):
        require(tracks['completion']['validation_retracked']['scores']['cycle'][metric] <
                old['completion']['validation_retracked']['scores']['cycle'][metric],
                'left hand completion '+metric)
    checks=[inspect_motion(key,f) for f in (False,True)]
    scores=judge(checks)
    if screen:
        savejson(OUT/(key+'_screen.json'),dict(run=checks,naturalness=scores))
        print('kinematic and controller checks only',key,flush=True)
        return
    from catch_mesh import inspect,build
    require(all(r['passed'] for r in scores),'hand jerk, slip or force regression')
    for name in [key,key+'Half']:
        # Require that each independent verification job exited successfully.
        saved=read(OUT/(name+'_inspected.json'))
        require(saved['case']==name and saved['sha256']==sha(FEED/(name+'.npz')) and
                all(sha(FEED/(name+'_'+k+'.json'))==v for k,v in saved['logs'].items())
                and len(saved['logs'])==14,'incomplete mesh verification')
    paired=compare(key)
    m=build('bare')
    native=[inspect(m,key,config(key),dt) for dt in [.0005,.00025]]
    require(protection()==control,'modified baseline')
    decision=dict(case=key,baseline=BASE,baseline_files=control,passed=True,
        scope='paired simulation with contact prior, no hardware verification',
        solver='JointWBC QP',learned_checkpoint=False,
        sha256=[c['sha256'] for c in checks],landmarks_sha256=sha(LM),
        source_sha256=sha(SOURCE),mapping_sha256=sha(QFILE),ref_sha256=sha(FEED/(key+'_ref.npz')),
        pair=paired,naturalness=scores,native_palm=native,checks=checks,simultaneous_frames=int(
            (observation()[1]>0).all(axis=1).sum()))
    savejson(FEED/(key+'_auto.json'),decision)
    print(key,'paired simulation verified')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('case',choices=sorted(PROFILES))
    p.add_argument('--screen',action='store_true')
    a=p.parse_args()
    validate(a.case,a.screen)
