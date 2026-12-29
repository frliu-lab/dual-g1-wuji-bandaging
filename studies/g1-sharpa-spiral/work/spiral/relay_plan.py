"""Occlusion-aware camera control with geometry-dependent contact priority."""
from pathlib import Path
import json
import argparse
import numpy as np
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
from scipy.interpolate import CubicSpline
from auto_plan import (HERE,FEED,ROOT,SOURCE,TICKS,GRID,sha,savejson,
                       smooth,availability,image_excursion,wrist_ik)
from auto_guard import smooth_residual,safe_scale,null_motion,contacted
from occl_plan import config as previous
BASE='ors5'
OUT=ROOT/'relay'
OUT.mkdir(exist_ok=True)
LM=ROOT/'occl'/'landmarks.npz'
QFILE=OUT/'sharpa.npz'
# unloaded gain, visual wrist range, contact null motion, jerk penalty, trunk following
PROFILES={'rlp1':(.78,.015,.056,96.,.30),'rlp2':(.84,.019,.062,115.,.46),
          'rlp3':(.76,.016,.052,84.,.15),'rlp4':(.80,.017,.068,98.,.24),
          'rlp5':(.74,.014,.058,90.,.38),'rlp6':(.86,.018,.070,108.,.32)}
CONTROLS={
    'rls1':('rlp1',dict(pad_servo='0.7194331015,0.7463668985,-0.0946,0.111,0.019,-0.01,0.09,-0.05014285714,0.092,0.08,0,0.23')),
    'rls2':('rlp1',dict(pad_servo='0.7194331015,0.7463668985,-0.0946,0.111,0.019,-0.01,0.09,0,0,-0.05014285714,0.092,0.08,0,0.23,0.17,0.105')),
    'rly1':('rlp1',dict(pad_servo='0.7194331015,0.7463668985,-0.0946,0.111,0.019,-0.01,0.09,0,0,-0.05014285714,0.092,0.08,0,0.23,0.17,0.105',
        cut_draw=1.09,cut_finish=0.09,finish_draw=0.235)),
    'rly2':('rlp1',dict(pad_servo='0.7194331015,0.7463668985,-0.0946,0.111,0.019,-0.01,0.09,0,0,-0.05014285714,0.092,0.08,0,0.23,0.17,0.105',
        cut_draw=1.18,cut_finish=0.2,finish_draw=0.235)),
    'rly3':('rlp1',dict(pad_servo='0.7194331015,0.7463668985,-0.0946,0.111,0.019,-0.01,0.09,0,0,-0.05014285714,0.092,0.08,0,0.23,0.17,0.105',
        cut_draw=1.18,cut_finish=0.2,finish_draw=0.235,level_deg=1.03,place_rise=.281)),
    'rly4':('rlp1',dict(pad_servo='0.7194331015,0.7463668985,-0.0946,0.111,0.019,-0.01,0.09,0,0,-0.05014285714,0.092,0.08,0,0.23,0.17,0.105',
        cut_draw=1.18,cut_finish=0.2,finish_draw=0.235,level_feedback=True))
}
for name,(src,_) in CONTROLS.items():PROFILES[name]=PROFILES[src]


def flow(name,uv,conf):
    # Blend the bounded lateral reach (in palm lengths) into the WBC template.
    palm=uv[:,:,[0,5,9,13,17]].mean(axis=2)
    spans=[]
    for h in range(2):
        seen=conf[:,h]>0
        length=np.median(np.linalg.norm(uv[seen,h,0]-uv[seen,h,9],axis=1))
        spans.append(np.ptp(np.percentile(palm[seen,h,0],[10,90]))/max(length,45.))
    reach=np.clip(np.mean(spans),.68,1.18)
    blend=PROFILES[name][4]
    return float(.97+blend*(reach-.97))


def config(name):
    if name not in PROFILES:raise ValueError(name)
    result=previous(BASE)
    result['pad_servo']='.73,.77,0,0,0,0,0,0,0,0,0,0'
    _,conf,uv=observation()
    result['body_flow']=flow(name,uv,conf)
    if not result['fit'].endswith('+'+BASE+'_ref'):raise ValueError('wrong prior')
    result['fit']=result['fit'].removesuffix(BASE+'_ref')+name+'_ref'
    if name in CONTROLS:
        result.update(CONTROLS[name][1])
    return result


def observation():
    with np.load(LM,allow_pickle=False) as x:
        xyz,conf,uv=(x[k] for k in ['xyz','confidence','uv'])
        if (x['video_sha256'].item()!=sha(SOURCE) or xyz.shape!=(200,2,21,3)
            or not np.isfinite(xyz).all() or not np.array_equal(x['sides'],['right','left'])
            or not np.array_equal(x['time_s'],GRID) or not np.array_equal(conf>0,x['observed'])
            or not np.isfinite(conf).all() or not np.isfinite(uv[conf>0]).all()
            or (conf<0).any() or (conf>1).any() or (conf[:,1]>0).sum()<=73):
            raise ValueError('invalid or unchanged source')
    return xyz,conf,uv


def fit():
    from relay_infer import infer
    from auto_sharpa import map_hands,fk_hands
    xyz,conf,uv=observation()
    with np.load(LM) as z:
        result=infer(dict(z))
        seen=z['observed']
    wt=result['confidence']
    filled=result['xyz']
    np.testing.assert_array_equal(filled[seen],xyz[seen])
    np.testing.assert_array_equal(wt[seen],conf[seen])
    if np.max(wt[~seen])>.15:raise ValueError('overconfident inferred track')
    q,meta=map_hands(filled,wt)
    with np.load(ROOT/'auto/landmarks.npz') as old:
        np.testing.assert_array_equal(old['xyz'][:,0],xyz[:,0])
    obs=(conf>0).sum(0).tolist()
    for h,r in enumerate(meta['hands']):
        r['fit_frames']=r.pop('observed_frames')
        r['observed_frames']=obs[h]
    np.savez_compressed(QFILE,q=q,t=GRID,confidence=conf,fit_weight=wt,fit_xyz=filled,
        fk=fk_hands(q),cycle_weight=result['cycle_weight'],landmarks_sha256=sha(LM),source_sha256=sha(SOURCE))
    savejson(OUT/'mapping.json',dict(sha256=sha(QFILE),video=sha(SOURCE),landmarks=sha(LM),
        observed=obs,metrics=meta,completion=result['metrics']))
    print('mapped',obs,[(r['collision_frames'],r['target_tip_median_mm']) for r in meta['hands']],flush=True)


def write(name,d,free,mask,carry,scales,q):
    full=np.zeros((801,58))
    full[140:340]=d
    plan=FEED/(name+'_ref.npz')
    base=sha(FEED/(BASE+'.npz'))
    np.savez_compressed(plan,t=np.arange(801)/25,dq=full,prior=q,mask=mask,
        carry=carry,free=free,scale=scales,source_sha256=sha(SOURCE),mapping_sha256=sha(QFILE),baseline_sha256=base)
    meta=dict(case=name,base=BASE,base_sha256=base,ref_sha256=sha(plan),video=sha(SOURCE),
        mapping=sha(QFILE),landmarks=sha(LM),gains=PROFILES[name],
        trajectory_prior='bte1 grasp geometry, ors5 comparator',
        max_speed_rad_s=float(abs(np.diff(full,axis=0)*25).max()))
    savejson(OUT/(name+'_plan.json'),meta)
    print(name,'peak',round(meta['max_speed_rad_s'],2),flush=True)


def plan(name):
    from nip_sim import m,qidx,lo,hi,arm,physical,check,d as data
    if name in CONTROLS:
        from shutil import copyfile
        src,cfg=CONTROLS[name]
        meta=json.loads((OUT/(src+'_plan.json')).read_text())
        inp=FEED/(src+'_ref.npz')
        if meta['ref_sha256']!=sha(inp) or meta['mapping']!=sha(QFILE):raise ValueError('old fit')
        copyfile(inp,FEED/(name+'_ref.npz'))
        meta.update(case=name,motion=src,servo=cfg)
        savejson(OUT/(name+'_plan.json'),meta)
        return
    gain,travel,support,penalty,_=PROFILES[name]
    _,conf,uv=observation()
    with np.load(QFILE) as z:
        if str(z['landmarks_sha256'])!=sha(LM):raise ValueError('mixed sources')
        wt=z['fit_weight']
        human=z['q']
    with np.load(FEED/'bte1.npz') as z:
        body,q,x,axis,fn=(z[k] for k in ('body_q','q','x','axis','fn'))
        ref=q[TICKS].reshape(-1,2,29)
        mask=availability(fn)
        # Same perception model for both hands. Only measurement tracks drive the arm.
        quality=gaussian_filter1d(conf,2.,axis=0)
        quality=np.minimum(1.,quality/np.maximum(.05,np.percentile(quality,65,axis=0)))
        # Smoothly bound the contribution from missing frames.
        visibility=gaussian_filter1d((conf>0).astype(float),2.,axis=0)
        belief=np.clip(4.*wt,0.,.22)
        influence=np.clip(quality+.65*(1.-visibility)*belief,0.,1.)
        free=mask*influence
        hand=gaussian_filter1d(human,1.65,axis=0)-ref[:,:,7:]
        cap=np.array([.018,.007,.026,.008,.34,.42,.008,.46,.36,.42,.008,.46,.36,
                      .35,.006,.37,.29,.005,.33,.006,.34,.26])
        hand=cap*np.tanh(hand/cap)
        wrist=wrist_ik(body[TICKS],travel*image_excursion(uv,conf))*(mask*quality)[:,:,None]
        candidate=np.concatenate([wrist,hand*(free*gain)[:,:,None]],axis=-1).reshape(200,-1)
        candidate=gaussian_filter1d(candidate,1.5,axis=0,mode='constant')
        candidate=np.clip(candidate,np.minimum(0.,lo+.007-q[TICKS]),np.maximum(0.,hi-.007-q[TICKS]))
        candidate*=np.repeat(smooth(mask/.22),29,axis=1)
        # No hard-coded frame windows. The geometry and contact availability
        # determine the tracking envelope for every approach.
        scale=safe_scale(body[TICKS],z,candidate)
    delta=smooth_residual(candidate*scale[:,None],penalty)
    carry=contacted(fn)*influence*support
    # Preserve three fingerpad centres while moving the gripping fingers.
    tangent=null_motion(ref,hand,carry)
    # A second geometric check at inter-frame poses vetoes narrow approaches.
    m.geom_size[arm,0]=.049
    for step in range(4):
        full=np.zeros((801,58))
        full[140:340]=delta+tangent
        curve=CubicSpline(np.arange(801)/25,full,bc_type='clamped')
        unsafe=[]
        for i in range(2800,6800,3):
            data.qpos[:]=body[i]
            physical(q[i]+curve(i/500),x[i],axis[i])
            if any(c.dist<0. and check(c) for c in data.contact):unsafe.append((i-2800)/20)
        if not unsafe:break
        dist=abs(np.arange(200)[:,None]-np.asarray(unsafe)).min(axis=1)
        taper=smooth((dist-1.8)/5.3)
        delta=smooth_residual(delta*taper[:,None],10.)
        tangent*=taper[:,None]
        carry*=taper[:,None]
        scale*=taper
    else:raise ValueError('unresolved geometry')
    write(name,delta+tangent,free,mask,carry,scale,q[TICKS])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('keys',nargs='*')
    p.add_argument('--map',action='store_true')
    args=p.parse_args()
    if args.map:fit()
    for key in args.keys:plan(key)
