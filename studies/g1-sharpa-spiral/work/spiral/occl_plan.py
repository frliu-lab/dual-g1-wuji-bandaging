"""Occlusion-aware camera control with geometry-dependent contact priority."""
from pathlib import Path
import json
import argparse
import numpy as np
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
from scipy.interpolate import CubicSpline
from auto_plan import (HERE,FEED,ROOT,SOURCE,TICKS,GRID,sha,savejson,
                       smooth,availability,image_excursion,wrist_ik,config as previous)
from auto_guard import smooth_residual,safe_scale,null_motion,contacted
BASE='avx41'
OUT=ROOT/'occl'
LM=OUT/'landmarks.npz'
QFILE=OUT/'sharpa.npz'
# (unloaded posture, wrist travel, active contact projection, smoothing)
PROFILES={'ora1':(.60,.011,.048,85.),'ora2':(.68,.009,.055,105.),
          'ora3':(.53,.009,.032,69.),'ora4':(.63,.008,0.,82.),
          'ora5':(.59,.009,.025,75.),'ora6':(.72,.010,.035,115.)}
CONTROLS={
    'ors1':('ora1',dict(approach_predict_ms=4.,arrival_gate=.7502,late_onset=.75137,
        arrival_trim=1.62,close_middle=1.925,seat_opposition=0.1875,
        late_return_ms=4.11,late_arrival=2.7,late_middle=1.17,late_thumb=-0.85,seat_cushion=0.1107)),
    'ors3':('ora1',dict(approach_predict_ms=4.,arrival_gate=.7502,late_onset=.75137,
        arrival_trim=1.62,close_middle=1.925,late_return_ms=4.11,late_arrival=2.7,seat_cushion=.1107,
        cushion_speed=12.,cushion_lead_ms=10.,seat_follow=3.6,seat_opposition=.12,
        index_yield=1.8,late_middle=1.95,late_thumb=.02)),
    'ors4':('ora1',dict(approach_predict_ms=4.,arrival_gate=.7502,late_onset=.75137,
        arrival_trim=1.62,close_middle=1.925,late_return_ms=4.11,late_arrival=2.7,seat_cushion=.1107,
        cushion_speed=12.,cushion_lead_ms=10.,seat_follow=3.6,seat_opposition=.12,
        index_yield=1.8,late_middle=1.95,late_thumb=-0.28)),
    'ors5':('ora1',dict(approach_predict_ms=4.,arrival_gate=.7502,late_onset=.75137,
        arrival_trim=1.62,close_middle=1.925,late_return_ms=4.11,late_arrival=2.7,seat_cushion=.1107,
        cushion_speed=12.,cushion_lead_ms=10.,seat_follow=3.6,seat_opposition=.12,
        index_yield=1.8,late_middle=1.95,late_thumb=-0.64)),
    'ors6':('ora1',dict(approach_predict_ms=4.,arrival_gate=.7502,late_onset=.75137,
        arrival_trim=1.62,close_middle=1.925,late_return_ms=4.11,late_arrival=2.7,seat_cushion=.1107,
        cushion_speed=12.,cushion_lead_ms=10.,seat_follow=3.6,seat_opposition=.12,
        index_yield=1.8,late_middle=1.95,late_thumb=0.47))
}
for name,(src,_) in CONTROLS.items():PROFILES[name]=PROFILES[src]


def config(name):
    if name not in PROFILES:raise ValueError(name)
    result=previous(BASE)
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
    from occl_infer import infer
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
        trajectory_prior='bte1 contact geometry, avx41 dynamics comparator',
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
    gain,travel,support,penalty=PROFILES[name]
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
        influence=np.maximum(quality,np.clip(3.*wt,0.,.18))
        free=mask*influence
        hand=gaussian_filter1d(human,1.65,axis=0)-ref[:,:,7:]
        cap=np.array([.018,.007,.026,.008,.34,.42,.008,.46,.36,.42,.008,.46,.36,
                      .35,.006,.37,.29,.005,.33,.006,.34,.26])
        hand=np.clip(hand,-cap,cap)
        wrist=wrist_ik(body[TICKS],travel*image_excursion(uv,conf))*(mask*quality)[:,:,None]
        candidate=np.concatenate([wrist,hand*(free*gain)[:,:,None]],axis=-1).reshape(200,-1)
        candidate=gaussian_filter1d(candidate,1.35,axis=0,mode='constant')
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
