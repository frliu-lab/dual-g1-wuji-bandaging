"""Two-hand retarget. Keep free hand and task-constrained outputs separate."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d, distance_transform_edt
from scipy.interpolate import CubicSpline

HERE=Path(__file__).resolve().parent
BASE='bte1'
ROOT=HERE.parents[1]/'outputs/video_retarget'
OUT=ROOT/'auto'
FEED=ROOT/'feed'
SOURCE=ROOT/'forearm_spiral_75s_83s.mp4'
LM=OUT/'landmarks.npz'
QFILE=OUT/'sharpa.npz'
GRID=np.arange(200)/25
TICKS=2800+20*np.arange(200)
# Peak tracking gain on the unladen limb, geometric wrist motion (m),
# and gain on unladen finger curling of the loaded hand.
PROFILES={'avx1':(.66,.019,0.),'avx2':(.38,.011,0.),'avx3':(.22,.006,0.),
          'avx4':(.40,.009,.12),'avx5':(.48,.0,0.),'avx6':(.16,.003,0.),
          'avx7':(.62,.015,.08),'avx8':(.46,.010,.04),'avx9':(.40,.008,0.),
          'avx10':(.48,.011,.08),'avx11':(.34,.007,.04),'avx12':(.28,.004,0.),
          'avx13':(.46,.010,.04),'avx14':(.30,.006,0.),
          'avx15':(.52,.010,.04),'avx16':(.42,.008,.03),
          'avx17':(.46,.009,0.),'avx18':(.56,.011,.045),'avx19':(.41,.008,.03),
          'avx20':(.52,.009,0.),'avx21':(.42,.007,0.),'avx22':(.42,.008,.033)}
CLEAR_SPANS={'avx10','avx11','avx12'}
REGULAR={'avx15':32.,'avx16':75.,'avx17':52.,'avx18':60.,'avx19':48.,'avx20':45.,'avx21':50.,'avx22':58.}
GUARDED={'avx7','avx8','avx9','avx13','avx14'}|CLEAR_SPANS|set(REGULAR)


# Servo refinements retain the camera fit. The same feedback parameters
# must run at both solver rates. Lengths in TransferSupport are millimetres.
CONTROL={}
def tune(name,original,**servo):
    PROFILES[name]=PROFILES[original]
    CONTROL[name]=(original,servo)


# The free-motion fit changes pad standoff at approach. Compensate using
# the 500 Hz feedback sample already consumed by the grasp controller.
tune('avx23','avx17',arrival_gate=.75142,late_onset=.75157,late_thumb=.125)
tune('avx24','avx17',arrival_gate=.75142,late_onset=.75157,late_thumb=.145,seat_opposition=.09)
tune('avx25','avx17',arrival_gate=.75142,late_onset=.75157,late_thumb=.24,seat_opposition=.14)
tune('avx26','avx17',arrival_gate=.75142,late_onset=.75157,late_thumb=.035,seat_opposition=.10)

for i,middle in enumerate([-.14,-.18,-.06,-.02],27):
    tune('avx'+str(i),'avx17',arrival_gate=.75142,late_onset=.75157,late_thumb=.123,
         late_middle=middle)

for i,gate in enumerate([.75157,.75150,.75134,.75125,.75115,.75104],31):
    tune('avx'+str(i),'avx17',arrival_gate=gate,late_onset=.75157,late_thumb=.123,
         late_middle=-.02,seat_opposition=.097)

for i,trim in enumerate([.73,.78,.83,.88,.93,.98,.70,.716,.742,.756,.798,.816],37):
    tune('avx'+str(i),'avx17',arrival_trim=trim,arrival_gate=.75142,
         late_onset=.75157,late_thumb=.123,late_middle=-.02,seat_opposition=.097)


def sha(path):
    with path.open('rb') as s:
        return hashlib.file_digest(s,'sha256').hexdigest()


def savejson(p,a):
    p.write_text(json.dumps(a,indent=2,allow_nan=False)+'\n',encoding='utf8')


def smooth(x):
    s=np.clip(x,0.,1.)
    return s**3*(10.+s*(-15.+6.*s))


def availability(force):
    # Erode free intervals at native 500 Hz, including contact between camera frames.
    if force.shape!=(16001,6) or not np.isfinite(force).all():
        raise ValueError('expected full contact prior')
    flight=force.reshape(-1,2,3).max(axis=-1)<1.e-6
    out=np.column_stack([distance_transform_edt(v) for v in flight.T])[TICKS]/500.
    # The correction and its derivatives return to zero before the next contact.
    envelope=smooth((out-.140)/.260)
    return envelope*(smooth(GRID/.30)*smooth((GRID[-1]-GRID)/.32))[:,None]


def observation():
    with np.load(LM,allow_pickle=False) as z:
        if (str(z['video_sha256'])!=sha(SOURCE) or not np.array_equal(z['sides'],['right','left'])
            or not np.array_equal(z['time_s'],GRID) or not np.array_equal(z['observed'],z['confidence']>0)):
            raise ValueError('invalid source binding')
        xyz,conf,uv=(z[k] for k in ('xyz','confidence','uv'))
    if (xyz.shape!=(200,2,21,3) or uv.shape!=(200,2,21,2) or conf.shape!=(200,2)
        or not np.isfinite(xyz).all() or not np.isfinite(conf).all()
        or not np.isfinite(uv[conf>0]).all() or np.any((conf<0)|(conf>1))
        or np.min((conf>0).sum(axis=0))<20):
        raise ValueError('invalid or unsupported hand track')
    return xyz,conf,uv


def map_source():
    from auto_sharpa import map_hands,fk_hands
    xyz,conf,uv=observation()
    q,meta=map_hands(xyz,conf)
    if q.shape!=(200,2,22) or not np.isfinite(q).all():
        raise ValueError('invalid Sharpa fit')
    fk=fk_hands(q)
    result=dict(video=sha(SOURCE),landmarks=sha(LM),mapped_frames=200,
                observed=(conf>0).sum(0).tolist(),metrics=meta)
    np.savez_compressed(QFILE,t=GRID,q=q,confidence=conf,fk=fk,
                        landmarks_sha256=result['landmarks'],source_sha256=result['video'])
    result['sha256']=sha(QFILE)
    savejson(OUT/'mapping.json',result)
    print('mapped',result['observed'],q.shape,flush=True)


def image_excursion(uv,conf):
    # Optical axes in a frontal recording. Camera depth is unobservable.
    # Centre the 2D motion in each operating half and project a bounded
    # correction on the robot lateral/vertical plane, never into depth.
    result=np.zeros((200,2,3))
    for h in range(2):
        ix=np.flatnonzero(conf[:,h]>0)
        points=uv[ix,h][:,[0,5,9,13,17]].mean(axis=1)
        length=np.percentile(np.linalg.norm(uv[ix,h,0]-uv[ix,h,9],axis=-1),70)
        diff=(points-np.median(points,axis=0))/max(45.,length)
        xy=np.array([np.interp(GRID,GRID[ix],v) for v in diff.T]).T
        result[:,h,1:]=np.tanh(gaussian_filter1d(xy,2.2,axis=0))*[1.,-1.]
    return result


def wrist_ik(qbody,desired):
    """Local redundant-arm IK, with the baseline palm orientation as a constraint."""
    import mujoco as mj
    from nip_sim import m,qidx
    d=mj.MjData(m)
    u=np.zeros((200,2,7))
    j,jr=np.zeros((2,3,m.nv))
    for k in range(200):
        d.qpos[:]=qbody[k]
        mj.mj_kinematics(m,d)
        mj.mj_comPos(m,d)
        for h,s in enumerate(('right','left')):
            idx=qidx[29*h:29*h+7]-1
            mj.mj_jacBody(m,d,j,jr,m.body(s+'_hand_C_MC').id)
            A=np.vstack((j[:,idx],.13*jr[:,idx]))
            u[k,h]=np.linalg.solve(A.T@A+.035**2*np.eye(7),j[:,idx].T@desired[k,h])
    return u


def plan(key):
    from nip_sim import lo,hi,qidx
    if key not in PROFILES:
        raise ValueError(key)
    OUT.mkdir(exist_ok=True)
    if key in CONTROL:
        from shutil import copyfile
        source,settings=CONTROL[key]
        inp=FEED/(source+'_ref.npz')
        dst=FEED/(key+'_ref.npz')
        meta=json.loads((OUT/(source+'_plan.json')).read_text())
        if sha(inp)!=meta['ref_sha256'] or meta['mapping']!=sha(QFILE):
            raise ValueError('stale prior')
        copyfile(inp,dst)
        meta.update(case=key,motion=source,servo=settings)
        savejson(OUT/(key+'_plan.json'),meta)
        return
    raw=FEED/(BASE+'.npz')
    _,conf,uv=observation()
    with np.load(QFILE) as z:
        if (z['source_sha256'].item()!=sha(SOURCE) or z['landmarks_sha256'].item()!=sha(LM)
            or not np.array_equal(z['confidence'],conf)):
            raise ValueError('stale input')
        human=z['q']
    with np.load(raw) as z:
        qfull=z['body_q'][TICKS]
        qref=z['q'][TICKS].reshape(200,2,29)
        np.testing.assert_array_equal(qref.reshape(200,-1),qfull[:,qidx])
        mask=availability(z['fn'])
    gain,reach,support=PROFILES[key]
    # Interpolated hands fade towards the contact plan. Observed views and
    # short gaps carry a normalized confidence, long gaps never drive the servo.
    weight=gaussian_filter1d(conf,2.25,axis=0)
    weight=np.minimum(1.,weight/np.maximum(.05,np.percentile(weight,65,axis=0)))
    free=mask*weight
    hand=gaussian_filter1d(human,1.7,axis=0)-qref[:,:,7:]
    maxdiff=np.array([.24,.09,.34,.10,.34, .42,.105,.46,.36, .42,.105,.46,.36,
                      .35,.08,.37,.29, .065,.33,.08,.34,.26])
    hand=np.clip(hand,-maxdiff,maxdiff)
    posture=hand*(free*gain)[:,:,None]
    ribbon=smooth(GRID/.6)*smooth((GRID[-1]-GRID)/.6)
    if key in GUARDED:
        posture[:,:,[0,1,2,3,6,10,14,17,19]]*=.075
    else:
        posture[:,:,13:]+=support*hand[:,:,13:]*(ribbon[:,None]*weight*(1-mask))[:,:,None]
    wrist=wrist_ik(qfull,reach*image_excursion(uv,conf))*free[:,:,None]
    d=np.concatenate((wrist,posture),axis=2).reshape(200,58)
    d=gaussian_filter1d(d,1.25,axis=0,mode='constant')
    q=qref.reshape(200,58)
    d=np.clip(d,np.minimum(0.,lo+.007-q),np.maximum(0.,hi-.007-q))
    d*=smooth(GRID[:,None]/.21)*smooth((GRID[-1]-GRID[:,None])/.21)
    for h in range(2):
        d[:,h*29:h*29+20]*=smooth(mask[:,h,None]/.24)
    carry=np.zeros_like(mask)
    scale=np.ones(len(mask))
    if key in GUARDED:
        from auto_guard import safe_scale,contacted,null_motion
        with np.load(raw) as z:
            if key in CLEAR_SPANS:
                # Free reach corridors, identified by swept geometry on bte1.
                f=np.arange(200)
                def zone(l,r,w):
                    return smooth((f-l)/w)*smooth((r-f)/w)
                scale=zone(89,99,4)+zone(178,200,6)+zone(23,44,6)+zone(128,144,5)
            else:
                scale=safe_scale(qfull,z,d)
                if key in ('avx13','avx14') or key in REGULAR:
                    # Suppress sub-frame thumb/forearm near misses detected on swept knots.
                    def notch(frame,width):
                        return smooth((np.abs(np.arange(200)-frame)-width)/5)
                    scale*=notch(47.5,2)*notch(146.5,1.5)*notch(175,1.5)
                    scale*=smooth((np.arange(200)-11)/5)
            carry=contacted(z['fn'])*weight*support
        d*=scale[:,None]
        if key in REGULAR:
            from auto_guard import smooth_residual
            d=smooth_residual(d,REGULAR[key])
        if key in ('avx17','avx18','avx19'):
            # Decay the camera correction early as the left hand returns behind
            # the forearm, before it enters the fourth tactile approach.
            fade=smooth((np.arange(200)-107)/15)
            if key=='avx19':
                d[:,29:36]*=(1.-fade[:,None])
                d[:,36:]*=(1.-.55*fade[:,None])
            else:
                d[:,29:]*=(1.-fade[:,None])
            carry*=1.-fade[:,None]
        if key in ('avx20','avx21','avx22'):
            # With repeated occlusions, wait for the next high-confidence release.
            # Keep the contact program through the second half of the fourth approach.
            left=smooth((48-np.arange(200))/8)
            right=smooth((np.arange(200)-168)/9)
            if key=='avx21':
                right+=smooth((92-np.arange(200))/8)
            d[:,29:]*=left[:,None]
            d[:,:29]*=right[:,None]
            carry*=np.maximum(left,right)[:,None]
        d+=null_motion(qref,hand,carry)
        if np.any(q+d<lo-1.e-5) or np.any(q+d>hi+1.e-5):
            raise ValueError('joint range')
    # Save a complete command spline. Zero pad outside the actual excerpt.
    t=np.arange(801)/25
    full=np.zeros((801,58))
    full[140:340]=d
    plan=FEED/(key+'_ref.npz')
    np.savez_compressed(plan,t=t,dq=full,source_sha256=sha(SOURCE),mapping_sha256=sha(QFILE),
                        baseline_sha256=sha(raw),free=free,mask=mask,prior=q,carry=carry,scale=scale)
    meta=dict(case=key,base=BASE,ref_sha256=sha(plan),base_sha256=sha(raw),
              landmarks=sha(LM),mapping=sha(QFILE),video=sha(SOURCE),gains=PROFILES[key],
              observed_free_frames=((conf>0)&(mask>.1)).sum(0).tolist(),
              active_deg=np.rad2deg(np.max(abs(d.reshape(200,2,29)),axis=(0,2))).tolist(),
              max_speed_rad_s=float(abs(np.diff(full,axis=0)*25).max()))
    print(key,meta['observed_free_frames'],np.round(meta['active_deg'],2),round(meta['max_speed_rad_s'],3),flush=True)
    savejson(OUT/(key+'_plan.json'),meta)


def config(key):
    cfg=json.loads((HERE/'nip_cases.json').read_text())[BASE]
    if key in CONTROL:cfg.update(CONTROL[key][1])
    cfg['fit']+='+'+key+'_ref'
    return cfg


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('keys',nargs='*',choices=None)
    p.add_argument('--map',action='store_true')
    args=p.parse_args()
    if args.map: map_source()
    for key in args.keys: plan(key)
