"""Run and independently audit one unsupported roll at two integration rates."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import argparse
import numpy as np
import mujoco as mj
from scipy.signal import lfilter
from lift_plan import BASE,design,MASS,RADIUS,HALF
from lift_scene import make,ARM
from lift import run
from lift_audit import metrics,gates,LIMITS
from lift_replay import replay
from sense import Touch

RATES=(2000,4000)
VARIANTS=('lift','nop')

def filename(kind,hz):
    return BASE/f'{kind}2476_{hz}.npz'

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def ensure(cond,note):
    if not cond:raise ValueError(note)

def simulate(job):
    kind,hz=job
    run(hz,closed=kind=='lift',save=filename(*job).stem)

def validate(kind,hz):
    closed=kind=='lift'
    path=filename(kind,hz)
    with np.load(path,allow_pickle=False) as x:z=dict(x)
    with np.load(BASE/'design.npz') as p:m=make(1/hz,dict(p))[0]
    t=z['t']
    ensure(float(z['lift_start'])>0 and int(z['unexpected'])==0,'handoff or collision')
    ensure(all(np.isfinite(v).all() for v in z.values()),'finite')
    ensure(not z['applied'][:,np.setdiff1d(np.arange(m.nv),ARM)].any(),'non-arm torque')
    ensure(not z['ctrl'][:,:43].any() and not z['ctrl'][:,81:124].any(),'unexpected proximal drive')
    r=metrics(m,z)
    r['replay']=a=replay(m,z)
    r['path']=path.name
    r['sha256']=digest(path)
    r['pi_enabled']=closed
    r['failures']=gates(r)
    # Recompute the filter, force requests and tactile decision on the recorded clock.
    alpha=-np.expm1(-1/(hz*.005))
    fb=lfilter([alpha],[1,alpha-1],z['raw'],axis=0)
    np.testing.assert_allclose(z['fb'],fb,atol=1e-11,rtol=1e-11)
    np.testing.assert_array_equal(np.searchsorted(Touch.thresholds,fb,side='right'),z['levels'])
    step=hz//250
    ticks=np.arange(0,len(t),step)
    f=np.zeros_like(z['goal'][ticks])
    f[1:]=fb[ticks[1:]-1,:,:5]
    forces=np.array([2.476,.86,.67,.57,.4])
    valid=((f>.44*forces)&(f<1.7*forces)).all(axis=(1,2))
    # 36 consecutive 4 ms control updates, both hands, all ten channels.
    satisfied=np.convolve(valid.astype(int),np.ones(36),'full')[:len(valid)]==36
    first=t[ticks[np.flatnonzero(satisfied & (t[ticks]>1.6))[0]]]
    ensure(abs(first-r['lift_start_s'])<1e-9,'touch trigger')
    integral=np.zeros((2,5))
    pred=z['goal'][ticks].copy()
    if closed:
        for i,g in enumerate(z['goal'][ticks]):
            error=g-f[i]
            integral=np.clip(integral+.088*error,-2.,6.) if g.any() else np.zeros_like(integral)
            pred[i]=np.maximum(0.,g+integral+.30*error)
    np.testing.assert_allclose(pred,z['press'][ticks],atol=1.e-10,rtol=0.)
    support=z['support']
    ensure(np.min(support[:,2])>=-1.e-8,'table pulling on the roll')
    r['min_table_force_N']=float(np.min(support[:,2]))
    err=MASS*(np.diff(z['v'][:,-4])*hz+9.81)-support[:-1].sum(1)
    air=t>=r['lift_start_s']
    held=t>=r['hold_start_s']
    loaded=np.flatnonzero(support[:,2]>0.)
    r.update(trigger_s=float(first),last_table_load_s=float(t[loaded[-1]]),
             vertical_residual_N=float(np.abs(err).max()),
             mean_support_N=support[held].mean(0).tolist(),
             min_support_N=support[held].min(0).tolist(),
             total_surface_slip_mm=(z['slip_speed'][air].sum(0)*1000./hz).tolist(),
             cone_fraction=float(z['cone_ratio'][air].max()),
             force_rmse_N=float(np.mean((z['raw'][held,:,:5]-z['goal'][held])**2)**.5),
             min_digit_load_N=float(z['raw'][air,:,:5].min()))
    ensure(not z['raw'][t<.5].any() and .98*MASS*9.81<support[(t>.4)&(t<.8),2].mean()<1.02*MASS*9.81,
           'must start unloaded with roll on bench')
    ensure(np.allclose(support[held,:2].sum(1),MASS*9.81,atol=.005) and
           np.all(support[held,:2]>.25*MASS*9.81) and not support[held,2].any(),'weight balance')
    ensure(a['roll_free'] and a['no_other_support'] and not a['other_contact_steps'] and
           a['max_replay_error_N']<.001 and a['max_balance_error_N']<.001 and
           a['max_impulse_error_Ns']<1.e-6 and a['max_position_error_m']<1.e-8 and
           a['max_rotation_error_rad']<1.e-8 and a['max_orphan_channel_N']<1.e-6 and
           a['max_airborne_impulse_bound_excess_Ns']<1.e-6 and a['hold_two_hands_fraction']==1.,'physical audit')
    if closed:
        ensure(not r['failures'],r['failures'])
        ensure(r['min_digit_load_N']>.05 and r['cone_fraction']<1. and
               np.max(r['total_surface_slip_mm'])<5 and r['force_rmse_N']<.1 and
               r['vertical_residual_N']<.001 and t[-1]-r['hold_start_s']>=3.-1.e-9,'full hold')
    print(kind,hz,'gap',r['min_clearance_mm'],'slip',np.max(r['total_surface_slip_mm']),
          'drift',r['hold_drift_mm'],'support',r['mean_support_N'],flush=True)
    return r

def main(verify):
    jobs=[(s,h) for s in VARIANTS for h in RATES]
    if not verify:
        np.savez(BASE/'design.npz',**design())
        with ProcessPoolExecutor(max_workers=4) as pool:list(pool.map(simulate,jobs))
    rows=[validate(*job) for job in jobs]
    with np.load(filename('lift',2000)) as a,np.load(filename('lift',4000)) as b:
        np.testing.assert_allclose(a['t'],b['t'][::2],atol=1e-10,rtol=0.)
        delta=1000.*np.linalg.norm(a['q'][:,-7:-4]-b['q'][::2,-7:-4],axis=1)
        joint=abs(a['q'][:,:84]-b['q'][::2,:84])
        max_pos=float(delta.max())
        max_angle=float(joint.max())
    ensure(max_pos<1. and max_angle<.02,'different clocks diverged')
    for i in range(2):
        ensure(rows[i]['force_rmse_N']<rows[i+2]['force_rmse_N'],'force ablation')
    doc=dict(mujoco=mj.__version__,design_sha256=digest(BASE/'design.npz'),
             object=dict(mass_kg=MASS,width_m=2*HALF,radius_m=RADIUS,friction=.8),
             limits=LIMITS,max_clock_delta_mm=max_pos,max_joint_delta_rad=max_angle,runs=rows)
    destination=BASE/'verified_lift.json'
    if destination.exists() and verify:
        ensure(json.loads(destination.read_text())==doc,'existing receipt mismatch')
    else:destination.write_text(json.dumps(doc,allow_nan=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print('verified',max_pos,max_angle)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--verify-only',action='store_true')
    main(a.parse_args().verify_only)
