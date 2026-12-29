"""Paired retests on a spring-loaded test fixture. No hardware or transfer claims."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
from concurrent.futures import ProcessPoolExecutor
import json
from hashlib import sha256
import numpy as np
import mujoco as mj
from grip import run
from apparatus import OUT, references, scene
from sense import Touch
from scipy.signal import lfilter

RATES=(2000,4000)
LOADS=(12.,-12.,0.)

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def label(hz,load,closed):
    return f'grip_{hz}_{int(load)}_'+('touch' if closed else 'off')

def job(args):
    hz,load,closed=args
    z=run(dt=1/hz,load_N=load,closed=closed)
    path=OUT/(label(*args)+'.npz')
    np.savez_compressed(path,**z,hz=hz,load_N=load,closed=closed)
    return measure(path)

def check(cond,note):
    if not cond:raise RuntimeError(note)

def measure(path):
    with np.load(path,allow_pickle=False) as f:z=dict(f)
    hz=int(z['hz'])
    closed=bool(z['closed'])
    load=float(z['load_N'])
    t=np.arange(round(5.4*hz))/hz
    x=np.load(OUT/'reference.npz')
    m,d,ids,obj,sup=scene(1./hz,x['ref'],x['ctr'],x['B'])
    check(path.stem==label(hz,load,closed) and all(np.isfinite(v).all() for v in z.values()),'wrong trace')
    check(z['q'].shape==(len(t),86) and m.nu==162 and m.na==162,'model')
    check((z['ctrl']>=0.).all() and (z['ctrl']<=1.).all(),'excitation bounds')
    # Reconstruct the tactile interface at every step from raw force alone.
    alpha=-np.expm1(-1./(hz*.005))
    estimate=lfilter([alpha],[1.,alpha-1.],z['raw'],axis=0)
    np.testing.assert_allclose(z['fb'],estimate,atol=2e-12,rtol=1e-12)
    np.testing.assert_array_equal(z['levels'],np.searchsorted(Touch.thresholds,estimate,side='right'))
    # A control tick must use the previous integrated sample, never the current load.
    ticks=np.arange(0,len(t),hz//250)
    observed=np.zeros_like(z['target'][ticks])
    observed[1:]=estimate[ticks[1:]-1,:,:5]
    accum=np.zeros((2,5))
    requests=z['target'][ticks].copy()
    if closed:
        for j,(target,feedback) in enumerate(zip(z['target'][ticks],observed)):
            err=target-feedback
            accum=np.where(target>0,np.clip(accum+(22./250.)*err,-2.,6.),0.)
            requests[j]=np.maximum(0.,target+accum+.30*err)
    np.testing.assert_allclose(requests,z['press'][ticks],atol=1.e-10,rtol=0.)
    np.testing.assert_array_equal(np.repeat(z['press'][ticks],hz//250,axis=0),z['press'])
    # Recompute raw forces independently at sampled states, including the push.
    sensor=Touch(m,obj,1/hz)
    errors=[]
    for i in range(0,len(t),hz//20):
        d.qpos[:]=z['q'][i]
        d.qvel[:]=z['v'][i]
        d.act[:]=z['act'][i]
        d.ctrl[:]=z['ctrl'][i]
        d.qacc_warmstart[:]=0.
        mj.mj_fwdPosition(m,d)
        mj.mj_fwdVelocity(m,d)
        d.qfrc_applied[sup]=d.qfrc_bias[sup]
        d.qfrc_applied[-2:]=z['load'][i]*np.array([1.,-1.])
        mj.mj_forward(m,d)
        sensor.update(d)
        errors.append(abs(sensor.raw-z['raw'][i]).max())
    check(max(errors)<.005,'failed replay')
    held=(t>=1.50)&(t<3.94)
    during=(t>=2.)&(t<3.4)
    forces=z['raw'][:,:,:5]
    diff=forces-z['target']
    limit=m.jnt_range[:84]
    margin=float(min((z['q'][:,:84]-limit[:,0]).min(),(limit[:,1]-z['q'][:,:84]).min()))
    rms=lambda a:float(np.mean(a**2)**.5)
    lower=float(forces[held].min())
    released=bool((z['raw'][t>=5.10]==0.).all())
    peak=float(z['raw'].max())
    penetration=-1000.*float(z['min_gap'].min())
    if closed:
        check(released and margin>=0 and lower>.5 and peak<3. and penetration<.18 and
              rms(diff[held])<.15 and z['ctrl'].max()<.98,'feedback constraints '+path.stem)
    return dict(run=path.stem,hz=hz,closed=closed,external_load_N=load,
                sha256=digest(path),steps=len(t),hold_rms_N=rms(diff[held]),push_rms_N=rms(diff[during]),
                per_hand_hold_rms_N=[rms(diff[held,i,:]) for i in (0,1)],
                hold_mean_N=forces[held].mean(0).tolist(),target_N=z['target'][round(2*hz)].tolist(),
                min_raw_finger_N=lower,peak_raw_N=peak,max_overlap_mm=penetration,
                limit_margin_rad=margin,max_excitation=float(z['ctrl'].max()),final_300ms_unloaded=released,
                max_slider_excursion_mm=1000.*float(abs(z['q'][:,-2:]).max()),
                max_replay_error_N=float(max(errors)),replayed_states=len(errors))

def verify(rows):
    by_name={r['run']:r for r in rows}
    differences={}
    for load in LOADS:
        for hz in RATES:
            a,b=[by_name[label(hz,load,c)] for c in (True,False)]
            check(a['hold_rms_N']<b['hold_rms_N'] and a['push_rms_N']<b['push_rms_N'],'ablation')
            with np.load(OUT/(a['run']+'.npz')) as x,np.load(OUT/(b['run']+'.npz')) as y:
                for k in ['target','load']:np.testing.assert_array_equal(x[k],y[k])
                np.testing.assert_array_equal(x['q'][0],y['q'][0])
                check(not np.array_equal(x['ctrl'],y['ctrl']),'unchanged excitations')
        p,q=[OUT/(label(h,load,True)+'.npz') for h in RATES]
        with np.load(p) as x,np.load(q) as y:
            delta=x['q']-y['q'][::2]
            differences[str(int(load))]=dict(joints_rad=float(abs(delta[:,:84]).max()),
               slides_mm=1000.*float(abs(delta[:,84:]).max()),
               raw_force_rms_N=float(np.mean((x['raw'][:,:,:5]-y['raw'][::2,:,:5])**2)**.5))
            check(abs(delta[:,:84]).max()<.02 and abs(delta[:,84:]).max()<.0002,'clock divergence')
    return differences

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--verify-only',action='store_true')
    opt=p.parse_args()
    jobs=[(h,f,c) for f in LOADS for h in RATES for c in (True,False)]
    if opt.verify_only:
        prior=json.loads((OUT/'results.json').read_text())
        rows=[measure(OUT/(label(*a)+'.npz')) for a in jobs]
        check(prior['runs']==rows,'receipt mismatch')
    else:
        ref,ctr,B=references()
        np.savez(OUT/'reference.npz',ref=ref,ctr=ctr,B=B)
        with ProcessPoolExecutor(max_workers=4) as pool:rows=list(pool.map(job,jobs))
    diffs=verify(rows)
    if not opt.verify_only:
        data=dict(mujoco=mj.__version__,source_manifest=digest(OUT/'source_check.json'),
          reference=digest(OUT/'reference.npz'),scope='bilateral derivative, supported arms, compliant handles',
          hold_s=[1.50,3.94],perturb_s=[2.,3.40],runs=rows,difference=diffs)
        (OUT/'results.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
    else:
        check(prior['difference']==diffs and prior['reference']==digest(OUT/'reference.npz')
              and prior['source_manifest']==digest(OUT/'source_check.json'),'manifest mismatch')
    print('verified',len(rows),'simulations',diffs)
