"""Run video-conditioned variants with independent dynamics on each clock."""
import os
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
from relay_plan import PROFILES, FEED, OUT, LM, QFILE, config, sha, savejson


def touchdown(name,dt,unload,fourth_left):
    from catch_evidence import fourth
    trace=fourth(fourth_left,round(1/dt))
    t=11.68+(np.arange(len(fourth_left)-3)+1.5)*dt
    jerk=np.abs(np.diff(fourth_left,axis=0,n=3))/dt**3
    trace['stages']=[float(jerk[(t>=a)&(t<b)].max()) for a,b in
                     [(11.7,11.91),(11.91,11.94),(11.94,12.02),(12.02,12.70)]]
    savejson(OUT/(name+'_peak.json'),trace)
    print(name,'fourth',trace,flush=True)
    if os.getenv('AUTO_EARLY_VETO')=='1':
        from relay_plan import BASE
        base=BASE+('Half' if dt==.00025 else '')
        with np.load(FEED/(base+'.npz')) as z:
            limit=fourth(z['fourth_left'],round(1/dt))['peak']
        if trace['peak']>1.05*limit:
            raise ValueError('fourth peak veto')


def wound(name,dt,hold,ax,peak,fouls,stats,slip,release,signals):
    detail=dict(axial_mm=float(ax),min_pinch_N=float(hold),collisions=int(fouls),
                tension_N=[float(stats[:,1].min()),float(stats[:,1].max())],
                slip_mm=slip[:,0].sum(axis=0).tolist())
    savejson(OUT/(name+'_wind.json'),detail)
    print(name,detail,flush=True)
    if fouls or ax>=5 or stats[:,1].min()<=0:
        raise ValueError('winding failed')


def run(key,fine):
    from nip_sim import simulate
    from nip_validate import validate
    name=key+('Half' if fine else '')
    raw=FEED/(name+'.npz')
    if raw.exists():
        raise FileExistsError(raw)
    reference=FEED/(key+'_ref.npz')
    token=sha(reference)
    with np.load(reference) as p:
        if p['mapping_sha256'].item()!=sha(QFILE):
            raise RuntimeError('outdated mapping')
    z=simulate(dt=.00025 if fine else .0005,save=name,winding_review=wound,unload_review=touchdown,**config(key))
    if not (len(z['q'])==16001 and token==sha(reference)):
        raise ValueError('incomplete or modified')
    savejson(OUT/(name+'_run.json'),dict(case=name,sha256=sha(raw),ref_sha256=token,
        mapping_sha256=sha(QFILE),landmarks_sha256=sha(LM)))
    del z
    validate(name,True,False,False)


def worker(spec):
    key,clock,mode=spec
    name=key+('Half' if clock=='fine' else '')
    cmd=[sys.executable,'-u',__file__,key,'--one',clock]
    if mode: cmd.append('--audit')
    print('start',name,flush=True)
    log=OUT/(name+('_audit' if mode else '')+'.log')
    with log.open('w') as fp:
        code=subprocess.run(cmd,stdout=fp,stderr=subprocess.STDOUT).returncode
    print(name,code,log.read_text(errors='replace')[-380:],flush=True)
    return code

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('keys',nargs='+',choices=sorted(PROFILES))
    p.add_argument('--one',choices=('coarse','fine'))
    p.add_argument('--grid',choices=('coarse','fine','both'),default='both')
    p.add_argument('--audit',action='store_true')
    p.add_argument('--jobs',default=6,type=int)
    a=p.parse_args()
    if a.one:
        key,=a.keys
        if a.audit:
            from birch_trials import check_one
            name=key+('Half' if a.one=='fine' else '')
            check_one(name)
            logs={k:sha(FEED/(name+'_'+k+'.json')) for k in ('audit','left','right','left_thumb',
                'web','hands','dense','hub','self','palm','gap','reservegap','cmc','shell')}
            savejson(OUT/(name+'_inspected.json'),dict(case=name,sha256=sha(FEED/(name+'.npz')),logs=logs))
        else:
            run(key,a.one=='fine')
    else:
        tasks=[(k,c,a.audit) for k in dict.fromkeys(a.keys) for c in ['coarse','fine']
               if a.grid in ('both',c)]
        with ThreadPoolExecutor(a.jobs) as pool:
            results=list(pool.map(worker,tasks))
        if any(results): raise SystemExit(1)
