"""Early rejection of physical failures during tuning. Always integrate winners from pickup."""
import os,sys,json
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[var]='1'
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

class Rejected(Exception):
    pass

def screen(name,dt,pinch,drift,peak,bad,f,path,trace,logs):
    from nip_release import folder
    from winding_check import grip
    from glide_evidence import unload
    events=grip(logs)
    off=unload(trace,dt)
    strong=min(e['strong_overlap_ms'] for e in events)
    receive=min(min(e['sensed_min_N'],e['pad_min_N']) for e in events)
    force=f[:,1]
    half=dt==.00025
    min_N=float(force.min())
    p01=float(np.quantile(force,.01))
    passed=bool(not bad and min_N>(.10711078 if half else .10064473) and p01>.12
        and force.std()<(.1344 if half else .1334) and peak<8 and force.max()<=.85
        and drift<(3.07989168 if half else 3.18544418) and pinch>=(4.32172 if half else 4.31198)
        and strong>=180 and receive>=2 and all(x['free_before_rim_ms']>10 and
            x['duration_ms']<40 and x['contact_motion_mm']<3. for x in off))
    record=dict(name=name,dt=dt,passed_screen=passed,minimum=min_N,at=float(f[force.argmin(),0]),
                p01=p01,std=float(force.std()),pressure=float(receive),overlap=strong,
                pinch=float(pinch),peak=float(peak),drift_mm=float(drift),collisions=bad,
                withdraw=off,slip_mm=path[:,0].sum(0).tolist())
    (folder/(name+'_screen.json')).write_text(json.dumps(record,indent=2,allow_nan=False))
    print(name,passed,np.round([min_N,p01,force.std(),drift,pinch,receive,strong,bad],5),flush=True)
    if not passed:raise Rejected()

def run(case):
    from nip_sim import simulate, work
    key,params,half=case
    name=key+('Half' if half else '')
    if (work/(name+'.npz')).exists():raise FileExistsError(name)
    try:
        z=simulate(dt=.00025 if half else .0005,save=name,winding_review=screen,**params)
    except Rejected:
        return
    print(name,'finished',len(z['q']),z['limits_hit'],z['bad_pairs'],flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('keys',nargs='+')
    p.add_argument('--jobs',type=int,default=6)
    args=p.parse_args()
    cases=json.loads(Path(__file__).with_name('nip_cases.json').read_text())
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(run,[(key,cases[key],half) for key in args.keys for half in range(2)]))

