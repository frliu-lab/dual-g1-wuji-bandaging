"""Run independent candidate trials from pickup, with the same cloth and friction."""
import os,sys,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np

def run(args):
    from nip_sim import simulate,work
    from winding_check import grip
    key,opts,half,full=args
    name=key+('Half' if half else '')
    if full and (work/(name+'.npz')).exists():raise FileExistsError(name)
    start=time.monotonic()
    try:
        z=simulate(dt=.00025 if half else .0005,save=name if full else '',end=26.4 if full else 8.,**opts)
    except RuntimeError as e:
        if not str(e).startswith('Abort transfer'):raise
        print(name,'REJECTED',str(e),flush=True)
        return False
    fs=z['force_stats']
    a=fs[:,1]
    fn=z['fn']
    spans=np.diff(np.flatnonzero(np.diff(np.r_[False,fn.min(1)>.8,False])).reshape(-1,2),axis=1).ravel()*2
    if len(fn)<6801 or (full and len(fn)!=16001):raise RuntimeError('Incomplete simulation '+name)
    sl=slice(2800,6780)
    load=fn[sl]>.5
    sliding=(z['factor'][sl][1:,:,0]<.999)&load[1:]&load[:-1]
    displacement=(abs(np.diff(z['h'][sl],axis=0))*1000*sliding).sum(0)
    jumps=np.degrees(np.abs(np.diff(z['q'][::20,43]))).max()
    floor=[e['sensed_min_N'] for e in grip(z)]
    print(name,'min,at,max,q01,slip,pinch,peak,roll,ms<.05',np.round([a.min(),fs[a.argmin(),0],a.max(),np.quantile(a,.01),z['max_loaded_axial_mm'],z['min_pinch'],z['max_load'],np.max(np.linalg.norm(z['x']-z['logkey'][:,3:6],axis=1))*1000,np.sum(a<.05)*z['dt']*1000],5),'overlap',spans,'pad',np.round(floor,3),'bad',z['bad_pairs'],'stops',z['limits_hit'],'path,index,deg,raw',np.round([displacement.sum(),displacement[1],jumps,z['slip_log'][:,0,:].sum()],3),flush=True)
    return True

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('keys',nargs='+')
    p.add_argument('--both',action='store_true')
    p.add_argument('--full',action='store_true')
    p.add_argument('--jobs',type=int,default=6)
    args=p.parse_args()
    for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
    cases=json.loads(Path(__file__).with_name('nip_cases.json').read_text())
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        passed=list(pool.map(run,[(key,cases[key],h,args.full) for key in args.keys for h in range(1+args.both)]))
    if not all(passed):raise SystemExit(1)

