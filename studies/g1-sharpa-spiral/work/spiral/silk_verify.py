"""Triage complete log pairs without changing acceptance conditions."""
from nip_batch import *
import concurrent.futures as futures
import math

def result(case):
    start=time.monotonic()
    for name in (case,case+'Half'):
        path=work/(name+'.npz')
        while not zipfile.is_zipfile(path):
            if time.monotonic()-start>620:raise TimeoutError(name)
            time.sleep(4)
        with np.load(path) as z:
            print(name,'tension',float(z['tension_low']),'fouls',int(z['bad_pairs']),flush=True)
            if len(z['q'])!=16001 or z['tension_low']<=0 or z['bad_pairs'] or z['limits_hit']:return
        if name.endswith('Half'):
            with np.load(work/(case+'.npz')) as a,np.load(path) as b:
                delta=1e3*np.linalg.norm(a['x']-b['x'],axis=1).max()
            print(case,'position delta',round(float(delta),4),flush=True)
            if not math.isfinite(delta) or delta>=.5:return
        # No writes to the robot export from concurrent workers.
        evaluate(name)
        if not test(name,'audit')['pass'] or any(not test(name,x)['clear'] for x in ('left','right')):return
        if test(name,'hub')['full']['over_0p01mm']:return
        if not test(name,'hands')['hand_clear'] or max(test(name,'web')['penetration_mm'])>0:return
    print('ready for pair validation',case,flush=True)
if __name__=='__main__':
    with futures.ThreadPoolExecutor(max_workers=4) as pool:
        jobs=[pool.submit(result,key) for key in sys.argv[1:]]
        for task in futures.as_completed(jobs):task.result()

