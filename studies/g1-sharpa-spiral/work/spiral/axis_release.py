"""Recheck the measured pair, package lossless evidence and optionally render."""
from pathlib import Path
import sys,subprocess,os
from concurrent.futures import ThreadPoolExecutor
from axis_check import verify

HERE=Path(__file__).resolve().parent

def job(name,*args):
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    subprocess.run([sys.executable,str(HERE/(name+'.py')),*args],check=True,env=env)

def video_pair(key,detail):
    flags=['--detail'] if detail else []
    job('wbc_movie','--nip',key,*flags)
    job('nip_media',key,*flags)

def run(key,render=False,local=False,*,review=verify,movie='axis_movie'):
    job('nip_pair',key)
    job('nip_release',key)
    for name in (key,key+'Half'):
        if not (HERE.parents[1]/'outputs/video_retarget/feed'/(name+'_dense.json')).is_file():
            job('axis_mesh',name)
    job('silk_stats',key,key+'Half')
    review(key)
    job('axis_evidence',key)
    # Retain compact 25 Hz playback separately from solver-rate evidence.
    from nip_release import folder
    import numpy as np
    with np.load(folder/(key+'_robot.npz')) as src:
        z=dict(src)
        z['web']=z['web'][:,:int(z['rows'].max())+1].astype('f')
        np.savez_compressed(folder/(key+'_playback.npz'),**z)
    if render:
        with ThreadPoolExecutor(max_workers=3) as pool:
            tasks=[pool.submit(video_pair,key,True),pool.submit(job,movie,key)]
            if local:tasks.append(pool.submit(video_pair,key,False))
            for task in tasks:task.result()

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('key')
    p.add_argument('--render',action='store_true')
    p.add_argument('--local-reference',action='store_true')
    a=p.parse_args()
    run(a.key,a.render,a.local_reference)

