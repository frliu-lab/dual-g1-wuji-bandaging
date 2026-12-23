"""Replay elmd0 with original 32 s plans. Stop after recording all four transfers."""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[var]='1'
from pathlib import Path
import json
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from ash_metrics import verify_common


class Captured(Exception):
    pass


def reference(suffix):
    from nip_sim import simulate,work
    key = 'elmd0'+suffix
    params = json.loads(Path(__file__).with_name('nip_cases.json').read_text())['elmd0']
    dt = .00025 if suffix else .0005
    def capture(_,step,unload,fourth):
        with np.load(work/(key+'.npz')) as raw:
            if not dt == step == float(raw['dt']):
                raise ValueError('reference clock')
            verify_common(unload,round(1/dt),raw['q'][:,36:58])
            np.testing.assert_array_equal(fourth,raw['fourth_left'])
        np.save(work/(key+'_ash_reference.npy'),unload)
        print(key,'reference windows match',unload.shape,flush=True)
        raise Captured()
    try:
        simulate(dt=dt,save='',unload_review=capture,**params)
    except Captured:
        return
    raise RuntimeError('missing hand-back observations')


if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(reference, ('','Half')))
