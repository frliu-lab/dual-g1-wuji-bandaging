"""Produce paired, independently replayed MS-Human-700 handoff recordings."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import os

for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'

import numpy as np
import mujoco as mj
import scipy

from shared import run, DIR, DAMPING, DT_CONTROL
from alternate_fit import build
from shared_audit import audit, LIMITS


def verify(hz,tmp):
    model,z=run(hz)
    if float(z['final_start'])<0:
        raise ValueError(f'Incomplete transfer at {hz} Hz')
    for tag in ('return_start','final_start'):
        print(hz,tag,z[tag],flush=True)
    r=audit(model,z)
    for key in ('all','closing','lift','receive','release_tail'):
        v=r['shared'][key]
        print(hz,key,v['peak_cone'],v['saturated_steps'],v['slip_mm'],flush=True)
    print(hz,'native audit',r['failures'],flush=True)
    if r['failures']:
        raise ValueError((hz,r['failures']))
    path=Path(tmp)/f'accepted_{hz}.npz'
    np.savez_compressed(path,**z)
    with path.open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    print(hz,'peak R little finger throughout independent support',
          r['right']['free_span']['peak_cone'][4],'slip',r['max_slip_mm'],flush=True)
    return dict(hz=hz,events=dict(trace_sha256=digest),failures=[],audit=r)


def main():
    np.savez(DIR/'grasp.npz',**build(scale=1.4,reach=-.024))
    with TemporaryDirectory(dir=DIR) as tmp, ProcessPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(verify,hz,tmp) for hz in (2000,4000)]
        trials=[j.result() for j in jobs]
        metadata=dict(failures=[],mujoco=mj.__version__,numpy=np.__version__,scipy=scipy.__version__,
                      limits=LIMITS,trials=trials,assumptions=dict(
                      roll_mass_kg=.11,roll_diameter_mm=48.,width_mm=200.,initial_y_offset_mm=0.,
                      sliding_mu=.8,spin_m=.004,rolling_m=.003,controller_s=DT_CONTROL,
                      middle_ring_mcp_pip_dip_damping_Nms_rad=DAMPING))
        dest=Path(tmp)/'verified_shared.json'
        dest.write_text(json.dumps(metadata,indent=2,allow_nan=False,
                        default=lambda x:x.item())+'\n',encoding='utf-8')
        for r in trials:
            path=Path(tmp)/f"accepted_{r['hz']}.npz"
            path.replace(DIR/path.name)
        dest.replace(DIR/dest.name)


if __name__=='__main__':
    main()
