"""Cold-verify both MS-Human-700 clocks before publishing a matched pair.

By default this runs the controller. To recheck existing full-length logs,
set MSH_TRACE_DIR to a folder containing candidate_2000.npz and
candidate_4000.npz. That mode verifies recorded dynamics, not regeneration
by the current controller. Neither path uses any precomputed audit results.
"""
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'

import mujoco as mj
import numpy as np
import scipy
from alternate import scene
from alternate_fit import build
from balance import DAMPING, DIR, DT_CONTROL, run
from balance_audit import LIMITS, audit
from balance_review import RATES, review


def _sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def _write(path,doc):
    path.write_text(json.dumps(doc,indent=2,allow_nan=False,
                               default=lambda x:x.item())+'\n',encoding='utf-8')


def _candidate(root,hz):
    return root/f'candidate_{hz}.npz'


def verify(hz,tmp,source=None):
    tmp=Path(tmp)
    with np.load(tmp/'grasp.npz',allow_pickle=False) as plan:
        p=dict(plan)
    events={}
    if source is None:
        model,z=run(hz,p=p)
    else:
        # Rebuild the same free roll and contact model. Only states and logs
        # are read from the candidate. No serialized solver or cached gates.
        model,*_=scene(hz,p)
        with _candidate(source,hz).open('rb') as stream:
            events['candidate_sha256']=hashlib.file_digest(stream,'sha256').hexdigest()
            stream.seek(0)
            with np.load(stream,allow_pickle=False) as data:
                z=dict(data)
    if abs(model.opt.timestep-1./hz)>1.e-12 or float(z['final_start'])<0:
        raise ValueError(f'Incomplete transfer or wrong physics clock at {hz} Hz')
    r=audit(model,z)
    b=r['balance']
    c=b['current']
    print(hz,'lift peak',c['lift_peak'],'closing RMS',c['rms_jerk_rad_s3']['closing']['both'],
          'saturated digit-ms',c['whole']['finger_ms'],'load N s',c['whole']['total_load_Ns'],
          'stage improved',b['stage_improved'],'ten clear',b['all_ten_clear'],
          'failures',r['failures'],flush=True)
    if (r['failures'] or not b['stage_improved'] or not b['all_ten_clear']
            or b['strict_failures'] or b['improvement_failures'] or b['inherited_failures']):
        raise ValueError((hz,r['failures'],'Balance verification failed'))
    path=tmp/f'checked_{hz}.npz'
    np.savez_compressed(path,**z)
    events['trace_sha256']=_sha(path)
    return dict(hz=hz,events=events,failures=[],audit=r)


def main():
    value=os.environ.get('MSH_TRACE_DIR')
    source=None
    if value is not None:
        if not value.strip():
            raise ValueError('Empty MSH_TRACE_DIR')
        source=Path(value).expanduser().resolve(strict=True)
        for hz in RATES:
            if not _candidate(source,hz).is_file():
                raise FileNotFoundError(_candidate(source,hz))
    DIR.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=DIR) as folder:
        tmp=Path(folder)
        np.savez(tmp/'grasp.npz',**build(scale=1.4,reach=-.024))
        with ProcessPoolExecutor(max_workers=len(RATES)) as pool:
            jobs=[pool.submit(verify,hz,tmp,source) for hz in RATES]
            trials=[j.result() for j in jobs]
        doc=dict(failures=[],mujoco=mj.__version__,numpy=np.__version__,scipy=scipy.__version__,
                 daqp=version('daqp'),clarabel=version('clarabel'),
                 source='candidate_replay' if source else 'controller_run',
                 grasp_sha256=_sha(tmp/'grasp.npz'),limits=LIMITS,trials=trials,
                 assumptions=dict(roll_mass_kg=.11,roll_diameter_mm=48.,width_mm=200.,
                     initial_y_offset_mm=0.,sliding_mu=.8,spin_m=.004,rolling_m=.003,
                     controller_s=DT_CONTROL,middle_ring_mcp_pip_dip_damping_Nms_rad=DAMPING))
        diagnostics=review(tmp,pending=doc)
        _write(tmp/'balance_review.json',diagnostics)
        doc['review_sha256']=_sha(tmp/'balance_review.json')
        _write(tmp/'verified_balance.json',doc)
        # Consumers verify both digests. Publish the manifest last so a
        # partially replaced pair can never pass the demo or CSV readers.
        for row in trials:
            hz=row['hz']
            (tmp/f'checked_{hz}.npz').replace(DIR/f'accepted_{hz}.npz')
        for file in ('grasp.npz','balance_review.json','verified_balance.json'):
            (tmp/file).replace(DIR/file)
        print('Verified both clocks',DIR/'verified_balance.json',flush=True)


if __name__=='__main__':
    main()
