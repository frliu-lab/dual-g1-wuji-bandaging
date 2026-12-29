"""Rebuild both clocks, check native-step contact loads, then seal the pair for rendering."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
import scipy

from transfer import scene, run, DIR, SPIN_M, ROLLING_M, AXIAL_OFFSET_MM, DT_CONTROL
from transfer_fit import build
from transfer_audit import metrics, gates, LIMITS
from transfer_replay import replay, validate


def digest(path):
    with path.open('rb') as fp:
        h=sha256()
        for part in iter(lambda:fp.read(2**20),b''):
            h.update(part)
        return h.hexdigest()


def check(hz,folder,existing):
    if existing:
        with np.load(DIR/f'trial_{hz}.npz') as record:
            z=dict(record)
        with np.load(DIR/'grasp.npz') as p:
            m,_,_,_=scene(hz,dict(p))
    else:
        m,z=run(hz)
    if float(z['solo_start'])<=0:
        raise ValueError(f'{hz} Hz did not complete tactile handoff')
    main=metrics(m,z)
    failures=gates(main)
    if failures:
        raise ValueError((hz,failures))
    native=replay(m,z)
    failures=validate(native)
    if failures:
        raise ValueError((hz,failures))
    # Enforce an additional surface-slip check starting at first contact.
    # Find the final left touch, including any brief recontact before retreat.
    last=int(np.flatnonzero(z['raw'][:,1].max(axis=1)>0)[-1])
    path=np.array(native['whole_trace_surface_slip_mm'])
    if path.max()>LIMITS['slip_mm'] or z['t'][last]>=z['withdraw_start']:
        raise ValueError('Excessive slip or donor dragging during withdrawal')
    support=z['support'][last+1:]
    if support[:,1:].any():
        raise ValueError('Contact after release')
    native_hold=z['t']>=float(z['hold_start'])
    solo=z['t']>=float(z['solo_start'])
    five_min=z['raw'][native_hold,0,:5].min(axis=0)
    if five_min.min()<=.05:
        raise ValueError('Any receiver digit below 50 mN after lift')
    p=Path(folder)/f'accepted_{hz}.npz'
    np.savez_compressed(p,**z)
    extra=dict(last_left_contact_s=float(z['t'][last]),right_only_s=float(z['t'][-1]-z['t'][last+1]),
               right_only_mean_N=float(support[:,0].mean()),first_contact_slip_mm=path.max(axis=1).tolist(),
               right_min_digit_after_lift_N=five_min.tolist(),
               right_solo_cone_saturated_fraction=(z['cone_ratio'][solo,0,:5]>=.999999).mean(axis=0).tolist(),
               solo_vertical_range_mm=1000.*float(np.ptp(z['q'][solo,-5])),
               trace_sha256=digest(p))
    print('verified',hz,len(z['t']),extra,flush=True)
    return dict(hz=hz,metrics=main,replay=native,events=extra,failures=[])


def main(existing=False):
    if not existing:
        np.savez(DIR/'grasp.npz',**build())
    clocks=(2000,4000)
    with TemporaryDirectory(dir=DIR) as tmp, ProcessPoolExecutor(2) as pool:
        jobs=[pool.submit(check,hz,tmp,existing) for hz in clocks]
        trials=[job.result() for job in jobs]
        summary=dict(mujoco=mj.__version__,numpy=np.__version__,scipy=scipy.__version__,limits=LIMITS,
                     assumptions=dict(roll_mass_kg=.110,roll_diameter_mm=48.,width_mm=200.,
                                      initial_y_offset_mm=-AXIAL_OFFSET_MM,sliding_mu=.80,spin_m=SPIN_M,
                                      rolling_m=ROLLING_M,control_period_s=DT_CONTROL),
                     trials=trials)
        receipt=Path(tmp)/'verified_transfer.json'
        receipt.write_text(json.dumps(summary,default=lambda x:x.item(),allow_nan=False,
                                      ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        for hz in clocks:
            p=Path(tmp)/f'accepted_{hz}.npz'
            p.replace(DIR/p.name)
        receipt.replace(DIR/receipt.name)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify-existing',action='store_true',help='Audit previously integrated trial_*.npz')
    main(parser.parse_args().verify_existing)
