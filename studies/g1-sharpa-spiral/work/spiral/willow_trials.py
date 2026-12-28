"""Screen both solver rates from independent initial conditions."""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from cove_trials import Rejected, ROOT, early, winding as prior_screen


def thresholds(*args):
    prior_screen(*args)
    name, dt = args[:2]
    ref = json.loads((ROOT/'rdfl4_reed.json').read_text())
    row = ref['pairs'][int(dt == .00025)]
    obs = json.loads((ROOT/(name+'_early.json')).read_text())
    peak = obs['fourth']['peak']
    if peak >= min(row['before_native']['peak'], row['after_native']['peak']):
        raise Rejected()


def screen(*args, screen_only=False):
    name, dt, _, _, _, _, _, path, trace, _ = args
    import numpy as np
    from iris_motion import onset
    from hemlock_evidence import contact_events
    hz=round(1/dt)
    event=contact_events(trace,hz)
    record=ROOT/(name+'_early.json')
    row=json.loads(record.read_text())
    if event['events'] and event['recontacts']==0:
        try:
            row['first_load']=onset(trace,hz,event)
        except ValueError:
            pass
    row['right4_mm']=float(path[round(hz*6.1):round(hz*7.1),0,1].sum())
    record.write_text(json.dumps(row,indent=2,allow_nan=False)+'\n')
    thresholds(*args)
    if screen_only:
        raise Rejected()
    if dt==.0005:
        x=row.get("first_load",{})
        if (x.get("impulse_10ms_mNs",1.)>=.910940 or x.get("impulse_20ms_mNs",4.)>=3.328531
                or x["first_N"]>=.12193877339 or row["fourth"]["peak"]>=12342.82295):
            raise Rejected()
    if dt==.00025:
        x=row.get('first_load',{})
        if (path[:,0,1].sum()>=4.025424167156954 or path[:,0,4].sum()>=.0931746
                or x.get("impulse_10ms_mNs",1.)>=.6628398051122875
                or x.get("impulse_20ms_mNs",3.)>=2.6241838971887304
                or x['first_N']>=.11335490761747233 or row['fourth']['peak']>=18894.887730880328):
            raise Rejected()


def trial(job):
    from nip_sim import simulate
    from functools import partial
    name, dt, cfg, screen_only = job
    if (ROOT/(name+'.npz')).exists():
        raise FileExistsError(name)
    try:
        z = simulate(save=name, dt=dt, winding_review=partial(screen, screen_only=screen_only), unload_review=early, **cfg)
    except Rejected:
        print(name, 'rejected before cutting', flush=True)
        return
    print(name, len(z['q']), z['bad_pairs'], z['uncut_projection'].min(), flush=True)


def launch(pair):
    key, grid, screen_only = pair
    # A rejected run may finish minutes ahead of its neighbours. Let its
    # process return the native cloth buffers and the full reference to the OS.
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    command = [sys.executable, __file__, key, '--grid', grid]
    if screen_only:
        command.append('--screen-only')
    subprocess.run(command, check=True, env=env)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('keys', nargs='+')
    parser.add_argument('--grid', choices=['both','coarse','fine'], default='both')
    parser.add_argument('--jobs', type=int, default=6)
    parser.add_argument('--screen-only',action='store_true',help='Stop at 13.60 s, even if the winding screen passes.')
    args = parser.parse_args()
    grids = [('coarse','',.0005), ('fine','Half',.00025)]
    tasks = [(key,label,args.screen_only) for key in args.keys for label,_,_ in grids
             if args.grid in ('both', label)]
    if len(tasks) != len(set(tasks)):
        parser.error('duplicate trials')
    if len(tasks) == 1:
        config = json.loads(Path(__file__).with_name('nip_cases.json').read_text())
        key,grid,screen_only = tasks[0]
        _,suffix,dt = next(item for item in grids if item[0]==grid)
        trial((key+suffix,dt,config[key],screen_only))
    else:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(launch,tasks))
