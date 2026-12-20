"""Preserve the complete task, geometry and previous paired motion gates."""
import json
import sys
import numpy as np
from nip_release import folder, require, load_pair
from shift_check import verify as previous
from poise_evidence import BASE, EDGES, read, segments, improves, verify as replay

def verify(key):
    current = previous(key)
    load_pair(BASE)
    old = read(BASE+'_shift')
    require(old['case']==BASE and old['passed'], 'baseline not certified')
    doc = dict(case=key,baseline=BASE,config=current['config'],passed=True,pairs=[],
               order=['right','left'],fixed_window_s=current['fixed_window_s'],edges_s=EDGES)
    bundle = {}
    for i,suffix in enumerate(('', 'Half')):
        dt = current['pairs'][i]['dt_ms']
        pair = dict(dt_ms=dt)
        for role,group,run in (('before',BASE,old),('after',key,current)):
            require(run['pairs'][i]['dt_ms']==dt and all(run['pairs'][i]['gates'].values()),'prior gates')
            name = group+suffix
            row = run['pairs'][i]['after']
            require(row['sha256']==read(name+'_motion')['sha256'], 'trajectory mismatch')
            with np.load(folder/(group+'_shift.npz')) as pack:
                for label in ('arm','q25','j500','force','slip','peak'):
                    field = name+'_'+label
                    bundle[field] = pack[field]
            pair[role] = row
            pair[role+'_right_mm'] = segments(bundle[name+'_slip'],dt*.001)
        gates = improves(pair['before'],pair['after'])
        pair['gates'] = gates
        doc['pairs'].append(pair)
        doc['passed'] &= all(gates.values())
        print(key+suffix,'failed',[k for k,v in gates.items() if not v],flush=True)
    (folder/(key+'_poise.json')).write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
    require(doc['passed'],'right index / left vibration / aperture / grip')
    np.savez_compressed(folder/(key+'_poise.npz'),**bundle)
    replay(key)
    return doc

if __name__=='__main__':
    verify(sys.argv[1])
