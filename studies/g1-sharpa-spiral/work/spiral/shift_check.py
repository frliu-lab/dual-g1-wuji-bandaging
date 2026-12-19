"""Add paired tests against restpad0 without skipping the earlier evaluations."""
import json, sys
from copy import deepcopy
import numpy as np
from nip_release import folder,require,load_pair
from axis_check import read
from reserve_check import verify as previous
from shift_evidence import BASE, FIXED, index_metrics, improves, verify as replay

def verify(key):
    comparison=previous(key)
    load_pair(BASE)
    old=read(BASE+'_reserve')
    require(old['case']==BASE and old['passed'],'prior reserve')
    doc=dict(case=key,baseline=BASE,config=comparison['config'],passed=True,pairs=[],
             order=['right','left'],fixed_window_s=FIXED)
    bundle={}
    for i,suffix in enumerate(('', 'Half')):
        dt=comparison['pairs'][i]['dt_ms']
        records=[]
        for group,run in ((BASE,old),(key,comparison)):
            name=group+suffix
            row=deepcopy(run['pairs'][i]['after'])
            require(row['sha256']==read(name+'_motion')['sha256'],'changed angles')
            with np.load(folder/(group+'_reserve.npz')) as z:
                for label in ('arm','q25','j500','force','slip','peak'):
                    field=name+'_'+label
                    bundle[field]=z[field]
            with np.load(folder/(group+'_glide.npz')) as z:
                row['index']=index_metrics(bundle[name+'_slip'],z[name+'_release'],dt*.001)
            records.append(row)
        gates=improves(*records)
        gates['previous']=all(comparison['pairs'][i]['gates'].values())
        doc['pairs'].append(dict(dt_ms=dt,before=records[0],after=records[1],gates=gates))
        doc['passed'] &= all(gates.values())
        print(key+suffix,'failed',[k for k,v in gates.items() if not v],flush=True)
    (folder/(key+'_shift.json')).write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
    require(doc['passed'],'left donor, contact slip, thumb clearance and load')
    np.savez_compressed(folder/(key+'_shift.npz'),**bundle)
    replay(key)
    return doc
if __name__=='__main__':verify(sys.argv[1])

