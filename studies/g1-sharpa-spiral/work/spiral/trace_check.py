"""Gate on paired solver measurements. Keep the prior task and mesh checks."""
import json, sys
import numpy as np
from nip_release import folder,require,load_pair
from poise_check import verify as previous
from trace_evidence import BASE,EDGES,first_exchange,contact_stats,improves,read,verify as replay

def verify(key):
    current=previous(key)
    load_pair(BASE)
    old=read(BASE+'_poise')
    require(old['case']==BASE and old['passed'],'baseline')
    doc=dict(case=key,baseline=BASE,config=current['config'],passed=True,pairs=[],
             order=['right','left'],edges_s=EDGES,first_split_s=[5.60,6.50,6.60,7.00])
    detail={}
    for i,suffix in enumerate(('', 'Half')):
        dt=current['pairs'][i]['dt_ms']
        pair=dict(dt_ms=dt)
        for role,group,run in (('before',BASE,old),('after',key,current)):
            require(run['pairs'][i]['dt_ms']==dt and all(run['pairs'][i]['gates'].values()),'previous')
            name=group+suffix
            row=run['pairs'][i]['after']
            require(read(name+'_motion')['sha256']==row['sha256'],'record mismatch')
            with np.load(folder/(group+'_poise.npz')) as pack:
                bins,partial,cumulative=first_exchange(pack[name+'_slip'],dt*.001)
            with np.load(folder/(name+'.npz')) as raw:
                samples=np.c_[raw['fn'][2800:3501,1],raw['h'][2800:3501,1]*1000.]
                saturated=raw['slip_log'][:len(cumulative)-1,1,1]
            detail[name+'_load_h']=samples
            detail[name+'_duration']=saturated
            pair[role+'_contact']=contact_stats(samples,saturated,dt*.001)
            pair[role]=row
            pair[role+'_right_mm']=bins
            pair[role+'_split_mm']=partial
        tests=improves(pair)
        pair['gates']=tests
        doc['passed'] &= all(tests.values())
        doc['pairs'].append(pair)
        print(name,'failed',[k for k,v in tests.items() if not v],flush=True)
    (folder/(key+'_trace.json')).write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
    require(doc['passed'],'first exchange, left-hand vibration, thumb gap, grip')
    np.savez_compressed(folder/(key+'_trace.npz'),**detail)
    replay(key)
    return doc

if __name__=='__main__':
    verify(sys.argv[1])
