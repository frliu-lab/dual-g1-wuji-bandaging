"""Compare the complete trajectory, both handbacks and the third handoff."""
import json,sys
import numpy as np
from nip_release import folder,require,load_pair
from axis_check import read
from settle_check import verify as settle
from reserve_gap import check as check_gap
from reserve_evidence import BASE,metrics,landing,verify as replay

def improves(a,b):
    u,v=a['left_stats'],b['left_stats']
    return dict(
        full_clearance=b['gap_mm']>max(.025,a['gap_mm']),
        third_clearance=b['window_mm']>a['window_mm'],
        raw_left=v['full']<u['full'],
        fast_left=v['high']<u['high'],
        start=v['start']<u['start'],
        visible_left=b['all_25'][1]<=a['all_25'][1]*1.01,
        peak_axial=b['drift_mm']<a['drift_mm'],
        slip=sum(b['path_mm'])<=1.015*sum(a['path_mm']) and max(b['path_mm'])<5.,
        low_drag=b['third_release_mm']<1. and b['release_mm']<3.,
        tension=b['min_N']>.10 and b['p01_N']>.12 and b['std_N']<1.02*a['std_N']
                  and b['max_N']<=.85)

def verify(key):
    current=settle(key)
    load_pair(BASE)
    old=read(BASE+'_settle')
    require(old['case']==BASE and old['passed'],'missing original validation')
    doc=dict(case=key,baseline=BASE,config=current['config'],passed=True,pairs=[],
             order=['right','left'],fixed_window_s=current['fixed_window_s'])
    bundle={}
    for i,suffix in enumerate(('','Half')):
        now=current['pairs'][i]
        left={}
        before,after=old['pairs'][i]['after'].copy(),now['after'].copy()
        for group,row in [(BASE,before),(key,after)]:
            name=group+suffix
            require(row['sha256']==read(name+'_motion')['sha256'],'stale joint series')
            gap=check_gap(name,row['sha256'])
            with np.load(folder/(name+'.npz')) as z:
                q=z['q'][:,36:58].copy()
                left[name]=q
                left[name+'_landing']=np.c_[z['rack'][11950:12300],z['fn'][11950:12300,3:]]
                row['landing']=landing(left[name+'_landing'])
                row.update(gap_mm=gap['min_mm'],gap_s=gap['time_s'],
                           window_mm=gap['window_check']['min_mm'],left_stats=metrics(q))
            with np.load(folder/(group+'_settle.npz')) as z:
                for label in ('arm','q25','j500','force','slip','peak'):
                    field=name+'_'+label
                    bundle[field]=z[field]
        gates=improves(before,after)
        gates['previous']=all(now['gates'].values())
        delta=float(np.abs(np.rad2deg(left[BASE+suffix][:51]-left[key+suffix][:51])).max())
        doc['pairs'].append(dict(dt_ms=now['dt_ms'],before=before,after=after,
                                 start_delta_deg=delta,gates=gates))
        doc['passed'] &= all(gates.values())
        print(key+suffix,'failed',[k for k,v in gates.items() if not v],flush=True)
        np.savez_compressed(folder/(key+'_left'+suffix+'.npz'),**left)
    (folder/(key+'_reserve.json')).write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
    require(doc['passed'],'global and local surface reserve, jerk and reel')
    np.savez_compressed(folder/(key+'_reserve.npz'),**bundle)
    replay(key)
    return doc

if __name__=='__main__':verify(sys.argv[1])

