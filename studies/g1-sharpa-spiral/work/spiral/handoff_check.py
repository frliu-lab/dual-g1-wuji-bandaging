"""Keep the withdrawal, winding, geometry and complete-task checks active."""
import json,sys
import numpy as np
from nip_release import folder,load_pair,require
from axis_check import read
from glide_check import verify as verify_glide
from handoff_evidence import energy,jerk,FIXED,check,chain

def trace(name,ref,arrays):
    motion=read(name+'_motion')
    require(motion['sha256']==ref['sha256'],'motion mismatch')
    phase=motion['phases']
    third=phase['transfer_3']
    bounds=[third[k] for k in ('start_s','end_s')]
    r=dict(bounds=bounds,sha256=ref['sha256'],min_N=ref['min_N'],p01_N=ref['p01_N'],
           max_N=ref['max_N'],std_N=ref['winding_std_N'],path_mm=ref['path_by_pad_mm'],
           drift_mm=ref['max_drift_mm'],release_mm=ref['drag']['release_mm'],
           third_release_mm=ref['drag']['events'][2]['path_mm'])
    with np.load(folder/(name+'.npz')) as log:
        q=log['q'][:,np.r_[7:29,36:58]]
        e=energy(q,500)
        v=energy(q[::20],25)
        for what,section in [('third','transfer_3'),('wind','wind'),('all','all'),('fixed',None)]:
            g=phase[section] if section else None
            limits=(g['start_s'],g['end_s']) if g else FIXED
            for rate,values,mode in [(25,v,'visible'),(500,e,'raw')]:
                rms=jerk(values,rate,limits)
                r[what+'_'+str(rate)]=rms.tolist()
                if g:
                    np.testing.assert_allclose(rms,[g[h][mode]['jerk_rad_s3']['rms'] for h in ('right','left')])
            if g:r[what+'_10hz']=[g[h]['filtered']['jerk_rad_s3']['rms'] for h in ('right','left')]
        arm=log['q'][4800:5401,:29]
        arrays[name+'_arm']=arm
        r['chain']=chain(arm)
        r['peak']=log['slip_event'].tolist()
        for key,a in dict(q25=q[::20],j500=e,force=log['force_stats'][:,1],
                          slip=log['slip_log'][:,0],peak=log['slip_event']).items():
            arrays[name+'_'+key]=a
    return r

def gates(a,b):
    result=dict(
        axial=b['drift_mm']<a['drift_mm'],
        loaded=sum(b['path_mm'])<=sum(a['path_mm']),
        receiver=b['path_mm'][1]<=a['path_mm'][1],
        withdrawal=b['release_mm']<3. and b['third_release_mm']<1.,
        tension=b['min_N']>=.10 and b['max_N']<=.85 and b['std_N']<=a['std_N']*1.02 and b['p01_N']>=.12)
    for k in ('third_25','third_10hz','third_500','fixed_25','all_25','all_10hz','all_500'):
        result[k]=all(y<x for x,y in zip(a[k],b[k],strict=True))
    for name in ('arm','wrist','arm_hand'):
        for hz in (25,500):
            k=name+'_'+str(hz)
            result[k]=b['chain'][k]['rms']<a['chain'][k]['rms']
    return result

def verify(key):
    current=verify_glide(key)
    load_pair('nappe0')
    base=read('nappe0_glide')
    require(base['passed'] and base['case']=='nappe0','unverified baseline')
    arrays={}
    report=dict(case=key,baseline='nappe0',config=current['config'],pairs=[],passed=True,
                order=['right','left'],fixed_window_s=FIXED)
    for i,suffix in enumerate(('','Half')):
        pair=current['pairs'][i]
        a=trace('nappe0'+suffix,base['pairs'][i]['after'],arrays)
        b=trace(key+suffix,pair['after'],arrays)
        passed=gates(a,b)
        passed['previous']=all(pair['gates'].values())
        report['pairs'].append(dict(dt_ms=pair['dt_ms'],before=a,after=b,gates=passed))
        report['passed'] &= all(passed.values())
        print(key+suffix,'failed',[k for k,v in passed.items() if not v])
    (folder/(key+'_handoff.json')).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    require(report['passed'],'hand smoothness and axial drift')
    np.savez_compressed(folder/(key+'_handoff.npz'),**arrays)
    check(key)
    return report

if __name__=='__main__':verify(sys.argv[1])
