"""Matched wrist, finger and full right arm checks. Keep all prior gates."""
import json,sys
import numpy as np
from nip_release import folder,load_pair,require
from axis_check import read
from handoff_check import verify as verify_handoff
from handoff_evidence import check,FIXED

def improves(a,b):
    result=dict(
        peak_axial=b['drift_mm']<a['drift_mm'],
        paths=sum(b['path_mm'])<=sum(a['path_mm']) and b['path_mm'][1]<=a['path_mm'][1],
        release=b['release_mm']<3. and b['third_release_mm']<1.,
        tension=b['min_N']>.10 and b['std_N']<1.02*a['std_N'] and b['max_N']<=.85,
        full_right=b['all_25'][0]<a['all_25'][0],
        transfer_right=b['third_25'][0]<a['third_25'][0],
        right_filtered=b['third_10hz'][0]<a['third_10hz'][0])
    for name in ('wrist','arm','arm_hand','fingers'):
        for hz in (25,500):
            label=name+'_'+str(hz)
            result[label]=b['chain'][label]['rms']<a['chain'][label]['rms']
    for label in ('middle_PIP_25','wrist_25'):
        result[label+'_peak']=b['chain'][label]['peak']<a['chain'][label]['peak']
    return result

def verify(key):
    current=verify_handoff(key)
    load_pair('arcflow0')
    base=read('arcflow0_handoff')
    require(base['passed'] and base['case']=='arcflow0','baseline')
    report=dict(case=key,baseline='arcflow0',config=current['config'],pairs=[],passed=True,
                order=['right','left'],fixed_window_s=FIXED)
    pack={}
    from settle_palm import check as check_palm
    from settle_gap import check as check_gap
    for i,s in enumerate(('','Half')):
        pair=current['pairs'][i]
        a,b=base['pairs'][i]['after'],pair['after']
        passed=improves(a,b)
        passed['previous']=all(pair['gates'].values())
        for name,trial in [('arcflow0',a),(key,b)]:
            k=name+s
            require(read(k+'_motion')['sha256']==trial['sha256'],'matched trace')
            with np.load(folder/(name+'_handoff.npz')) as bundle:
                for x in ('arm','q25','j500','force','slip','peak'):
                    pack[k+'_'+x]=bundle[k+'_'+x]
        check_palm(key+s,b['sha256'])
        passed['palm']=True
        gap=check_gap(key+s,b['sha256'])
        passed['thumb_gap']=gap['min_mm']>0 and gap['dt_s']==pair['dt_ms']*.001
        report['pairs'].append(dict(dt_ms=pair['dt_ms'],before=a,after=b,gates=passed,
                                    left_thumb_clearance_mm=gap['min_mm'],closest_s=gap['time_s']))
        report['passed'] &= all(passed.values())
        print(key+s,'failed',[k for k,v in passed.items() if not v])
    (folder/(key+'_settle.json')).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    require(report['passed'],'smooth wrist, axis and palm')
    np.savez_compressed(folder/(key+'_settle.npz'),**pack)
    check(key,baseline='arcflow0',stage='settle')
    return report

if __name__=='__main__':verify(sys.argv[1])
