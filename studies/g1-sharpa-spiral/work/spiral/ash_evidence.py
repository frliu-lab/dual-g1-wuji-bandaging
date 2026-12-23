"""Recheck elmd0 and the new run with the same full and native clocks."""
import hashlib
import sys
import json
import numpy as np

import elm_evidence as prior
from elm_evidence import ROOT, HZ, WINDOW, read, require, fine_peak_change
from ash_metrics import verify_common, BASE, WINDOWS


def goals(row):
    fine = row['dt_ms'] == .25
    require(row['dt_ms'] in (.50,.25),'invalid rate')
    a,b = row['before'],row['after']
    cut = row['after_precut']
    check = dict(left_full=0.<b['left_stats']['full']<a['left_stats']['full'],
                 solver_gap=row['after_solver_gap_mm']>row['before_solver_gap_mm']>0.,
                 common_gap=b['gap_mm']>a['gap_mm']>0.,
                 before_cut=cut['nonpositive_steps']==0 and cut['hz']==1000/row['dt_ms']
                    and cut['min_N']>(row['before_precut']['min_N'] if fine else .043948612),
                 winding=b['min_N']>(.118 if fine else .12),
                 catch4=0.<row['after_native']['peak']<(26000 if fine else 18000),
                 index_slip=0.<=b['path_mm'][4]<.10 and 0.<=b['path_mm'][1]<4.10,
                 middle4=0.<=row['after_middle']['path_mm']<=.01,
                 axial=0.<=b['drift_mm']<2.90)
    for i,event in enumerate(('first','third')):
        for grid in ('common','native'):
            for metric in ('peak','rms'):
                before=row['before_release'][grid][i][metric]
                after=row['after_release'][grid][i][metric]
                check[event+'_'+grid+'_'+metric]=0. < after < before
    return check


def comparison(key,base,new,raw=False):
    require(key!=BASE and base['case']==BASE and new['case']==key,'case')
    path=ROOT/(key+'_unload.npz')
    if raw:
        bundle={}
        for suffix in ('','Half'):
            bundle[BASE+suffix]=np.load(ROOT/(BASE+suffix+'_ash_reference.npy'))
            with np.load(ROOT/(key+suffix+'.npz')) as z:
                bundle[key+suffix]=z['unload_left']
        np.savez_compressed(path,**bundle)
    result=dict(case=key,baseline=BASE,config=new['config'],passed=True,
                window_s=list(WINDOW),release_windows_s=list(map(list,WINDOWS)),
                full_rms_hz=500,unload_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),pairs=[])
    with np.load(path) as data:
        for i,(hz,suffix) in enumerate(zip(HZ,('','Half'),strict=True)):
            row=dict(dt_ms=1000/hz)
            for role,source in (('before',base),('after',new)):
                name=source['case']
                entry=source['pairs'][i]
                require(source['baseline']==prior.BASE and source['passed'] and
                        entry['dt_ms']==1000/hz and entry['gates']==prior.goals(entry)
                        and all(entry['gates'].values()),'previous checks')
                for k,v in entry.items():
                    if k=='after' or k.startswith('after_'):
                        row[role+k[5:]]=v
                observed=data[name+suffix]
                with np.load(ROOT/(name+'_left'+suffix+'.npz')) as samples:
                    record=verify_common(observed,hz,samples[name+suffix])
                np.testing.assert_allclose([m['rms'] for m in record['common']],
                                           row[role+'_profile']['release_rms'],rtol=1.e-12)
                row[role+'_release']=record
            row['precut']=row['after_precut']
            row['solver_gap_mm']=row['after_solver_gap_mm']
            row['gates']=goals(row)
            result['passed'] &= all(row['gates'].values())
            result['pairs'].append(row)
            print(key+suffix,'ash failed',[k for k,v in row['gates'].items() if not v])
    result['fine_peak_change_pct']=fine_peak_change(result)
    return result


def certify(key):
    require(key!=BASE,'new trial required')
    result=comparison(key,prior.verify(BASE),prior.certify(key),raw=True)
    require(result['passed'],'hand-back performance')
    (ROOT/(key+'_ash.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    require(read(key+'_ash')==result,'stored measurements')
    return result


def verify(key):
    result=comparison(key,prior.verify(BASE),prior.verify(key))
    require(result['passed'] and read(key+'_ash')==result,'changed release record')
    return result


if __name__=='__main__':
    verify(sys.argv[1])
