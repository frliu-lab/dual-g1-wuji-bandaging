"""Recompute the paired fourth-transfer and whole winding comparisons with NumPy."""
import json
import sys
import numpy as np
from bower_evidence import ROOT, read, verify as previous
from catch_evidence import fourth, SAMPLES, WINDOW

BASE = 'piersky1'


def average(q, hz):
    """Equal weights for each sample and each of the 22 left finger joints."""
    summary = fourth(q,hz)
    t = SAMPLES[0]+(np.arange(len(q)-3)+1.5)/hz
    keep = (t>=WINDOW[0]) & (t<WINDOW[1])
    jerk = np.abs(np.diff(q,3,axis=0)[keep])*float(hz)**3
    energy = np.mean(jerk**2,axis=0)
    # Velocities use the just-integrated acceleration. The two second
    # differences end at controller steps i+1 and i+2. Group by the latter.
    steps = np.flatnonzero(keep)+2+round(SAMPLES[0]*hz)
    update = steps%(hz//500)==0
    if update.sum()!=500:
        raise ValueError('sample grid')
    total = (jerk**2).sum()
    share = (jerk[update]**2).sum()/total if total else 0.
    worst = int(energy.argmax())
    if not np.isfinite(energy).all():
        raise ValueError('invalid angle differences')
    return dict(update_energy_share=float(share),mean_abs=float(jerk.mean()),rms=summary['rms'],peak=summary['peak'],
                worst_joint=36+worst,worst_rms=float(np.sqrt(energy[worst])),
                joint_rms=np.sqrt(energy).tolist(),samples=len(jerk))


def goals(pair):
    a,b = pair['before'],pair['after']
    m,n = pair['before_mean'],pair['after_mean']
    return dict(
        native_rms=n['rms']<m['rms'],
        native_mean=n['mean_abs']<m['mean_abs'],
        native_peak=n['peak']<m['peak'],
        common_rms=pair['after_common']['rms']<pair['before_common']['rms'],
        common_mean=pair['after_common']['mean_abs']<pair['before_common']['mean_abs'],
        clearance=pair['solver_gap_mm']>pair['before_solver_gap_mm'] and b['gap_mm']>a['gap_mm'],
        right_index=b['path_mm'][1]<(a['path_mm'][1] if pair['dt_ms']==.5 else 4.41),
        left_index=b['path_mm'][4]<.11,
        axial=b['drift_mm']<2.90,
        winding=.11<b['min_N'] and b['p01_N']>.12 and b['max_N']<=.85 and b['std_N']<.130,
        intact=pair['precut']['nonpositive_steps']==0 and pair['precut']['min_N']>0.)


def compare(key):
    if key==BASE:
        raise ValueError('comparison requires another case')
    for subject in (BASE,key):
        previous(subject)
    ref = read(BASE+'_bower')
    test = read(key+'_bower')
    result = dict(case=key,baseline=BASE,config=test['config'],window_s=list(WINDOW),
                  passed=True,pairs=[])
    for i,suffix in enumerate(('', 'Half')):
        hz=(2000,4000)[i]
        pair=dict(dt_ms=1000./hz)
        for role,case,doc in (('before',BASE,ref),('after',key,test)):
            src=doc['pairs'][i]
            for ext in ('','_native','_fourth','_load','_left_mm','_right_mm'):
                pair[role+ext]=src['after'+ext]
            name=case+suffix
            with np.load(ROOT/(case+'_catch.npz')) as z:
                q=z[name]
            for rate,tag,stat in ((hz,'_mean','_native'),(500,'_common','_fourth')):
                sample=average(q[::hz//rate],rate)
                for field in ('peak','rms'):
                    if sample[field]!=pair[role+stat][field]:
                        raise ValueError('changed transfer')
                pair[role+tag]=sample
            pair[role+'_solver_gap_mm']=src['solver_gap_mm']
        pair['solver_gap_mm']=pair['after_solver_gap_mm']
        pair['precut']=test['pairs'][i]['precut']
        pair['gates']=goals(pair)
        result['passed'] &= all(pair['gates'].values())
        result['pairs'].append(pair)
        print(key+suffix,'failed',[k for k,v in pair['gates'].items() if not v])
    return result


def verify(key):
    doc=compare(key)
    if not doc['passed'] or read(key+'_canopy')!=doc:
        raise ValueError('paired comparison failed or changed')
    return doc


def certify(key):
    from bower_check import verify as certify_task
    certify_task(key)
    doc=compare(key)
    if not doc['passed']:
        raise ValueError('gap, grip, tension or jerk')
    (ROOT/(key+'_canopy.json')).write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
    return verify(key)


if __name__=='__main__':
    verify(sys.argv[1])
