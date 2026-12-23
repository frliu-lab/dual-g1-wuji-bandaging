"""Resolve the fourth handoff into angular transients and contact forces."""
import json
import sys

import numpy as np
from bay_evidence import BASE, HZ, ROOT, read, require


def measure(case, suffix, hz, reference):
    name=case+suffix
    with np.load(ROOT/(case+'_catch.npz'), allow_pickle=False) as src:
        left=src[name]
    with np.load(ROOT/(case+'_glide.npz'), allow_pickle=False) as src:
        load=src[name+'_normal']
        trace=src[name+'_release']
    require(left.shape==(round(hz*1.04),22) and load.shape==(3980,6)
            and trace.shape==(round(7.96*hz),6), 'contact clocks')
    jerk=np.abs(np.diff(left,n=3,axis=0))*hz**3
    t=11.68+(np.arange(len(jerk))+1.5)/hz
    inside=(t>=11.70)&(t<12.70)
    jerk,t=jerk[inside],t[inside]
    require(len(jerk)==hz and np.isfinite(jerk).all(), 'jerk window')
    per_digit={}
    for key,start,stop in [('thumb',0,5),('index',5,9),('middle',9,13),
                           ('ring_and_little',13,22)]:
        i,j=np.unravel_index(jerk[:,start:stop].argmax(),(hz,stop-start))
        per_digit[key]=dict(peak=float(jerk[i,j+start]),joint=int(36+j+start),time_s=float(t[i]))
    worst=max(per_digit.values(),key=lambda row:row['peak'])
    for field in ('peak','joint','time_s'):
        np.testing.assert_allclose(worst[field],reference[field],rtol=1.e-11,atol=1.e-11)
    # Forces from the glove on the reel are different observables from angular jerk.
    grip=load[3050:3550,3:6]
    force=trace[round(6.1*hz):round(7.1*hz),1]
    require(len(grip)==500 and len(force)==hz,'force windows')
    np.testing.assert_allclose(force[::hz//500],grip[:,1],atol=1.e-10,rtol=0.)
    onset=np.flatnonzero(force>0.)[0]
    gap=float(trace[round(6.282*hz),3])
    return dict(hz=hz,jerk_rad_s3=per_digit,gap_at_11_882_mm=gap,
                index_first_N=float(force[onset]),index_force_peak_N=float(force.max()),
                peak_tripod_500_N=float(grip.sum(1).max()),
                index_contact_interruption_ms=float(1000*(force[onset:]==0.).sum()/hz))


def check(key,write=False):
    result=read(key+'_bay')
    require(result['passed'] and result['baseline']==BASE and result['case']==key,'release')
    out=dict(trial=key,baseline=BASE,window_s=[11.7,12.7],pairs=[])
    for suffix,hz,p in zip(('', 'Half'),HZ,result['pairs'],strict=True):
        row=dict(dt_ms=1000/hz)
        for role,name in (('before',BASE),('after',key)):
            item=measure(name,suffix,hz,p[role+'_native'])
            require(item['index_contact_interruption_ms']==0.,'interrupted index contact')
            np.testing.assert_allclose(item['index_first_N'],p[role+'_touchdown']['events'][0]['first_N'])
            row[role]=item
        out['pairs'].append(row)
    if write:
        (ROOT/(key+'_impact.json')).write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    require(read(key+'_impact')==out,'contact measurements')


if __name__=='__main__':
    check(sys.argv[1])
