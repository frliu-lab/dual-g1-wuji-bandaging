"""Additional grip, winding and motion checks on top of the existing paired release."""
import json,sys
import numpy as np
from pathlib import Path
from nip_release import load_pair,folder,require
from silk_report import extract
from winding_support import TransferSupport

def grip(z):
    h=z['grip']
    feel=z['sense']
    press=z['fn']
    idx=np.argwhere((h[1:]<=.75)&(h[:-1]>.75))
    events=[]
    for k,donor in idx:
        k+=1
        if not 2800<=k<6780:continue
        rr=1-donor
        fingers=slice(rr*3,rr*3+3)
        window=slice(k-10,k+11)
        minimum=float(feel[window,fingers].min())
        measured=float(press[window,fingers].min())
        # Longest continuous six-pad contact in +/- 300 ms about release.
        group=press[k-150:k+151].min(axis=1)>1.5
        edges=np.flatnonzero(np.diff(np.r_[False,group,False])).reshape(-1,2)
        strong=max([int((b-a)*2) for a,b in edges],default=0)
        events.append(dict(at_s=float(k/500),receiver=['right','left'][rr],
                           sensed_min_N=minimum,pad_min_N=measured,strong_overlap_ms=strong))
    require(len(events)==4,'transfer count')
    return events

def fields(key):
    motion=extract(key)
    with np.load(folder/(key+'.npz')) as z:
        f=z['force_stats']
        dt=float(z['dt'])
        require(f.shape==(round(7.96/dt),6) and np.isfinite(f).all(),'raw winding series')
        np.testing.assert_allclose(f[:,0],5.6+np.arange(len(f))*dt,atol=1.e-9,rtol=0)
        v=f[:,1]
        events=grip(z)
        holding=z['tension'][6780:int(np.ceil(500*(5.6+float(z['start_cut']))-1.e-6))]
        return dict(holding_500hz_min_N=float(holding.min()),sha256=motion['sha256'],winding_steps=len(v),min_N=float(v.min()),
                    min_at_s=float(f[v.argmin(),0]),p01_N=float(np.quantile(v,.01)),
                    max_N=float(v.max()),under_50mN_ms=float(np.sum(v<.050)*1000*dt),
                    max_drift_mm=float(z['max_loaded_axial_mm']),min_pinch_N=float(z['min_pinch']),
                    max_normal_N=float(z['max_load']),transfers=events,
                    min_receiver_N=min(e['sensed_min_N'] for e in events),
                    min_direct_N=min(e['pad_min_N'] for e in events),
                    motion={h:motion[h] for h in ('left','right')})

def gates(a,b):
    ok=dict(winding_floor=b['min_N']>=.05,peak=b['max_N']<=.85,
            receiver_min=b['min_receiver_N']>=1.0 and b['min_direct_N']>.8,
            sustained=b['min_pinch_N']>=a['min_pinch_N']-.05 and b['max_normal_N']<8.,
            axial=b['max_drift_mm']<=4.25)
    for side in ('left','right'):
        for metric,factor in [('worst_40ms_deg',1.025),('rms_accel_rad_s2',1.05),('rms_jerk_rad_s3',1.05)]:
            ok[side+'_'+metric]=b['motion'][side][metric]<=a['motion'][side][metric]*factor
    return ok

def verify(key):
    for name in ('drape2',key):load_pair(name)
    cases=json.loads(Path(__file__).with_name('nip_cases.json').read_text())
    extra=dict.fromkeys(TransferSupport.original,0.)
    require({k:v for k,v in cases[key].items() if k not in extra}==cases['drape2'],'baseline material, motion and contact')
    report=dict(case=key,configuration=cases[key],baseline='drape2',pairs=[],passed=True)
    rec=json.loads((folder/(key+'_record.json')).read_text())
    for j,suffix in enumerate(('','Half')):
        item=rec['cases'][j]
        a,b=fields('drape2'+suffix),fields(key+suffix)
        with np.load(folder/(key+suffix+'.npz')) as z:
            for k,v in dict(extra,**cases[key]).items():
                require(z[k].item()==v,k+' config mismatch')
            require(z['receiver_log'].shape[1]==7 and np.isfinite(z['receiver_log']).all(),'support log')
        ok=gates(a,b)
        ok['overlap']=item['min_overlap_ms']>=220
        ok['post_release']=item['min_bonds_after_press']>=9 and item['release_s']>=3.7
        report['passed'] &= all(ok.values())
        report['pairs'].append(dict(dt_ms=item['dt_ms'],before=a,after=b,gates=ok))
        print(key+suffix,b['min_N'],b['min_receiver_N'],b['max_drift_mm'],[k for k,v in ok.items() if not v])
    (folder/(key+'_winding.json')).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    require(report['passed'],'additional winding checks')
    return report
if __name__=='__main__':verify(sys.argv[1])

