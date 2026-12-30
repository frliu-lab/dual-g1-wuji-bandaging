"""Native-step MS-Human-700 diagnostics independent of the camera and controller.

summary(z,hz) can also inspect unapproved candidates in memory. Running this file
only reviews a verified pair. It does not promote recordings or render frames.
"""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from . import balance_audit as gate
else:
    import balance_audit as gate


DIR = gate.BASELINE.parent/'balance'
ARMS = np.r_[0:20,42:62]
HANDS = np.r_[20:42,62:84]
NAMES = tuple(h+'_'+k for h in gate.SIDES for k in gate.DIGITS)
RATES = (2000,4000)


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _contacts(f, hz, lo, hi):
    """Every positive tick counts. A window boundary is not a touchdown."""
    starts, ends = np.flatnonzero(np.diff(np.r_[False,f>0.,False])).reshape(-1,2).T
    bouts = []
    for i, j in zip(starts.tolist(),ends.tolist()):
        hit = dict(first_step=i, last_step=j-1, duration_ms=(j-i)*1000./hz,
                   first_N=float(f[i]), peak_N=float(f[i:j].max()))
        for ms in (10,20):
            # Integrate the real time window including any rebound, never
            # extend a truncated final contact with made-up samples.
            end = i+ms*hz//1000
            hit[f'impulse_{ms}ms_Ns'] = float(f[i:end].sum()/hz) if end<=len(f) else None
        bouts.append(hit)
    # Unload from load transfer until withdrawal. Count any return of
    # pressure after a lost contact, even after a one-step gap.
    jumps = starts[(starts>=lo)&(starts<hi)]
    recontacts = jumps[jumps>starts[0]] if len(starts) else []
    return dict(bouts=bouts, contact_ms=float(np.count_nonzero(f)*1000./hz),
                shortest_gap_ms=float((starts[1:]-ends[:-1]).min()*1000./hz)
                if len(starts)>1 else None,
                unloading_first_step=lo, unloading_last_step=hi-1,
                unloading_bouts=int(np.sum((starts<hi)&(ends>lo))),
                unloading_touchdowns=jumps.tolist(),
                unloading_recontacts=[int(i) for i in recontacts])


def _signals(phases, intervals, key, x, channels, hz):
    """Attribute a change at a phase boundary to its later sample."""
    delta = np.diff(x,axis=0,prepend=x[:1])
    for name,(lo,hi) in intervals.items():
        a, d = x[lo:hi],delta[lo:hi]
        i,j = np.unravel_index(np.abs(a).argmax(),a.shape)
        p,q = np.unravel_index(np.abs(d).argmax(),d.shape)
        phases[name][key] = dict(
            peak=float(abs(a[i,j])), step=int(lo+i), channel=channels[j],
            peak_change=float(abs(d[p,q])), change_step=int(lo+p),
            change_channel=channels[q], peak_rate_per_s=float(abs(d[p,q])*hz),
            rms_rate_per_s=float(np.sqrt(np.mean(d*d))*hz),
            max_channel_total_variation=float(np.abs(d).sum(axis=0).max()))


def summary(z,hz,*,sample=None):
    """Return unsmoothed diagnostic extrema, timings and contact bouts."""
    _check(hz in RATES,'Expected 2 or 4 kHz')
    t = np.asarray(z['t'])
    n = len(t)
    _check(t.shape==(n,) and n>1 and np.allclose(t,np.arange(n)/hz,atol=1.e-9,rtol=0.),
           'Inconsistent physical clock')
    e = gate.native._events(t,1./hz,z)
    _check(all(abs(float(z[k+'_start'])-i/hz)<=1.e-9 for k,i in e.items()),
           'Off-clock phase transition')
    _check(float(z['unexpected'])==0.,'Unexpected contact')
    bounds = [0,*e.values(),n]
    spans = dict(zip(gate.PHASES,zip(bounds,bounds[1:])))
    spans.update(whole=(0,n),left_unloading=(e['shift'],e['withdraw']),
                 right_unloading=(e['reshift'],e['rewithdraw']))
    phases = {k:dict(first_step=i,last_step=j-1) for k,(i,j) in spans.items()}
    def measure(key,x,channels):
        _signals(phases,spans,key,x,channels,hz)
        if sample is not None:
            sample(hz,key,x,channels)

    raw = gate._input(z,'raw',(n,2,6))
    cone = gate._input(z,'cone_ratio',(n,2,6))
    whole = gate.window(raw,cone,hz)
    _check(not whole['unloaded_ratio_steps'],'Friction without pressure')
    f = raw[:,:,:5].reshape(n,10)
    by_digit = {}
    for k,digit in enumerate(NAMES):
        side = digit.split('_')[0]
        by_digit[digit] = _contacts(f[:,k],hz,*spans[side+'_unloading'])
    measure('normal_N',f,NAMES)
    for key,label in [('ctrl','excitation'),('act','activation')]:
        x = gate._input(z,key,(n,162))
        measure(label,x,range(162))
        del x
    tau = gate._input(z,'applied',(n,90))
    _check(not tau[:,HANDS].any() and not tau[:,84:].any(),
           'Direct force or torque on digit or roll')
    measure('arm_torque_Nm',tau[:,ARMS],ARMS.tolist())
    del tau
    v = gate._input(z,'v',(n,90))
    measure('arm_speed_rad_s',v[:,ARMS],ARMS.tolist())
    measure('digit_speed_rad_s',v[:,HANDS],HANDS.tolist())
    events = {k:i/hz for k,i in e.items()}
    motion = gate.soft.motion(v,hz,events)
    slip = gate._input(z,'slip_speed',(n,2,6))
    _check(slip.min()>=0.,'Negative slip speed')
    lift_peak = float(cone[e['lift']:e['hold'],0,4].max())
    bouts = [x for d in by_digit.values() for x in d['bouts']]
    scores = dict(
        lift_peak=lift_peak, finger_ms=whole['finger_ms'],
        load_Ns=whole['total_load_Ns'], max_digit_slip_mm=float(slip[:,:,:5].sum(0).max()*1000./hz),
        bouts=len(bouts), unload_recontacts=sum(len(d['unloading_recontacts'])
                                                for d in by_digit.values()),
        max_first_N=max((b['first_N'] for b in bouts),default=0.),
        whole_jerk_rad_s3=motion['whole']['both']['rms_jerk_rad_s3'],
        closing_jerk_rad_s3=motion['closing']['both']['rms_jerk_rad_s3'])
    for ms in (10,20):
        k=f'impulse_{ms}ms_Ns'
        scores['max_'+k] = max((b[k] for b in bouts if b[k] is not None),default=0.)
    for k,info in phases['whole'].items():
        if isinstance(info,dict):
            for field in ('peak','peak_change','peak_rate_per_s','max_channel_total_variation'):
                scores[k+'_'+field] = info[field]
    return dict(hz=hz,steps=n,events_s=events,phases=phases,digits=by_digit,
                contact=whole,scores=scores)


def difference(a,b):
    """Signed b minus a. Absolute per-step changes depend on clock frequency."""
    return dict(
        delta={k:b['scores'][k]-v for k,v in a['scores'].items()},
        event_delta_ms={k:1000.*(b['events_s'][k]-v) for k,v in a['events_s'].items()},
        digit_contact_delta_ms={k:b['digits'][k]['contact_ms']-v['contact_ms']
                                for k,v in a['digits'].items()},
        digit_bout_delta={k:len(b['digits'][k]['bouts'])-len(v['bouts'])
                          for k,v in a['digits'].items()})


def _clock_samples(results):
    """Compare equal physical times only. All unmatched peaks remain in summary."""
    coarse={}
    def add(hz,key,x,channels):
        if hz==RATES[0]:
            coarse[key]=x
            return
        a=coarse.pop(key)
        b=x[::RATES[1]//RATES[0]]
        n=min(len(a),len(b))
        error=b[:n]-a[:n]
        i,j=np.unravel_index(np.abs(error).argmax(),error.shape)
        results[key]=dict(common_samples=n, last_s=(n-1)/RATES[0],
                          rms=float(np.sqrt(np.mean(error*error))),
                          peak=float(abs(error[i,j])), peak_s=float(i/RATES[0]),
                          channel=channels[j])
    return add


def _read(path,row,before=None,*,sample=None):
    hz,r = row['hz'],row['audit']
    _check(not row['failures'] and not r['failures'] and r['soft']['hz']==hz
           and not gate.soft.failures(r['soft']['current'],r['soft']['baseline']),
           'Inherited checks failed')
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream,'sha256').hexdigest()
        _check(digest==row['events']['trace_sha256'],'Changed recording')
        stream.seek(0)
        with np.load(stream,allow_pickle=False) as z:
            s=summary(z,hz,sample=sample)
    _check(s['steps']==r['steps'] and s['events_s']==r['events_s']
           and r['hand_order']==list(gate.SIDES) and r['channels']==[*gate.DIGITS,'palm'],
           'Recording and replay metadata disagree')
    if before is not None:
        b = r['balance']
        decision = gate.compare(b['current'],b['baseline'])
        _check(b['hz']==hz and b['baseline_sha256']==before['trace_sha256']
               and not b['inherited_failures'] and not b['strict_failures']
               and not b['improvement_failures'] and b['all_ten_clear'] and b['stage_improved']
               and decision['all_ten_clear'] and decision['stage_improved'],
               'Incomplete balance gate')
        _check(s['contact']==b['current']['logged_whole']
               and before['contact']==b['baseline']['whole']
               and not s['contact']['finger_ms']
               and s['scores']['lift_peak']<before['scores']['lift_peak']
               and s['scores']['closing_jerk_rad_s3']<before['scores']['closing_jerk_rad_s3'],
               'Unverified finger exposure, lift reserve or closing jerk')
    s['trace_sha256']=digest
    return s


def review(folder=DIR, *, pending=None):
    """Review both raw clocks against their own verified soft references."""
    report=dict(units='Seconds and SI unless labeled. Native indices are zero-based.',
                timing='Bouts use all positive loads. Impulses include recontacts. '
                       'A null impulse means that window extends beyond the trace.',
                channels='Joint channels index v and applied. Muscle channels index ctrl and act.',
                sensitivity='4 kHz minus 2 kHz. Step changes include the effect of sample period.',
                comparison='Balance minus soft. These diagnostics do not relax the replay gates.')
    for name,root in [('soft',gate.BASELINE),('balance',Path(folder))]:
        staging=name=='balance' and pending is not None
        doc=pending if staging else json.loads(
            (root/f'verified_{name}.json').read_text(encoding='utf-8-sig'))
        _check(not doc['failures'] and sorted(x['hz'] for x in doc['trials'])==list(RATES)
               and doc['limits']['saturated_at']==gate.LIMITS['saturated_at']
               and doc['limits']['velocity_filter_sigma_s']==gate.LIMITS['velocity_filter_sigma_s'],
               'Missing compatible verified clock pair')
        rows={}
        residuals={}
        sample=_clock_samples(residuals)
        for row in sorted(doc['trials'],key=lambda r:r['hz']):
            hz=row['hz']
            prior=report['soft'][str(hz)] if name=='balance' else None
            prefix='checked' if staging else 'accepted'
            rows[str(hz)]=_read(root/f'{prefix}_{hz}.npz',row,prior,sample=sample)
        _check(min((s['steps']-1)/s['hz'] for s in rows.values())>
               max(s['events_s']['final'] for s in rows.values()),'No common final hold')
        report[name]=rows
        report[name+'_clock_delta']=difference(rows['2000'],rows['4000'])
        report[name+'_clock_delta']['common_time_error']=residuals
    report['change']={k:difference(report['soft'][k],s) for k,s in report['balance'].items()}
    return report


def write_review(folder=DIR):
    folder=Path(folder)
    report=review(folder)
    with TemporaryDirectory(dir=folder) as tmp:
        path=Path(tmp)/'balance_review.json'
        path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        path.replace(folder/path.name)
    return report


if __name__=='__main__':
    data=write_review()
    for hz,row in data['balance'].items():
        print(hz,row['scores'])
    print('Clock sensitivity',data['balance_clock_delta'])
