"""Independent NumPy verification of paired left-hand jerk and aperture."""
import json
import sys
import numpy as np
from handoff_evidence import ROOT,check

BASE='reliefline3'

def landing(trace):
    """23.900 to 24.598 s, one table load and three left-pad normal loads."""
    if trace.shape!=(350,4) or not np.isfinite(trace).all() or (trace<0.).any():
        raise ValueError('placement trace')
    reaction=trace[:,0]
    touch=np.flatnonzero(reaction>.01)
    free=np.flatnonzero(trace[:,1:].sum(axis=1)==0.)
    if not len(touch) or not len(free) or touch[0]>=free[0] or (reaction[free]<=.001).any():
        raise ValueError('unsupported roll at release')
    return dict(contact_s=float((11950+touch[0])/500),off_s=float((11950+free[0])/500),
                minimum_free_N=float(reaction[free].min()),peak_N=float(reaction.max()),
                free_samples=int(len(free)))

def highband(jerk):
    """RMS above 25 Hz in a finite 500 Hz record, Parseval weights."""
    n=len(jerk)
    if jerk.shape!=(n,22) or n<10 or not np.isfinite(jerk).all():
        raise ValueError('left-hand derivative trace')
    frequencies=np.fft.rfftfreq(n,d=.002)
    power=np.mean(np.abs(np.fft.rfft(jerk,axis=0))**2,axis=1)/n**2
    power[1:]*=2
    if n%2==0:power[-1]*=.5
    np.testing.assert_allclose(power.sum(),np.mean(jerk**2),rtol=1.e-10)
    return float(np.sqrt(power[frequencies>25].sum()))

def metrics(q):
    if q.shape!=(16001,22) or not np.isfinite(q).all():
        raise ValueError('expected 32 s at 500 Hz')
    v=np.diff(q,n=3,axis=0)*500**3
    t=(np.arange(len(v))+1.5)/500
    def rms(a,b):
        return float(np.sqrt(np.mean(v[(t>=a)&(t<b)]**2)))
    return dict(full=rms(0.,32.),high=highband(v),after_start=rms(.2,32.),
                start=rms(0.,.1),unwind=rms(3.70,3.90),
                first=rms(5.884,6.670),third=rms(9.798,10.676),
                max_abs=float(np.abs(v).max()),max_at_s=float(t[np.argmax(np.abs(v).max(1))]))

def load(stem):
    return json.loads((ROOT/(stem+'.json')).read_text())

def verify(key):
    check(key,baseline=BASE,stage='reserve')
    doc=load(key+'_reserve')
    for suffix,pair in zip(('','Half'),doc['pairs'],strict=True):
        with np.load(ROOT/(key+'_left'+suffix+'.npz')) as pack:
            for stem,phase in ((BASE,'before'),(key,'after')):
                name=stem+suffix
                row=pair[phase]
                if landing(pack[name+'_landing'])!=row['landing']:
                    raise ValueError('table support mismatch')
                new=metrics(pack[name])
                np.testing.assert_allclose(new['full'],row['all_500'][1])
                for k,v in new.items():
                    np.testing.assert_allclose(v,row['left_stats'][k],rtol=1e-10)
                gap=load(name+'_reservegap')
                if (not gap['clear'] or not gap['window_check']['matched'] or
                        gap['sha256']!=row['sha256'] or gap['frames']!=16001 or
                        gap['hz']!=500 or gap['frames_intersecting'] or
                        gap['min_mm']!=row['gap_mm'] or gap['window_check']['min_mm']!=row['window_mm']):
                    raise ValueError('hand surface audit mismatch')
                print(name,'minimum gap, third gap, raw RMS, >25 Hz RMS, axial mm',
                      np.round([row['gap_mm'],row['window_mm'],new['full'],new['high'],row['drift_mm']],6))
            np.testing.assert_allclose(np.rad2deg(np.abs(pack[BASE+suffix][:51]-pack[key+suffix][:51])).max(),
                                       pair['start_delta_deg'])
if __name__=='__main__': verify(sys.argv[1])

