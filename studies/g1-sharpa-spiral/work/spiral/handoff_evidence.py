"""Independently recompute jerk and slip with NumPy. All angles in radians."""
import json,sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]/'outputs/video_retarget/feed'
FIXED=(9.798,10.676)

def jerk(squared,rate,bounds):
    if rate not in (25,500) or squared.shape!=(32*rate-2,2) or not np.isfinite(squared).all() or squared.min()<0.:
        raise ValueError('Missing or invalid joint samples')
    t=(np.arange(len(squared))+1.5)/rate
    mask=(bounds[0]<=t)&(t<bounds[1])
    if not mask.any():raise ValueError('Empty jerk interval')
    return np.sqrt(squared[mask].mean(axis=0))

def energy(q,rate):
    if q.shape!=(rate*32+1,44):raise ValueError('Expected two 22-joint hands')
    j=np.diff(q,n=3,axis=0)*rate**3
    return (j.reshape(-1,2,22)**2).mean(axis=2)

def chain(q):
    """Right arm, wrist and fingers from 9.60 through 10.80 s, inclusive."""
    if q.shape!=(601,29) or not np.isfinite(q).all():raise ValueError('Right arm window')
    result={}
    for hz in (25,500):
        j=np.diff(q[::500//hz],3,axis=0)*hz**3
        t=9.6+(np.arange(len(j))+1.5)/hz
        j=j[(FIXED[0]<=t)&(t<FIXED[1])]
        for name,columns in [('arm',slice(0,7)),('wrist',slice(4,7)),('arm_hand',slice(0,29)),
                             ('middle_PIP',slice(18,19)),('fingers',slice(7,29))]:
            v=j[:,columns]
            result[name+'_'+str(hz)]=dict(rms=float(np.mean(v*v)**.5),peak=float(np.max(abs(v))))
    return result

def check(key,baseline='nappe0',stage='handoff'):
    report=json.loads((ROOT/(key+'_'+stage+'.json')).read_text())
    if report['case']!=key or report['baseline']!=baseline or not report['passed'] or len(report['pairs'])!=2:
        raise ValueError('No verified paired comparison')
    with np.load(ROOT/(key+'_'+stage+'.npz')) as bundle:
        for suffix,pair,dt in zip(('','Half'),report['pairs'],(.5,.25),strict=True):
            if not pair['gates'] or not all(pair['gates'].values()) or pair['dt_ms']!=dt:
                raise ValueError('Paired certification')
            for role,base in [('before',baseline),('after',key)]:
                prefix=base+suffix+'_'
                row=pair[role]
                j=energy(bundle[prefix+'q25'],25)
                arm=bundle[prefix+'arm']
                np.testing.assert_allclose(arm[::20,7:29],bundle[prefix+'q25'][240:271,:22])
                for label,summary in chain(arm).items():
                    for stat,x in summary.items():
                        np.testing.assert_allclose(x,row['chain'][label][stat],rtol=1.e-9)
                for phase,bounds in [('third',row['bounds']),('fixed',FIXED),('wind',(5.6,13.56)),('all',(0.,32.))]:
                    np.testing.assert_allclose(jerk(j,25,bounds),row[phase+'_25'],rtol=1e-9)
                    np.testing.assert_allclose(jerk(bundle[prefix+'j500'],500,bounds),row[phase+'_500'],rtol=1e-9)
                force=bundle[prefix+'force']
                if force.shape!=(round(7960/dt),) or not np.isfinite(force).all():raise ValueError('Tension')
                np.testing.assert_allclose([force.min(),force.max(),force.std(),np.quantile(force,.01)],
                                           [row[k] for k in ('min_N','max_N','std_N','p01_N')])
                np.testing.assert_allclose(bundle[prefix+'slip'].sum(axis=0),row['path_mm'])
                np.testing.assert_allclose(bundle[prefix+'peak'][3],row['drift_mm'])
                print(base+suffix,'3rd R/L',np.round(row['third_25'],3),'peak',round(row['drift_mm'],4),
                      'min N',round(row['min_N'],5))
if __name__=='__main__':check(sys.argv[1])
