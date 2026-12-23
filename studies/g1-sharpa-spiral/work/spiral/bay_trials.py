"""Integrate from startup. Reject individual grids at 13.60 s when appropriate."""
import argparse
from glide_trials import np, json, Path, ProcessPoolExecutor, Rejected, screen
from ash_metrics import paired
from catch_evidence import fourth, ROOT


def early(name,dt,raw,last):
    hz=round(1/dt)
    row=dict(paired(raw,hz),fourth=fourth(last,hz))
    j=np.abs(np.diff(last,axis=0,n=3))*float(hz)**3
    t=11.68+(np.arange(len(j))+1.5)/hz
    row['fourth']['joint_peaks']=j[(t>=11.7)&(t<12.7)].max(axis=0).tolist()
    (ROOT/(name+'_early.json')).write_text(json.dumps(row,indent=2,allow_nan=False)+'\n')


def winding(*args):
    name,dt,pinch,drift,peak,bad,f,path,trace,logs=args
    from hemlock_evidence import contact_events
    report=ROOT/(name+'_early.json')
    row=json.loads(report.read_text())
    row['touchdown']=contact_events(trace,round(1/dt))
    row['approach_gap_mm']=float(trace[round(6.282/dt),3])
    report.write_text(json.dumps(row,indent=2,allow_nan=False)+'\n')
    screen(*args)
    last=row['fourth']
    if row['touchdown']['recontacts']:
        raise Rejected()
    fine=dt==.00025
    if (last['peak']>=(24925.6934 if fine else 18000) or last['rms']>=(592.059 if fine else 830.61822)
            or f[:,1].min()<=(.118 if fine else .120) or f[:,1].std()>=.13 or drift>=2.90
            or path[:,0,1].sum()>=4.10 or path[:,0,4].sum()>=.10):
        raise Rejected()


def trial(job):
    from nip_sim import simulate
    name,dt,params=job
    if (ROOT/(name+'.npz')).exists():
        raise FileExistsError(name)
    try:
        z=simulate(dt=dt,save=name,winding_review=winding,unload_review=early,**params)
    except Rejected:
        print('early exit',name,flush=True)
        return
    print(name,len(z['q']),z['bad_pairs'],z['uncut_projection'].min(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('keys',nargs='+')
    p.add_argument('--jobs',type=int,default=6)
    args=p.parse_args()
    cfg=json.loads(Path(__file__).with_name('nip_cases.json').read_text())
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(trial,[(k+s,h,cfg[k]) for k in args.keys
                             for s,h in (('',.0005),('Half',.00025))]))
