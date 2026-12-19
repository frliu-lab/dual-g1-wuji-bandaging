"""Run unbroken 32 s simulations, then independent checks on each time grid."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from nip_sim import simulate,work
from nip_validate import validate,read,compare,digest,write
from nip_exact import audit

def schedule(key):
    return json.loads(Path(__file__).with_name('nip_cases.json').read_text())[key]

def run(key, mode='both', redo=False):
    params=schedule(key)
    keys=[]
    for suffix,dt in [('',.0005),('Half',.00025)]:
        name=key+suffix
        keys.append(name)
        if mode!='both' and mode!=('fine' if suffix else 'coarse'):continue
        path=work/(name+'.npz')
        if redo or not path.exists():
            simulate(save=name,dt=dt,**params)
        with np.load(path) as z:
            for k,val in dict(params,dt=dt).items():
                assert z[k].item()==val,(name,k,z[k],val)
            assert len(z['q'])==16001 and len(z['web'])==3201
        sha=digest(path)
        def cached(label):
            return (work/(name+'_'+label+'.json')).is_file() and read(name+'_'+label)['sha256']==sha
        if not all(cached(t) and read(name+'_'+t).get('mesh')=='nip' for t in ('left_thumb','left','right')):
            from nip_exact import audit_groups
            audit_groups(path,('left_thumb','left','right'))
        need=[not cached(k) for k in ('audit','hands','web')]
        if any(need): validate(name,*need)
    if mode=='both':
        report=compare(keys)
        for name in keys:
            exact=read(name+'_left_thumb')
            assert exact['sha256']==report[name]['sha256'] and exact['samples']==3201
            report[name]['left_thumb_intersections_100hz']=exact['intersecting_samples']
            with np.load(work/(name+'.npz')) as result:
                slip=float(result['max_loaded_axial_mm'])
            report[name]['solver_rate_loaded_axial_mm']=slip
            report['complete'] &= exact['clear'] and slip<5.
        # Never merge stale audit logs into a new paired run.
        for name in keys:
            for side in ('left','right'):
                rid=name+'_'+side
                if not (work/(rid+'.json')).is_file() or read(rid)['sha256']!=report[name]['sha256']:
                    audit(work/(name+'.npz'),side)
        from nip_record import record
        report['complete']=record(key,report)['complete']
        from shutil import copyfile
        copyfile(work/'robot_25Hz.npz',work/(key+'_robot.npz'))
        write('summary',report)
        write(key+'_pair',report)
        print('Full checks including mesh and reel vetoes',report['complete'])
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('key')
    p.add_argument('--mode',choices=('coarse','fine','both'),default='both')
    p.add_argument('--rerun',action='store_true')
    ns=p.parse_args()
    run(ns.key,ns.mode,ns.rerun)

