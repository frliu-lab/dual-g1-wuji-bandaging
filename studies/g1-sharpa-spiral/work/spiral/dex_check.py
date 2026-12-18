"""Use the unchanged WBC gates, then the independent visible-hand checks.
A completed episode does not imply acceptance of the motion.
"""
from dex_sim import *
from wbc_check import metrics
from dex_audit import check
import sys,json,hashlib
cases={
    'main':{}, 'half':dict(dt=.00025),
    'probe':dict(probe=.1,disturb=.1), 'probeHalf':dict(dt=.00025,probe=.1,disturb=.1),
    'contact9':dict(density=9.,mu=1.15), 'contact9half':dict(density=9.,mu=1.15,dt=.00025),
    'contact11':dict(density=11.,mu=1.28), 'contact14':dict(density=14.,mu=1.18,brake=.19)
}
for tag,par in [('flex',dict(mu=1.15,density=9.)),('flexProbe',dict(mu=1.15,density=9.,probe=.1,disturb=.1)),('regular',{})]:
    for suffix,dt in [('',.0005),('Half',.00025)]:
        cases[tag+suffix]=dict(shape='pivot7',dt=dt,**par)
for tag,k,mu in [('curl0',0.,.90),('curl5',5.,1.23),('curl7',7.,1.17)]:
    for suffix,dt in [('',.0005),('Half',.00025)]:
        cases[tag+suffix]=dict(shape='smooth',dt=dt,mu=mu,density=k)
for suffix,dt in [('',.0005),('Half',.00025)]:
    cases['lift'+suffix]=dict(shape='withdraw',mu=1.17,density=7.,dt=dt)
for k,mu in [(5,1.23),(7,1.17)]:
    for suffix,dt in [('',.0005),('Half',.00025)]:
        cases['cup'+str(k)+suffix]=dict(shape='cup'+str(k),mu=mu,density=float(k),dt=dt)
for suffix,dt in [('',.0005),('Half',.00025)]:
    cases['retreat'+suffix]=dict(shape='retreat_ref',mu=1.17,density=7.,dt=dt)
for k,mu in [(5,1.23),(7,1.17)]:
    for suffix,dt in [('',.0005),('Half',.00025)]:
        cases['pick'+str(k)+suffix]=dict(shape='pick'+str(k)+'_ref',mu=mu,density=float(k),dt=dt)
def run(key,rerun=False,interfaces=False):
    path=work/(key+'.npz')
    if rerun:simulate(save=key,**cases[key])
    z=dict(np.load(path))
    assert len(z['t'])==16001 and z['dt']==cases[key].get('dt',.0005)
    assert abs(z['mu']-cases[key].get('mu',.90))<1.e-7
    if 'density' in z:
        assert z['shape']==cases[key].get('shape','final')
        assert z['density']==cases[key].get('density',0.)
    report=metrics(z)
    report.update(config=cases[key],sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (work/(key+'_audit.json')).write_text(json.dumps(report,indent=2))
    print(key,'WBC gates failed',[k for k,val in report['gates'].items() if not val],report['tool_and_table_contacts'],flush=True)
    if interfaces:
        del z
        h=check(path)
        (work/(key+'_hands.json')).write_text(json.dumps(h,indent=2))
        print(key,'visible gap minima (mm)',h['minimum_mm'],flush=True)
if __name__=='__main__':
    run(sys.argv[1],'--simulate' in sys.argv,'--hands' in sys.argv)
