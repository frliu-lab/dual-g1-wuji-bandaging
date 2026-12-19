"""Screen finger preshape until 1.8 s. Never save partial trajectories."""
from glide_trials import *
class Done(Exception): pass

def check(case):
    from nip_sim import simulate
    key,params=case
    def report(q,collisions):
        v=np.diff(q[::20,36:58],n=3,axis=0)*25**3
        j=np.diff(q[:,36:58],n=3,axis=0)*500**3
        print(key,'energy',np.round([np.sum(v*v)/(22*798),np.sum(j*j)/(22*15998)],3),
               'contacts',len(collisions),max(collisions) if collisions else '',flush=True)
        raise Done
    try:simulate(dt=.0005,save='',pickup_review=report,**params)
    except Done:pass
if __name__=='__main__':
    cases=json.loads(Path(__file__).with_name('nip_cases.json').read_text())
    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(check,[(k,cases[k]) for k in sys.argv[1:]]))

