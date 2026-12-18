"""Paired lower-friction runs. The feedback parameters stay at their nominal values."""
from servo_check import *
pairs={'lowGrip':dict(toolmu=.55),'lowGripHalf':dict(dt=.00025,toolmu=.55),
       'lowOpen':dict(toolmu=.55,tool_gain=0.,inspect=False),
       'lowOpenHalf':dict(dt=.00025,toolmu=.55,tool_gain=0.,inspect=False)}
def run_trial(name):
    if '--rerun' in sys.argv:simulate(save=name,**pairs[name])
    z=dict(np.load(work/(name+'.npz')))
    assert len(z['t'])==16001 and z['toolmu']==.55 and z['dt']==pairs[name].get('dt',.0005)
    if 'Open' in name:
        assert z['feedback_gain'][1]==0
        r=friction(z)
        r.update(dt=float(z['dt']),mass_g=float(z['toolmass']*1000),mu=float(z['toolmu']))
    else:
        assert z['feedback_gain'][1]==.965
        r=metrics(z)
    r['sha256']=hashlib.sha256((work/(name+'.npz')).read_bytes()).hexdigest()
    return r
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as pool:
        result=dict(zip(pairs,pool.map(run_trial,pairs)))
    for s in ('','Half'):
        a=result['lowGrip'+s]
        b=result['lowOpen'+s]
        print(s,a['gates'],a['free_scissors']['loaded_peak_raw_ratio'],b['loaded_peak_raw_ratio'],b['loaded_saturation_ms'])
    result['pass']=all(result[n]['pass'] for n in ('lowGrip','lowGripHalf'))
    (work/'stress.json').write_text(json.dumps(result,indent=2))
    assert result['pass']

