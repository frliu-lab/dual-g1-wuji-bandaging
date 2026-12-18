from pathlib import Path
import json,numpy as np,hashlib
from feed_cylinder import measure
p=Path(__file__).resolve().parents[2]/"outputs/video_retarget"
dest=p/'feed'
def read(f):
    return json.loads(f.read_text())
def aggregate(key):
    root=p/('dex' if key.startswith('pick7') else 'feed')
    def entry(label):
        return read(dest/(key+'_'+label+'.json'))
    def ticks(r):
        return set(x for lst in r['crossings_by_link'].values() for x in lst)
    left,right,thumb=map(entry,('left','right','left_thumb'))
    path=root/(key+'.npz')
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    assert all(r['sha256']==sha and r['samples']==3201 and r['hz']==100 for r in (left,right,thumb))
    assert ticks(thumb)==set(v for k,lst in left['crossings_by_link'].items() if k.startswith('left_thumb') for v in lst)
    frames=ticks(left)|ticks(right)
    with np.load(path) as z:
        collar=measure(z['web'],z['x'][::5],z['axis'][::5],z['rows'])
        h=read(root/(key+'_hands.json'))
        assert h['sha256']==sha
        # One normal force sum per tripod. Report both the raw sample
        # variation and the 99th percentile so single impacts stay visible.
        clock=z['t']
        fn=z['fn'][(clock>=0)&(clock<7.96)].reshape(-1,2,3).sum(axis=2)
        assert abs(np.diff(clock).mean()-.002)<1.e-7
        rates=abs(np.diff(fn,axis=0))/.002
        contact=dict(window_s=[5.6,13.56],sample_hz=500,
                     max_delta_N=float(rates.max()*.002),max_rate_N_s=float(rates.max()),
                     p99_rate_N_s=float(np.percentile(rates,99.)),
                     max_total_N=float(fn.sum(1).max()))
        return dict(key=key,sha256=sha,step_ms=float(z['dt']*1000),hz=100,samples=3201,
            thumb_events=len(ticks(thumb)),left_events=len(ticks(left)),right_events=len(ticks(right)),
            any_hand_events=len(frames),first_s=min(frames)/100 if frames else None,last_s=max(frames)/100 if frames else None,
            peak_projected_tension_N=float(z['tension_high']),peak_loaded_axial_mm=float(z['max_loaded_axial_mm']),
            roll_surface=collar,tripod_force=contact,motion=h['motion'])
if __name__=='__main__':
    import sys
    results=[aggregate(k+s) for k in sys.argv[1:] for s in ('','Half')]
    for row in results: print(row['key'],row['left_events'],row['right_events'],row['any_hand_events'],round(row['roll_surface']['max_mm'],3))
    (dest/'contact_comparison.json').write_text(json.dumps(results,indent=2,allow_nan=False))

