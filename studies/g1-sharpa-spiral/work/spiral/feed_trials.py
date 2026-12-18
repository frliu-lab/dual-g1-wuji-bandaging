"""Summarize failed coupled screens separately from two-rate acceptance."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
from feed_cylinder import measure
root=Path(__file__).resolve().parents[2]/'outputs/video_retarget/feed'

def inspect(name):
    file=root/(name+'.npz')
    with np.load(file) as z:
        fs=z['force_stats']
        b=z['bonds'][-1,55]>=0
        n=len(z['q'])
        surf=measure(z['web'],z['x'][::5],z['axis'][::5],z['rows'])
        negative=fs[:,1]<=0.
        peak=np.linalg.norm(z['x']-z['logkey'][:,3:6],axis=1)
        return dict(case=name,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),step_ms=float(z['dt']*1000),
           duration_s=(n-1)/500,peak_tracking_mm=float(peak.max()*1000),peak_tracking_s=float(peak.argmax()/500),finished_timeline=n==16001,loaded_axial_mm=float(z['max_loaded_axial_mm']),
           rigid_events=int(z['bad_pairs']),tension_N=[float(z['tension_low']),float(z['tension_high'])],
           nonpositive_ms=float(negative.sum()*z['dt']*1.e3),peak_norm_N=float(z['peak_norm']),
           terminal_bonds_at_stop=int(b.sum()),roll_surface=surf)

def collect(names):
    records=[inspect(n) for n in names]
    for r in records:
        print(r['case'],r['duration_s'],np.round(r['tension_N'],3),round(r['nonpositive_ms'],2),
              'mm',round(r['roll_surface']['max_mm'],3),
              'rigid',r['rigid_events'],'axial',round(r['loaded_axial_mm'],2),'bonds',r['terminal_bonds_at_stop'])
    return records

if __name__=='__main__':
    args=sys.argv[1:]
    cfg=Path(__file__).with_name('feed_trials.json')
    if args and args[0]=='--rerun':
        from feed_sim import simulate
        for name,opts in json.loads(cfg.read_text()).items():
            if not args[1:] or name in args[1:]:
                simulate(save=name,**opts)
    elif args:
        collect(args)
    else:
        outcomes=collect(json.loads(cfg.read_text()).keys())
        (root/'screens.json').write_text(json.dumps(dict(acceptance=False,results=outcomes),indent=2,allow_nan=False))

