"""Screen completed and rejected trials without altering the release criteria."""
from dex_sim import *
from dex_check import cases
import hashlib
names='fit0 fitHalf fitProbe web20 web75 web180 web360 main half probe probeHalf steadyRun quad4 quad9 quad14 quad20 contact9 contact9half contact11 contact14 regular regularHalf flex flexHalf flexProbe flexProbeHalf b22 b22h b23 b23h d5 d7 d8 d9 curl0 curl0Half curl5 curl5Half curl7 curl7Half lift liftHalf cup5 cup5Half cup7 cup7Half retreat retreatHalf pick5 pick5Half pick7 pick7Half'.split()
def reduce_one(key):
    path=work/(key+'.npz')
    with np.load(path) as z:
        f=z['fn']
        mask=f>.5
        spans=np.flatnonzero(np.diff(np.r_[False,f.min(1)>.8,False])).reshape(-1,2)
        return dict(simulation_options=cases.get(key),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),duration_s=round(float(z['t'][-1])+pre,4),
                    dt_s=float(z['dt']),axial_mu=float(z['mu']),brake=float(z['brake']),steps_inspected=int(z['checked_steps']),
                    rejected_contacts=int(z['bad_pairs']) if int(z['checked_steps']) else None,
                    tension_N=[float(z['tension_low']),float(z['tension_high'])] if len(f)>=6781 else None,
                    overlap_ms=(np.diff(spans,axis=1).ravel()*2).tolist(),
                    axial_mm=float(np.max(np.abs(z['h']-axial.ravel()*.001)[mask])*1000),
                    tracking_mm=float(np.max(np.linalg.norm(z['x']-z['logkey'][:,3:6],axis=1))*1000),
                    columns_cut=int(z['logkey'][-1,2]),last_edge_bonds=int((z['bonds'][-1,55]>=0).sum()))
if __name__=='__main__':
    dest=work/'sweep.json'
    report=json.loads(dest.read_text()) if dest.is_file() else {}
    for key in names:
        if (work/(key+'.npz')).exists():report[key]=reduce_one(key)
    dest.write_text(json.dumps(report,indent=2))
    print(len(report),'trials')

