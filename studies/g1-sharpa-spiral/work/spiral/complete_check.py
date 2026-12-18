from whole_run import *
from fixture import scan
from full_fabric import basis
import hashlib
tests={'all':{},'half':{'dt':.00025},'pull':{'probe':.1},'pullhalf':{'probe':.1,'dt':.00025},'nohead':{'head':0.},'nokey':{'key_on':False}}
def inspect_run(z):
    t=z['t']
    assert len(t)==7781 and z['seam']==52
    w=z['web']
    raw=(w[0,:2]-center)@basis
    start=float((np.linalg.norm(raw[...,[0,2]],axis=-1).min()-.046)*1e3)
    grip=z['fn']
    held=grip.min(1)>.8
    intervals=[[round(t[i]+2,3),round(t[j-1]+2,3)] for i,j in np.flatnonzero(np.diff(np.r_[False,held,False])).reshape(-1,2) if j>i+4]
    last=np.flatnonzero(grip.max(1)>0)[-1]
    r=last//5+1
    points=w[r:,:53].astype(float)
    local=(points-center)@basis
    heights=np.linalg.norm(local[...,[0,2]],axis=-1)*1000-46
    motion=np.linalg.norm(points-points[0],axis=-1)*1000
    angle=np.unwrap(np.arctan2(local[-1,:,:,0],local[-1,:,:,2]),axis=0)
    turns=(angle[-1]-angle[0])/(2*np.pi)
    bad=scan(z)
    anchor=z['press'][:,1]
    locked=np.flatnonzero(anchor>=9)[0]
    A=np.flatnonzero(t>z['start_cut'])[0]
    key,shoe,cell,blade,travel=z['logkey'].T
    gap=np.linalg.norm(w[r:,52]-w[r:,53],axis=2).min()*1000
    target=CubicSpline(T,reels)(ease(np.clip(t,0,7.96)*25))
    target[:1000]=np.array([lead(v) for v in t[:1000]])
    err=np.linalg.norm(z['x']-target,axis=1)*1000
    h=np.abs(z['h']-axial.ravel()*.001)*1000
    stats=dict(dt=float(z['dt']),outward_N=float(z['probe']),initial_edge_clearance_mm=start,
        initial_anchors=int(anchor[0]),first_anchored_s=locked*.01,head_peak_N=float(z['peak_start']),
        min_anchors_after_attach=int(anchor[locked:].min()),turns_mid=float(turns[5]),min_turns=float(turns.min()),
        advance_mm=float((local[-1,0,5,1]-local[-1,-1,5,1])*1000),overlaps_s=intervals,
        min_overlap_ms=min(round((j-i)*1000) for i,j in intervals),min_pinch_N=float(z['min_pinch']),
        min_roll_tension_N=float(z['tension_low']),max_roll_tension_N=float(z['tension_high']),
        loaded_axial_mm=float(h[grip>.5].max()),max_tracking_mm=float(err.max()),rigid_checks=int(z['checked_steps']),
        rigid_pairs=int(z['bad_pairs']),jig_pairs={str(k):v for k,v in bad.items()},
        peak_key_N=float(key.max()),key_s=float(z['trigger']+2),press_before_cut_N=float(cell[A-1]),peak_press_N=float(cell.max()),
        cut_start_s=float(z['start_cut']+2),cut_end_s=float(z['cut_time']+2),severed_columns=int(blade[-1]),
        offcut_bonds=int((z['bonds'][r:,53:]>=0).sum()),edge_min_gap_mm=float(gap),
        min_end_bonds=int((z['bonds'][r:,52]>=0).sum(1).min()),last_pad_s=float(t[last]+2),unloaded_s=float(t[-1]-t[last]),
        max_release_displacement_mm=float(motion.max()),final_displacement_mm=float(motion[-1].max()),
        max_height_mm=float(heights.max()),final_support_N=float(z['rack'][-1,-1]))
    ok=dict(bare=start>15 and anchor[0]==0 and z['rows'][0]==1,
        head=anchor[locked:].min()>=9 and z['peak_start']>.2,
        limits=np.all((z['q']>=lo)&(z['q']<=hi)),
        holding=len(intervals)==4 and stats['min_overlap_ms']>80 and stats['min_pinch_N']>1 and stats['loaded_axial_mm']<5 and err.max()<5,
        winding=turns.min()>=2 and stats['advance_mm']>35 and z['tension_low']>0 and z['tension_high']<1.5,
        collisions=not bad and z['bad_pairs']==0 and z['checked_steps']==round(15.81/float(z['dt']))+1,
        cut=0<z['trigger']<z['start_cut']<z['cut_time']<10 and cell[A-1]>.15 and blade[-1]==11 and gap>12 and not stats['offcut_bonds'],
        retention=stats['min_end_bonds']>=8 and stats['unloaded_s']>2 and heights.max()<4 and motion.max()<1 and stats['final_support_N']>.15 and not cell[last:].any())
    stats['gates']={k:bool(v) for k,v in ok.items()}
    stats['pass']=all(ok.values())
    return stats
def main():
    results={}
    for n,params in tests.items():
        if '--rerun' in sys.argv:simulate(save=n,inspect=n not in ('nohead','nokey'),**params)
        z=dict(np.load(dest/(n+'.npz')))
        if n in ('nohead','nokey'):
            results[n]={'stopped_s':round(float(z['t'][-1]+2),3),'pass':bool(z['seam']==-1 and z['trigger']<0 and z['t'][-1]<(0 if n=='nohead' else 10.41))}
        else:results[n]=inspect_run(z)
        print(n,results[n],flush=True)
    results['nominal_sha256']=hashlib.sha256((dest/'all.npz').read_bytes()).hexdigest()
    a=np.load(dest/'all.npz');b=np.load(dest/'half.npz')
    results['max_halfstep_delta_mm']=float(np.max(np.linalg.norm(a['x']-b['x'],axis=1))*1000)
    results['pass']=all(results[n]['pass'] for n in tests) and results['max_halfstep_delta_mm']<.5
    (dest/'results.json').write_text(json.dumps(results,indent=2))
    assert results['pass']
if __name__=='__main__':main()

