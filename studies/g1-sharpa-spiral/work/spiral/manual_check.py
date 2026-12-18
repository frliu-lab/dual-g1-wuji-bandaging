from manual_audit import *
from shear_loads import loads
import hashlib
cases={'main':{},'half':dict(dt=.00025),'probe':dict(probe=.1),'probeHalf':dict(probe=.1,dt=.00025)}
def metrics(z):
    t=z['t'];stamp=t+pre
    assert len(t)==16001 and z['seam']==53 and len(z['web'])==3201
    w=z['web']; fn=z['fn'];tool=z['tool']
    first=np.flatnonzero(fn[:,3:].min(1)>.8)[0]
    free=np.flatnonzero((t<0)&(z['rack']<=.001))[0]
    last=np.flatnonzero(fn.max(1)>0)[-1]
    tip=z['logkey'][:,1]
    # First nonzero physical pad force and last separation. Duration below still uses >10 mN.
    spent=np.flatnonzero(tip>0)
    a,b=spent[0],spent[-1]
    r=int(b//5)+1
    contact=fn.min(1)>.8
    intervals=[(round(float(stamp[i]),3),round(float(stamp[j-1]),3)) for i,j in np.flatnonzero(np.diff(np.r_[False,contact,False])).reshape(-1,2) if j-i>4]
    anchor=z['press'][:,1]
    lock=np.flatnonzero(anchor>=9)[0]
    points=w[r:,:54].astype(float)
    rel=(points-center)@basis
    rad=np.linalg.norm(rel[...,[0,2]],axis=-1)
    angle=np.unwrap(np.arctan2(rel[-1,:,:,0],rel[-1,:,:,2]),axis=0)
    turns=(angle[-1]-angle[0])/(2*np.pi)
    motion=np.linalg.norm(points-points[0],axis=-1)*1000
    bonds=(z['bonds'][:,53]>=0).sum(1)
    force,ids,f=loads(z)
    grip=tool[ids]
    T=grip[:,3:12].reshape(-1,3,3)
    # Distance from blade centre segments to the forearm centre line.
    clearance=1.
    for k in range(2):
        v=T[:,:,1]*np.cos(k*grip[:,12:13])+T[:,:,0]*np.sin(k*grip[:,12:13])
        O=grip[:,:3]-center
        O-=((O@axis)[:,None]*axis)
        v-=((v@axis)[:,None]*axis)
        u=np.clip(-dot(O,v)/(dot(v,v)+1e-14),0,.17)
        clearance=min(clearance,float(np.min(np.linalg.norm(O+u[:,None]*v,axis=1))-.046-.002))
    conflicts=scan(z,stride=1)
    saddle=[]
    for idx,poseval in zip(ids,grip):
        physical(z['q'][idx],z['x'][idx],z['axis'][idx])
        a0=poseval[12]
        centers=np.array([[.086,-.079,0],[.063*np.cos(a0)-.073*np.sin(a0),-.079,0.]])
        p=(tips()[0]-poseval[:3])@poseval[3:12].reshape(3,3)-centers[[0,1,1]]
        saddle.append(np.sqrt((p[:,[0,2]]**2).sum(1)+np.maximum(0,abs(p[:,1])-.018)**2)-.015)
    grip_gap=float(np.max(np.abs(saddle))*1000)
    transitions=np.flatnonzero(np.diff(tool[:,13]))
    shift_mm=float(np.max(np.linalg.norm(np.diff(tool[:,:3],axis=0)[transitions],axis=1))*1000)
    info=dict(dt=float(z['dt']),probe_N=float(z['probe']),time_s=float(stamp[-1]),initial_total_grip_N=float(fn[0].sum()),
        first_tripod_s=float(stamp[first]),lift_s=float(stamp[free]),initial_table_reaction_N=float(z['rack'][0]),
        final_table_reaction_N=float(z['rack'][-1]),initial_leader_bonds=int(anchor[0]),leader_s=float(lock/100),
        leader_min=int(anchor[lock:].min()),leader_peak_N=float(z['peak_start']),
        min_overlap_ms=min(round((y-x)*1000) for x,y in intervals),overlaps_s=intervals,
        min_hold_N=float(z['holdmin']),max_loaded_axial_deviation_mm=float(np.max(np.abs(z['h']-axial.ravel()*.001)[fn>.5])*1000),
        roll_error_mm=float(np.max(np.linalg.norm(z['x']-z['logkey'][:,3:],axis=1))*1000),
        tension_range_N=[float(z['tension_low']),float(z['tension_high'])],mid_turns=float(turns[5]),min_turns=float(turns.min()),
        advance_mm=float((rel[-1,0,5,1]-rel[-1,-1,5,1])*1000),shear_balance=force,
        blade_to_cylinder_proxy_mm=1000*clearance,cut_start_s=float(z['start_cut']+pre),cut_end_s=float(z['cut_time']+pre),
        final_columns_cut=int(z['logkey'][-1,2]),peak_thumb_N=float(tip.max()),thumb_contact_s=float((tip>.01).sum()*.002),
        thumb_on_s=float(stamp[a]),thumb_off_s=float(stamp[b]),first_end_bond_s=float(np.flatnonzero(bonds)[0]/100),end_bonds_before_press=int(bonds[:a//5+1].max()),min_bonds_after_press=int(bonds[r:].min()),
        release_s=float(stamp[-1]-stamp[max(b,last)]),max_after_release_motion_mm=float(motion.max()),
        max_after_release_height_mm=float(rad.max()*1e3-46),final_drift_mm=float(motion[-1].max()),rigid_pairs=int(z['bad_pairs']),
        max_grip_mismatch_mm=grip_gap,tool_transition_mm=shift_mm,checked_steps=int(z['checked_steps']),tool_and_table_contacts=conflicts)
    flags=dict(pickup=fn[0].max()==0 and z['rack'][0]>.15 and 0<first<free and not z['lost'] and z['rack'][-1]>.15 and fn[-1].sum()==0,
        start=anchor[0]==0 and free<lock*5 and anchor[lock:].min()>=9,
        transfer=len(intervals)==4 and info['min_overlap_ms']>80 and info['max_loaded_axial_deviation_mm']<5 and info['roll_error_mm']<5,
        winding=turns.min()>2 and info['advance_mm']>35 and z['tension_low']>0 and z['tension_high']<1.5,
        shears=grip_gap<.2 and shift_mm<.2 and force['min_normal_N']>0 and force['peak_friction_usage']<1 and force['max_residual']<1e-6 and clearance>0 and
           z['logkey'][-1,2]==11 and lift_time<z['start_cut']<z['cut_time']<t[a] and not (z['bonds'][r:,54:]>=0).any(),
        thumb=info['end_bonds_before_press']==0 and info['min_bonds_after_press']>=8 and tip.max()>.1 and info['thumb_contact_s']>.1,
        retention=info['release_s']>2 and motion.max()<1 and rad.max()<.05,
        geometry=not conflicts and z['bad_pairs']==0 and np.all((z['q']<=hi)&(z['q']>=lo)) and z['checked_steps']==round(32.12/z['dt'])+1)
    info['gates']={k:bool(v) for k,v in flags.items()}
    info['pass']=all(info['gates'].values())
    return info
def one(case):
    if '--rerun' in sys.argv:simulate(save=case,**cases[case])
    r=metrics(dict(np.load(work/(case+'.npz'))))
    print(case,r['gates'],r['tool_and_table_contacts'],r['max_after_release_motion_mm'],flush=True)
    return r
def main():
    if '--parallel' in sys.argv:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(4) as pool:
            results=dict(zip(cases,pool.map(one,cases)))
    else:
        results={case:one(case) for case in cases}
    controls={}
    for key,ref in [('control','main'),('controlHalf','half')]:
        if '--rerun' in sys.argv:simulate(save=key,do_press=False,inspect=False,**cases[ref])
        with np.load(work/(key+'.npz')) as c, np.load(work/(ref+'.npz')) as base:
            assert len(c['t'])==16001 and c['dt']==base['dt'] and c['seam']==53
            sel=base['t']<19.24
            assert np.array_equal(c['q'][sel],base['q'][sel]) and np.array_equal(c['web'][sel[::5]],base['web'][sel[::5]])
            dist=np.linalg.norm((c['web'][-1,53]-center)@basis[:,[0,2]],axis=-1)
            controls[key]=dict(peak_thumb_N=float(c['logkey'][:,1].max()),peak_end_bonds=int((c['bonds'][:,53]>=0).sum(1).max()),final_max_height_mm=float(dist.max()*1e3-46))
            assert controls[key]['peak_end_bonds']==0 and controls[key]['peak_thumb_N']==0
    results['without_press']=controls
    delta=np.load(work/'main.npz')['x']-np.load(work/'half.npz')['x']
    results['max_halfstep_roll_delta_mm']=float(np.linalg.norm(delta,axis=1).max()*1000)
    results['nominal_sha256']=hashlib.sha256((work/'main.npz').read_bytes()).hexdigest()
    results['pass']=all(results[k]['pass'] for k in cases) and results['max_halfstep_roll_delta_mm']<.5
    (work/'results.json').write_text(json.dumps(results,indent=2))
    assert results['pass']
if __name__=='__main__':main()

