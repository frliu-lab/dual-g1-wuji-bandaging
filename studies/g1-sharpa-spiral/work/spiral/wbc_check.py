"""Recompute every gate from the full trajectory. No resumption inside a trial."""
from tool_audit import clearance
from wbc_collision import scan
from wbc_verify import assess
from wbc_sim import *
import hashlib
cases={'push':dict(push=2.),'pushHalf':dict(push=2.,dt=.00025),'main':{},'half':dict(dt=.00025),'probe':dict(probe=.1,disturb=.1),'probeHalf':dict(probe=.1,disturb=.1,dt=.00025)}
def clock(z):
    dt=float(z['dt'])
    t=np.arange(-round(.12/dt),round(32/dt)+1)*dt-pre
    times=t[(t>10.5)&(t<19.1)]
    assert len(times)==len(z['trace'])
    return times

def friction(z):
    h=z['trace']
    t=clock(z)
    # Include the very first touch as well as the entire off-table interval.
    # Separately inspect the final unloading on the table, including zero loads.
    on=t<=18.27
    assert np.all(h[~on,22]>.01)
    clip=h[:,19:22]*float(z['dt'])*1000
    rr,cc=np.where(clip>0)
    raw=h[on,50:53].max(0)
    grip=(t>=11.56)&on
    return dict(loaded_peak_raw_ratio=float(raw.max()),raw_peak_by_pad=raw.tolist(),
        loaded_saturation_ms=clip[on].sum(0).tolist(),
        release_saturation_ms=clip[~on].sum(0).tolist(),
        max_release_excess_N=float(h[~on,53:56].max()),
        peak_clipped_pad_normal_N=float(h[:,56:59].max()),
        peak_outer_mean_at_clip_N=float(h[rr,13+cc].max(initial=0.)),
        clip_bounds_s=[float(t[rr[0]]+pre),float(t[rr[-1]]+pre)] if len(rr) else [],
        min_normal_by_pad_N=h[grip,13:16].min(0).tolist(),
        max_normal_by_pad_N=h[grip,13:16].max(0).tolist(),
        max_offset_mm=float(1000*np.hypot(h[grip,24:27],h[grip,27:30]).max()),
        peak_feedback_Nm=float(np.max(abs(z['finger_trace'][(z['t']>11.56)&(z['t']<18.27),4,:13]))))

def metrics(z):
    t=z['t'];stamp=t+pre
    assert len(t)==16001 and z['seam']==55 and len(z['web'])==3201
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
    points=w[r: ,:56].astype(float)
    rel=(points-center)@basis
    rad=np.linalg.norm(rel[...,[0,2]],axis=-1)
    angle=np.unwrap(np.arctan2(rel[-1,:,:,0],rel[-1,:,:,2]),axis=0)
    turns=(angle[-1]-angle[0])/(2*np.pi)
    motion=np.linalg.norm(points-points[0],axis=-1)*1000
    bonds=(z['bonds'][:,55]>=0).sum(1)
    trace=z['trace']
    # Trace covers every macrostep near the pickup, transport, cut and set-down.
    time=clock(z)
    arm_gap=min(clearance(trace).min(),clearance(tool).min())
    airborne=trace[:,22]<.01
    runs=np.flatnonzero(np.diff(np.r_[False,airborne,False])).reshape(-1,2)
    start,end=max(runs,key=lambda ij:ij[1]-ij[0])
    transfer=trace[start:end]
    loads=transfer[:,13:16]
    tangent=transfer[:,16:19]
    ratio=tangent/np.maximum(loads*float(z['toolmu']),1.e-10)
    cutting=trace[(time>=z['start_cut'])&(time<=z['cut_time'])]
    toolstats=dict(mass_g=float(z['toolmass']*1000),friction=float(z['toolmu']),extra_load_N=float(z['disturb']),
        air_start_s=float(time[start]+pre),air_end_s=float(time[end-1]+pre),air_s=float((end-start)*z['dt']),
        min_normal_N=float(loads.min()),max_normal_N=float(loads.max()),
        max_saddle_offset_mm=float(1000*np.hypot(transfer[:,24:27],transfer[:,27:30]).max()),
        peak_friction_usage=float(ratio.max()),max_tangent_N=float(tangent.max()),
        friction_saturation_ms=(transfer[:,19:22].sum(0)*z['dt']*1000).tolist(),
        cut_angle_deg=np.rad2deg(cutting[[0,-1],12]).tolist(),max_during_cut_support_N=float(cutting[:,22].max()),
        min_opening_rad=float(transfer[:,12].min()),initial_table_N=float(z['dynamics'][0,22]),
        final_table_N=float(z['dynamics'][-1,22]),last_grasp_N=float(z['dynamics'][-1,13:16].sum()),
        peak_shaft_speed_m_s=float(trace[:,30].max()),position_after_return_mm=float(np.linalg.norm(tool[-1,:3]-tool[0,:3])*1000))
    toolstats.update(friction(z))
    f=z['finger_trace']
    peaks=z['drive_peaks']
    assert f.shape==(16001,7,44)
    servo=dict(zip(('peak_torque_Nm','peak_command_fraction','peak_reaction_Nm','peak_feedback_Nm','peak_error_rad','peak_speed_rad_s','peak_accel_rad_s2'),map(float,peaks)))
    servo.update(travel_stops=int(z['limits_hit']),active_dofs=int((abs(f[:,1]).max(0)>1.e-5).sum()),
        feedback_Nm_by_hand=abs(f[:,4]).reshape(-1,2,22).max(axis=(0,2)).tolist(),
        peak_tactile_modulation=abs(z['contact_log'][:,6:]).max(0).tolist())
    conflicts=scan(z,stride=1)
    info=dict(servo=servo,dt=float(z['dt']),probe_N=float(z['probe']),time_s=float(stamp[-1]),initial_total_grip_N=float(fn[0].sum()),
        first_tripod_s=float(stamp[first]),lift_s=float(stamp[free]),initial_table_reaction_N=float(z['rack'][0]),
        final_table_reaction_N=float(z['rack'][-1]),initial_leader_bonds=int(anchor[0]),leader_s=float(lock/100),
        leader_min=int(anchor[lock:].min()),leader_peak_N=float(z['peak_start']),
        min_overlap_ms=min(round((y-x)*1000) for x,y in intervals),overlaps_s=intervals,
        min_hold_N=float(z['holdmin']),max_loaded_axial_deviation_mm=float(np.max(np.abs(z['h']-axial.ravel()*.001)[fn>.5])*1000),
        roll_error_mm=float(np.max(np.linalg.norm(z['x']-z['logkey'][:,3:],axis=1))*1000),
        tension_range_N=[float(z['tension_low']),float(z['tension_high'])],mid_turns=float(turns[5]),min_turns=float(turns.min()),
        advance_mm=float((rel[-1,0,5,1]-rel[-1,-1,5,1])*1000),free_scissors=toolstats,
        blade_to_cylinder_proxy_mm=float(arm_gap),cut_start_s=float(z['start_cut']+pre),cut_end_s=float(z['cut_time']+pre),
        final_columns_cut=int(z['logkey'][-1,2]),peak_thumb_N=float(tip.max()),thumb_contact_s=float((tip>.01).sum()*.002),
        thumb_on_s=float(stamp[a]),thumb_off_s=float(stamp[b]),first_end_bond_s=float(np.flatnonzero(bonds)[0]/100),end_bonds_before_press=int(bonds[:a//5+1].max()),min_bonds_after_press=int(bonds[r:].min()),
        release_s=float(stamp[-1]-stamp[max(b,last)]),max_after_release_motion_mm=float(motion.max()),
        max_after_release_height_mm=float(rad.max()*1e3-46),final_drift_mm=float(motion[-1].max()),rigid_pairs=int(z['bad_pairs']),
        checked_steps=int(z['checked_steps']),tool_and_table_contacts=conflicts)
    flags=dict(pickup=fn[0].max()==0 and z['rack'][0]>.15 and 0<first<free and not z['lost'] and z['rack'][-1]>.15 and fn[-1].sum()==0,
        start=anchor[0]==0 and free<lock*5 and anchor[lock:].min()>=9,
        transfer=len(intervals)==4 and info['min_overlap_ms']>80 and info['max_loaded_axial_deviation_mm']<5 and info['roll_error_mm']<5,
        winding=turns.min()>2 and info['advance_mm']>35 and z['tension_low']>0 and z['tension_high']<1.5,
        grasp=toolstats['air_s']>6.5 and time[start]<z['start_cut']<z['cut_time']<time[end-1] and
           loads.min()>.4 and loads.max()<9 and ratio.max()<=1.00001 and tangent.max()>.05 and toolstats['max_saddle_offset_mm']<2 and
           toolstats['initial_table_N']>.3 and toolstats['final_table_N']>.3 and toolstats['last_grasp_N']==0 and
           toolstats['position_after_return_mm']<3 and np.all(np.isfinite(trace)),
        shears=arm_gap>=10 and transfer[:,12].min()<.01 and cutting[-1,12]<cutting[0,12] and
           z['logkey'][-1,2]==11 and lift_time<z['start_cut']<z['cut_time']<t[a] and not (z['bonds'][r:,56:]>=0).any(),
        thumb=info['end_bonds_before_press']==0 and info['min_bonds_after_press']>=8 and tip.max()>.1 and info['thumb_contact_s']>.1,
        retention=info['release_s']>2 and motion.max()<1 and rad.max()<.05,
        torque=np.isfinite(f).all() and np.isfinite(peaks).all() and peaks[1]<1. and peaks[4]<.01 and z['limits_hit']==0 and servo['active_dofs']==44,
        feedback=min(servo['feedback_Nm_by_hand'])>.01 and min(servo['peak_tactile_modulation'])>0 and toolstats['peak_feedback_Nm']>.05,
        reserve=toolstats['loaded_peak_raw_ratio']<.8 and sum(toolstats['loaded_saturation_ms'])==0 and
            max(toolstats['release_saturation_ms'])<3 and toolstats['max_release_excess_N']<.06 and max(toolstats['peak_outer_mean_at_clip_N'],toolstats['peak_clipped_pad_normal_N'])<.1,
        geometry=not conflicts and z['bad_pairs']==0 and np.all((z['q']<=hi)&(z['q']>=lo)) and z['checked_steps']==round(32.12/z['dt'])+1)
    info['whole_body'],extra=assess(z)
    flags.update(extra)
    info['gates']={k:bool(v) for k,v in flags.items()}
    info['pass']=all(info['gates'].values())
    return info
def one(case):
    if '--rerun' in sys.argv:simulate(save=case,**cases[case])
    r=metrics(dict(np.load(work/(case+'.npz'))))
    r['sha256']=hashlib.sha256((work/(case+'.npz')).read_bytes()).hexdigest()
    (work/(case+"_audit.json")).write_text(json.dumps(r,indent=2))
    print(case,r['gates'],r['tool_and_table_contacts'],r['max_after_release_motion_mm'],flush=True)
    return r
def main():
    if '--reuse' in sys.argv:
        results={case:json.loads((work/(case+'_audit.json')).read_text()) for case in cases}
    elif '--parallel' in sys.argv:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(4) as pool:
            results=dict(zip(cases,pool.map(one,cases)))
    else:
        results={case:one(case) for case in cases}
    controls={}
    for key,ref in [('control','main'),('controlHalf','half')]:
        if '--rerun' in sys.argv:simulate(save=key,do_press=False,inspect=False,**cases[ref])
        with np.load(work/(key+'.npz')) as c, np.load(work/(ref+'.npz')) as base:
            assert len(c['t'])==16001 and c['dt']==base['dt'] and c['seam']==55
            sel=base['t']<19.235  # Exclude the acceleration feedforward stencil at divergence.
            assert np.array_equal(c['q'][sel],base['q'][sel]) and np.array_equal(c['web'][sel[::5]],base['web'][sel[::5]])
            dist=np.linalg.norm((c['web'][-1,55]-center)@basis[:,[0,2]],axis=-1)
            controls[key]=dict(peak_thumb_N=float(c['logkey'][:,1].max()),peak_end_bonds=int((c['bonds'][:,55]>=0).sum(1).max()),final_max_height_mm=float(dist.max()*1e3-46))
            assert controls[key]['peak_end_bonds']==0 and controls[key]['peak_thumb_N']==0
    results['without_press']=controls
    for key,case in [('push','main'),('pushHalf','half')]:
        with np.load(work/(key+'.npz')) as a, np.load(work/(case+'.npz')) as b:
            assert a['push']==2 and b['push']==0
            onset=round(18.48/.002)
            q=a['body_q']-b['body_q']
            assert np.max(abs(q[:onset]))<1.e-11
            gap=np.linalg.norm(q[:,:3],axis=-1)*1000
            tau=np.abs(a['body_motor']-b['body_motor'])
            outcome=dict(force_N=2.,duration_s=.12,onset_s=18.48,peak_translation_mm=float(gap.max()),
                         residual_after_500ms_mm=float(gap[9550]),leg_torque_delta_Nm=float(tau[:,:12].max()),
                         arm_torque_delta_Nm=float(tau[:,15:].max()),waist_torque_delta_Nm=float(tau[:,12:15].max()))
            assert outcome['leg_torque_delta_Nm']>.05 and outcome['arm_torque_delta_Nm']>.001 and outcome['peak_translation_mm']>1e-5
            assert outcome['residual_after_500ms_mm']<.1
            results[key]['lateral_response']=outcome
    delta=np.load(work/'main.npz')['x']-np.load(work/'half.npz')['x']
    results['max_halfstep_roll_delta_mm']=float(np.linalg.norm(delta,axis=1).max()*1000)
    tool_delta=[]
    for key,key2 in [('main','half'),('probe','probeHalf'),('push','pushHalf')]:
        def ends(z):
            a=z[:,12:13];mat=z[:,3:12].reshape(-1,3,3)
            return np.stack([z[:,:3],z[:,:3]+.17*mat[:,:,1],z[:,:3]+.17*(np.sin(a)*mat[:,:,0]+np.cos(a)*mat[:,:,1])],1)
        tool_delta.append(float(np.linalg.norm(ends(np.load(work/(key+'.npz'))['tool'])-ends(np.load(work/(key2+'.npz'))['tool']),axis=-1).max()*1000))
    results['max_halfstep_tool_delta_mm']=max(tool_delta)
    if '--rerun' in sys.argv:simulate(save='noFeedback',tool_gain=0.,inspect=False)
    with np.load(work/'noFeedback.npz') as ab:
        assert ab['feedback_gain'][1]==0 and len(ab['t'])==16001 and ab['dt']==cases['half']['dt']*2
        results['without_scissor_feedback']=friction(ab)
    results['nominal_sha256']=hashlib.sha256((work/'main.npz').read_bytes()).hexdigest()
    results['pass']=all(results[k]['pass'] for k in cases) and results['max_halfstep_roll_delta_mm']<.5 and max(tool_delta)<.5
    (work/'results.json').write_text(json.dumps(results,indent=2))
    assert results['pass'] and all(results[n]['sha256']==hashlib.sha256((work/(n+'.npz')).read_bytes()).hexdigest() for n in cases)
if __name__=='__main__':
    if '--one' in sys.argv:one(sys.argv[sys.argv.index('--one')+1])
    else:main()





