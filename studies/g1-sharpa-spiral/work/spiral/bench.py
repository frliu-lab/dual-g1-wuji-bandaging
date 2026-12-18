from touch import *
import hashlib
cases={'nominal':{},'half':dict(dt=.00025),'light':dict(mass=.046,mu=1.1,brake=.22),
       'heavy':dict(mass=.062,mu=.9,brake=.27),'nofb':dict(feedback=False),'drop':dict(feedback=False,drop=True,end=1.4)}
def metrics(z):
    t=z['t']
    angle=z['phi']
    y=(z['x']-center)@axis
    loc=angle>=angle[0]+2*np.pi
    pitch=1000*(np.interp(angle[loc]-2*np.pi,np.maximum.accumulate(angle),y)-y[loc])
    dist=np.linalg.norm(z['x']-CubicSpline(T,reels)(ease(t*25)),axis=1)
    tilt=np.degrees(np.arccos(np.clip(z['axis']@axis,-1,1)))
    both=z['fn'].min(axis=1)>.8
    handoffs=[[float(t[a]),float(t[b-1])] for a,b in np.where(np.diff(np.r_[False,both,False]))[0].reshape(-1,2) if b-a>=5]
    stats={name:float(z[name]) for name in ['dt','mass','mu','brake','min_pinch','max_load','max_loaded_axial_mm','max_compression_mm','tension_low','tension_high']}
    stats.update(steps_checked=int(z['checked_steps']),unintended_contacts=int(z['bad_pairs']),
        t_end_s=float(t[-1]),error_mm=float(dist.max()*1000),tilt_deg=float(tilt.max()),
        turns=float((angle[-1]-angle[0])/(2*np.pi)),payout_mm=float(1000*(z['unwound'][-1]-z['unwound'][0])),
        simultaneous_all_six_over_0_8_N_s=handoffs,
        min_overlap_ms=round(min((b-a for a,b in handoffs),default=0)*1000),
        advance_mm=float(1000*(y[0]-y[-1])),pitch_mm=[float(pitch.min()),float(pitch.max())] if len(pitch) else [],
        joint_range_excess_rad=float(max(0,(z['q']-hi).max(),(lo-z['q']).max())))
    stats['pass_sim']=bool(stats['steps_checked']==round(8.21/stats['dt'])+1 and not stats['unintended_contacts'] and
        stats['t_end_s']==7.96 and stats['error_mm']<5 and stats['tilt_deg']<6 and stats['min_pinch']>1 and
        stats['max_loaded_axial_mm']<5 and stats['max_load']<8 and stats['tension_low']>.05 and stats['tension_high']<1. and
        len(handoffs)==4 and stats['min_overlap_ms']>80 and stats['turns']>=2 and not stats['joint_range_excess_rad']
        and 0<min(pitch) and max(pitch)<42 and stats['payout_mm']>580)
    return stats
def summarize():
    results={}
    for c,kwargs in cases.items():
        if '--rerun' in sys.argv:
            simulate(save=c,inspect=c not in ('drop','nofb'),**kwargs)
        z=dict(np.load(folder/(c+'.npz')))
        results[c]=metrics(z)
        print(c,results[c]['pass_sim'],results[c]['min_overlap_ms'],results[c]['pitch_mm'],results[c]['steps_checked'])
    nom=dict(np.load(folder/'nominal.npz'))
    half=dict(np.load(folder/'half.npz'))
    results['halfstep_max_center_difference_mm']=float(np.linalg.norm(nom['x']-half['x'],axis=1).max()*1000)
    results['nominal_sha256']=hashlib.sha256((folder/'nominal.npz').read_bytes()).hexdigest()
    results['pass']=all(results[c]['pass_sim'] for c in ('nominal','half','heavy','light')) and results['halfstep_max_center_difference_mm']<.5
    (folder/'checks.json').write_text(json.dumps(results,indent=2))
    assert results['pass']
    print('delta mm',results['halfstep_max_center_difference_mm'])
if __name__=='__main__':summarize()

