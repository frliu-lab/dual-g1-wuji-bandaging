"""Fast coupled screens, always restart from pickup for certification."""
from glide_trials import *
from glide_trials import screen as prior_screen
def measure(k,z):
    r={}
    for hand,sl in (('R',slice(7,29)),('L',slice(36,58))):
        q=z['q'][::20,sl]
        x=z['q'][2800:6781,sl]
        r[hand+'raw']=float(np.sqrt(np.mean(np.diff(x,3,axis=0)**2))*500**3)
        for a,b,name in [(9.8,10.68,'3'),(5.6,13.56,'wind')]:
            t=(np.arange(len(q)-3)+1.5)/25
            r[hand+name]=float(np.sqrt(np.mean(np.diff(q,3,axis=0)[(a<=t)&(t<b)]**2))*25**3)
    return r
def trial(args):
    k,config,half,full=args
    from nip_sim import simulate,work
    name=k+('Half' if half else '')
    if (work/(name+'.npz')).exists():raise FileExistsError(name)
    if full:
        run((k,config,half));return
    try:
        z=simulate(dt=.00025 if half else .0005,save='',end=8.,**dict(config,dense_pads=0))
        try:
            prior_screen(name,float(z['dt']),z['min_pinch'],z['max_loaded_axial_mm'],z['max_load'],z['bad_pairs'],z['force_stats'],z['slip_log'],z['release_trace'],z)
        except Rejected:pass
        r=measure(name,z)
        from reserve_evidence import highband
        jerk=np.diff(z['q'][:,36:58],3,axis=0)*500**3
        r['band']=highband(jerk)
        clock=(np.arange(len(jerk))+1.5)/500
        fourth=np.where((clock>=11.70)&(clock<12.70),np.abs(jerk).max(axis=1),0.)
        k=int(fourth.argmax())
        r.update(j4=float(fourth[k]),time4=float(clock[k]),joint4=int(36+np.abs(jerk[k]).argmax()),
                 index4=float(np.abs(jerk[5899:6000,5:9]).max()),
                 middle4=float(np.abs(jerk[5899:6000,9:13]).max()))
        native=z['fourth_left']
        hz=round(1/float(z['dt']))
        np.testing.assert_array_equal(native[::hz//500],z['q'][5840:6360,36:58])
        native_j=np.abs(np.diff(native,3,axis=0))*hz**3
        native_j[:round(.02*hz)-1]=0.
        native_j[round(1.02*hz)-1:]=0.
        i,u=np.unravel_index(native_j.argmax(),native_j.shape)
        r.update(native_peak=float(native_j[i,u]),native_joint=int(u+36),
                 native_time=float(11.68+(i+1.5)/hz))
        from hemlock_evidence import contact_events
        t4=slice(round(6.10*hz),round(7.10*hz))
        r['fourth_middle_mm']=float(z['slip_log'][t4,0,5].sum())
        r['fourth_middle_ms']=float(z['slip_log'][t4,1,5].sum())
        try:
            r['fourth_index']=contact_events(z['release_trace'],hz)
        except ValueError:
            # Lack of endpoint contact is itself a useful rejection record.
            r['fourth_index']=None
        np.save(work/(name+'_native.npy'),native)
        # Save 250 Hz thumb samples for approximate clearance during tuning.
        # Full surface checks follow at 500 Hz and at each integration step.
        np.save(work/(name+'_probes.npy'),z['body_q'][::2,29:34])
        r['hot']=[round(float(np.sqrt((jerk[int(a*500):int(b*500)]**2).mean())),2)
                  for a,b in [(3.7,3.9),(6.3,6.68),(7.74,8.4),(10.,10.67),(11.74,12.02),(12.02,12.5)]]
        r['by_interval']=[round(float(z['slip_log'][(z['force_stats'][:,0]>=a)&(z['force_stats'][:,0]<b),0,1].sum()),5)
                          for a,b in [(5.6,7.),(7.,9.),(9.,11.),(11.,13.56)]]
        from glide_evidence import unload
        from feather_drag import drag
        r['release']=unload(z['release_trace'],float(z['dt']))[1]['contact_motion_mm']
        r['weak']=drag(z)['events'][2]['path_mm']
        r['slip3']=float(z['slip_log'][(z['force_stats'][:,0]>=9.798)&(z['force_stats'][:,0]<10.676),0,4].sum())
        from handoff_evidence import chain
        r['donor']=chain(z['q'][4800:5401,29:58])['fingers_500']['rms']
        from scipy.signal import butter,sosfiltfilt
        from winding_check import grip
        r['overlaps']=[e['strong_overlap_ms'] for e in grip(z)]
        r['fourth']=np.round(z['fn'][5980:6120:10],3).tolist()
        r['chain']=chain(z['q'][4800:5401,:29])
        r['filtered']=chain(sosfiltfilt(butter(4,10,fs=500,output='sos'),z['q'][:,:29],axis=0)[4800:5401])
        r['left_filtered']=chain(sosfiltfilt(butter(4,10,fs=500,output='sos'),z['q'][:,29:58],axis=0)[4800:5401])['fingers_500']['rms']
        r['max_third']=float((abs(z['h'][4700:5900,1]*1000+29.)*(z['fn'][4700:5900,1]>.5)).max())
        r['thumb']=float(np.rad2deg(z['q'][5150:5400,37].max()))
        r['paid']=float(z['unwound'][6055])
        r['left_energy']=float(np.sum(np.diff(z['q'][:,36:58],3,axis=0)**2)*500**6/22)
        r['startup']=float(np.mean(np.diff(z['q'][:101,36:58],3,axis=0)**2)**.5*500**3)
        r['first_ix']=float((abs(z['h'][2800:4050,1]*1000+29.)*(z['fn'][2800:4050,1]>.5)).max())
        r['pending_load']=z['ft'][1899,3:,1].tolist()
        r['rollstart']=float(np.mean(np.diff(z['q'][1850:1951,36:58],3,axis=0)**2)**.5*500**3)
        r['at']=float(z['slip_event'][0])
        # Screen the critical windows for actuator impacts. Never resample solver states.
        j3=np.diff(z['q'][4800:5401,7:29],3,axis=0)*500**3
        r['rim_trace']=np.round(np.c_[z['fn'][5270:5330,5],z['h'][5270:5330,5]*1000,z['q'][5270:5330,47]*180/np.pi,z['fn'][5270:5330,1],z['depth'][5270:5330,5]*1000,z['q'][5270:5330,45]*180/np.pi],5).tolist()
        r['events']=[[float((i+4801.5)/500),int(abs(j3[i]).argmax())+7,float(abs(j3[i]).max())] for i in np.argsort(-(j3*j3).sum(1))[:4]]
        r['watch']=[z['x'][np.round(np.array([6.62,7.8,8.25,9.85,10.43,10.55,11.94])*500).astype(int)].tolist(),z['axis'][np.round(np.array([6.62,7.8,8.25,9.85,10.43,10.55,11.94])*500).astype(int)].tolist()]
        r['digit']=int(z['slip_event'][1])
        r['force']=float(z['slip_event'][2])
        r['limits']=int(z['limits_hit'])
        r['offset']=(np.array(z['h'][[5245,5305,5800],1])*1000+29.).tolist()
        (work/(name+'_profile.json')).write_text(json.dumps(r,indent=2)+'\n')
        print(name,'R/L',np.round([r['R3'],r['L3'],r['Rwind'],r['Lwind'],*r['offset']],3),flush=True)
    except RuntimeError as e:
        if 'Abort transfer' not in str(e):raise
        print(name,str(e),flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('keys',nargs='+')
    p.add_argument('--jobs',type=int,default=6)
    p.add_argument('--both',action='store_true')
    p.add_argument('--full',action='store_true')
    p.add_argument('--half',action='store_true')
    a=p.parse_args()
    d=json.loads(Path(__file__).with_name('nip_cases.json').read_text())
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        list(pool.map(trial,[(k,d[k],h,a.full) for k in a.keys for h in ([0,1] if a.both or a.full else [int(a.half)])]))
