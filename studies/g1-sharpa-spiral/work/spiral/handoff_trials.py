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
        from handoff_evidence import chain
        from scipy.signal import butter,sosfiltfilt
        r['chain']=chain(z['q'][4800:5401,:29])
        r['filtered']=chain(sosfiltfilt(butter(4,10,fs=500,output='sos'),z['q'][:,:29],axis=0)[4800:5401])
        r['max_third']=float((abs(z['h'][4700:5900,1]*1000+29.)*(z['fn'][4700:5900,1]>.5)).max())
        r['thumb']=float(np.rad2deg(z['q'][5150:5400,37].max()))
        r['paid']=float(z['unwound'][6055])
        r['at']=float(z['slip_event'][0])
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

