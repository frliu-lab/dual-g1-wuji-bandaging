"""Independent prefix sweeps. Candidates must subsequently restart at pickup."""
import os,sys
for n in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[n]='1'
import json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import io

def screen(z):
    from nip_exact import Links,d,m,mj
    from nip_surface import frame
    links=[Links(side) for side in ('left','right')]
    ends=np.cumsum(z['fine_rows']+1)
    for j in range(2800,min(len(z['body_q']),6781)):
        if j%5:
            i=4*(j//5)+(j%5)-1
            n=int(z['fine_rows'][i])
            panel=z['fine_nodes'][ends[i]-n-1:ends[i]]
        else:
            n=int(z['rows'][j//5])
            panel=z['web'][j//5]
        d.qpos[:]=z['body_q'][j]
        mj.mj_fwdPosition(m,d)
        V,F=frame(panel,n,int(z['logkey'][j,2]),z['x'][j],z['axis'][j],int(z['refine']))
        V=np.ascontiguousarray(V,dtype=float)
        F=np.ascontiguousarray(F,dtype=np.int64)
        low,high=V.min(0),V.max(0)
        for hand in links:hand.check(j,V,F,low,high)
    return {k:(round(v[0]/500,3),round(v[-1]/500,3),len(v)) for h in links for k,v in h.events.items() if v}

def trial(case):
    key,opt,end,half=case
    from nip_sim import simulate
    try:
        with redirect_stdout(io.StringIO()) as s:
            z=simulate(dt=.00025 if half else .0005,save='',end=end,**opt)
    except RuntimeError as e:
        if 'Abort transfer' not in str(e):raise
        print(key,str(e),flush=True)
        return False
    f=z['force_stats'];t=f[:,0];L=z['slip_log'][:,0]
    chunks=np.split(np.arange(len(t)),np.searchsorted(t,[7.,9.,11.,12.25]))
    a=[round(float(f[g,1].min()),4) for g in chunks if len(g)]
    b=[round(float(L[g,4].sum()),3) for g in chunks if len(g)]
    fn=z['fn']
    if len(fn)>5399:
        ix=slice(5175,5400)
        move=np.abs(np.diff(z['h'][ix,4]))*1000.
        held=fn[ix,4]
        low=np.minimum(held[1:],held[:-1])
        print(key,'third total & weak (pad centre, 500Hz)',np.round([move[low>0].sum(),
            move[(low>0)&(low<=.5)].sum()],4))
        print(key,'R axial (10.49/10.61)',np.round(1000*z['h'][[5245,5305],1]+29,4))
    spans=np.diff(np.flatnonzero(np.diff(np.r_[False,fn.min(1)>.8,False])).reshape(-1,2),axis=1).ravel()*2
    if len(fn)<6780:
        nn=fn[3219:3470,4]
        print(key,'release',round(1000*float(abs(np.diff(z['h'][3219:3470,4]))[(nn[1:]>0)&(nn[:-1]>0)].sum()),3),
              'valley',np.round(t[f[:,1].argmin()],4),'peak',np.round(z['max_load'],4),'event',np.round(z['slip_event'][:2],4))
    if len(fn)>=6780:
        from feather_drag import drag
        a_drag=drag(z)
        from glide_evidence import unload
        release=unload(z['release_trace'],float(z['dt']))
        print(key+('Half' if half else ''),'releases',np.round([[e['duration_ms'],e['free_before_rim_ms'],e['radial_gap_at_rim_mm'],e['contact_motion_mm']] for e in release],3))
        print(key+('Half' if half else ''),'drag release/approach',np.round([a_drag['release_mm'],a_drag['approach_mm']],3))
        from winding_check import grip
        events=grip(z)
        print(key,'min receiver',round(min(e['pad_min_N'] for e in events),3),
            'jerk',round(np.mean(np.diff(z['q'][::20,36:],n=3,axis=0)**2)**.5*25**3,2))
        print(key+('Half' if half else ''),'strong', [e['strong_overlap_ms'] for e in events],
          'peak load,sd,peak angle',np.round([z['max_load'], f[:,1].std(),np.rad2deg(abs(np.diff(z['q'][::20,43]))).max()],5),
          'path',np.round(L.sum(0),3),'at',np.round(z['slip_event'],4),flush=True)
    print(key+('Half' if half else ''),a,b,'LI,sum,ax,peak,p01,pinch',
        np.round([L[:,4].sum(),L.sum(),z['max_loaded_axial_mm'],f[:,1].max(),np.quantile(f[:,1],.01),z['min_pinch']],4),
        'overlap',spans,'bad',z['bad_pairs'],s.getvalue()[:90],flush=True)
    if int(opt['dense_pads']) and not z['bad_pairs']:
        print(key+('Half' if half else ''),'cross',screen(z),flush=True)
    return not z['bad_pairs']

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('names',nargs='+')
    p.add_argument('--end',type=float,default=8.)
    p.add_argument('--both',action='store_true')
    p.add_argument('--jobs',type=int,default=6)
    p.add_argument('--inspect',action='store_true')
    args=p.parse_args()
    opts=json.loads(Path(__file__).with_name('nip_cases.json').read_text())
    variants=json.loads(Path(__file__).with_name('feather_sweeps.json').read_text())
    for name,updates in variants.items():
        if name in opts: raise ValueError('case collision '+name)
        opts[name]=dict(opts['calm1'],**updates)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(trial,[(k,dict(opts[k],dense_pads=int(args.inspect)),args.end,h) for k in args.names for h in range(1+args.both)]))

