"""Fair matched comparisons against braid3, retaining the existing numerical gates."""
import sys,json
import numpy as np
from pathlib import Path
from winding_check import fields,gates
from nip_release import require,folder,load_pair
from winding_support import TransferSupport

def read(name):
    return json.loads((folder/(name+'.json')).read_text())

def profile(name,bundle):
    r=fields(name)
    with np.load(folder/(name+'.npz')) as z:
        if name in ('braid3','braid3Half'):
            with np.load(folder/(name+'_slip.npz')) as t:
                require(t['sha256'].item()==r['sha256'],'wrong replay')
                slip=t['slip_log']
        else:
            slip=z['slip_log']
        require(slip.shape==(r['winding_steps'],2,6) and np.isfinite(slip).all() and np.min(slip)>=0,'sliding log')
        sl=slice(2800,6780)
        q=z['q'][::20]
        v=z['h'][sl]*1e3-[-38.,-29.,-47.,38.,47.,29.]
        load=z['fn'][sl]>.5
        factor=z['factor'][sl,:,0]
        delta=abs(np.diff(v,axis=0))*((factor[1:]<.999)&load[:-1]&load[1:])
        r['winding_std_N']=float(np.std(z['force_stats'][:,1]))
        r['min_high_load_ms']=min(event['strong_overlap_ms'] for event in r['transfers'])
        r['axial_path_mm']=float(slip[:,0].sum())
        r['path_by_pad_mm']=slip[:,0].sum(axis=0).tolist()
        r['limit_ms_by_pad']=slip[:,1].sum(axis=0).tolist()
        r['sample_path_500hz_mm']=float(delta.sum())
        r['winding_500hz_max_mm']=float(np.max(abs(v)*load))
        r['index_peak_40ms_deg']=[float(np.rad2deg(abs(np.diff(q[j:j+24,43])).max())) for j in (150,250)]
        r['thumb_approach_peak_40ms_deg']=float(np.rad2deg(abs(np.diff(q[647:677,9])).max()))
        for k,x in dict(path=slip[:,0],normal=z['fn'][sl],offset_mm=v,force=z['force_stats'][:,1],
                        index_thumb_rad=q[:,[43,9]]).items():
            bundle[name+'_'+k]=x
    return r

def changed(a,b):
    return dict(axial_peak=b['max_drift_mm']<=.90*a['max_drift_mm'],
                cumulative=b['axial_path_mm']<.95*a['axial_path_mm'],
                index_slip=b['path_by_pad_mm'][1]<a['path_by_pad_mm'][1],
                every_release=all(y<x for x,y in zip(a['index_peak_40ms_deg'],b['index_peak_40ms_deg'])),
                smoother_left=b['motion']['left']['worst_40ms_deg']<a['motion']['left']['worst_40ms_deg'],
                smoother_right=b['motion']['right']['worst_40ms_deg']<a['motion']['right']['worst_40ms_deg'],
                tension_margin=b['min_N']>=.065 and b['p01_N']>.10)

def verify(key):
    for name in ('drape2','braid3',key):load_pair(name)
    rec=read(key+'_record')
    cfg=json.loads(Path(__file__).with_name('nip_cases.json').read_text())
    def fixed(row):
        return {k:v for k,v in row.items() if k not in TransferSupport.names and k not in ('fit','steer','dense_pads')}
    opts=cfg[key]
    require(fixed(opts)==fixed(cfg['braid3']) and opts['fit'].startswith(cfg['braid3']['fit']+'+'),'physical parameters')
    report=dict(baseline='braid3',case=key,config=opts,passed=True,pairs=[])
    bundle={}
    for j,suffix in enumerate(('','Half')):
        name=key+suffix
        dense=read(name+'_dense')
        case=rec['cases'][j]
        with np.load(folder/(name+'.npz')) as z:
            for k,v in opts.items():require(z[k].item()==v,'config '+k)
        a=profile('braid3'+suffix,bundle)
        b=profile(name,bundle)
        ok=gates(fields('drape2'+suffix),b)
        ok['overlap']=case['min_overlap_ms']>=220
        ok['post_release']=case['min_bonds_after_press']>=9 and case['release_s']>=3.7
        ok['hands_500hz']=dense['sha256']==b['sha256'] and dense['hz']==500 and dense['clear'] and dense['samples']==16001 and dense['extra']==12800 and all(not dense['hands'][s]['crossings_by_link'] for s in ('left','right'))
        ok.update(changed(a,b))
        ok['high_load_overlap']=b['min_high_load_ms']>=a['min_high_load_ms']
        ok['tension_dispersion']=b['winding_std_N']<=1.02*a['winding_std_N']
        report['passed'] &= all(ok.values())
        report['pairs'].append(dict(dt_ms=case['dt_ms'],before=a,after=b,gates=ok))
        print(name,b['max_drift_mm'],b['axial_path_mm'],b['min_N'],[k for k,v in ok.items() if not v])
    (folder/(key+'_axial.json')).write_text(json.dumps(report,indent=2,allow_nan=False))
    require(report['passed'],'paired dexterity checks')
    np.savez_compressed(folder/(key+'_comparison.npz'),**bundle)
    return report

if __name__=='__main__':verify(sys.argv[1])

