"""Publish and re-read lossless grip and tension samples independently of the renderer."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
BASE=Path(__file__).resolve().parents[2]/'outputs/video_retarget/feed'

def check(key,build=False):
    report=json.loads((BASE/(key+'_winding.json')).read_text())
    if not report['passed'] or report['case']!=key:
        raise ValueError('Unverified pair')
    small=BASE/(key+'_loads.npz')
    sources=[]
    fields={}
    for p,suf in zip(report['pairs'],('','Half'),strict=True):
        for label,n in [('before','drape2'),('after',key)]:
            name=n+suf
            row=p[label]
            source=BASE/(name+'.npz')
            sources.append((row,name,p['dt_ms']))
            if not build:continue
            if hashlib.sha256(source.read_bytes()).hexdigest()!=row['sha256']:
                raise ValueError('Mismatched simulation')
            with np.load(source) as z:
                fields[name+'_force']=z['force_stats'][:,1].copy()
                fields[name+'_pads']=z['fn'][2800:6780]
                fields[name+'_feedback']=z['sense'][2800:6780]
                fields[name+'_grip']=z['grip'][2800:6780]
                fields[name+'_offset']=z['h'][2800:6780]
                if label=='after':fields[name+'_controller']=z['receiver_log']
    if build:np.savez_compressed(small,**fields)
    with np.load(small,allow_pickle=False) as data:
        for row,name,dt in sources:
            f=data[name+'_force']
            pads=data[name+'_pads']
            feel=data[name+'_feedback']
            grip=data[name+'_grip']
            if f.shape!=(round(7960/dt),) or pads.shape!=feel.shape or pads.shape!=(3980,6):
                raise ValueError(name+' incomplete')
            np.testing.assert_allclose([f.min(),f.max(),np.sum(f<.05)*dt,5.6+f.argmin()*dt/1000],
                [row['min_N'],row['max_N'],row['under_50mN_ms'],row['min_at_s']],rtol=0,atol=1e-9)
            idx=np.argwhere((grip[:-1]>.75)&(grip[1:]<=.75))
            for (i,k),event in zip(idx,row['transfers'],strict=True):
                p=slice(3*(1-k),3*(2-k))
                np.testing.assert_allclose([(i+2801)/500,feel[i-9:i+12,p].min(),pads[i-9:i+12,p].min()],
                    [event['at_s'],event['sensed_min_N'],event['pad_min_N']],rtol=0,atol=1e-10)
            print(name,len(f),float(f.min()),float(f.max()),row['min_receiver_N'])
if __name__=='__main__':check(sys.argv[1],'--build' in sys.argv)

