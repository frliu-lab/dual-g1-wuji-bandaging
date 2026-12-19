"""Recompute the two contact-motion metrics and the signed winding statistics with NumPy."""
from pathlib import Path
import sys, json
import numpy as np
from feather_drag import drag

work=Path(__file__).resolve().parents[2]/'outputs/video_retarget/feed'

def check(key):
    r=json.loads((work/(key+'_feather.json')).read_text())
    if not r['passed'] or r['case']!=key or len(r['pairs'])!=2:raise ValueError(key)
    with np.load(work/(key+'_paired.npz')) as data:
        for i,p in enumerate(r['pairs']):
            if p['dt_ms']!=.5/(i+1) or not all(p['gates'].values()):raise ValueError('partner')
            for phase,stem in [('before',r['baseline']),('after',key)]:
                k=stem+('Half' if i else '')
                row=p[phase]
                np.testing.assert_allclose(data[k+'_tilt_deg'][90],row['table']['tilt_at_unload_deg'])
                np.testing.assert_allclose(data[k+'_tripod_N'][130],row['table']['force_at_24p16_N'])
                np.testing.assert_allclose(data[k+'_tripod_N'][160:,0].max(),row['table']['thumb_after_24p22_N'])
                rack=data[k+'_rack_N']
                off=np.flatnonzero(data[k+'_tripod_N'].sum(axis=1)==0.)
                np.testing.assert_allclose([(11950+np.flatnonzero(rack>.01)[0])/500,(11950+off[0])/500,np.sum(rack[off]<=.001)],
                    [row['table'][x] for x in ('first_reaction_s','first_off_s','no_support_samples')])
                slide=data[k+'_path']
                f=data[k+'_force']
                if f.shape!=(15920*(1+i),) or slide.shape!=(len(f),6) or np.any(slide<0):raise ValueError('steps')
                np.testing.assert_allclose(slide.sum(0),row['path_by_pad_mm'])
                np.testing.assert_allclose([slide.sum(),f.min(),np.quantile(f,.01),f.max(),f.std()],
                    [row[x] for x in ['axial_path_mm','min_N','p01_N','max_N','winding_std_N']])
                edges=np.rint((np.array(r['bins_s'][1:-1])-5.6)*1000/p['dt_ms']).astype(int)
                np.testing.assert_allclose([a.min() for a in np.split(f,edges)],row['minima_N'])
                np.testing.assert_allclose([a.sum() for a in np.split(slide[:,4],edges)],row['left_index_intervals_mm'])
                def pad(y):
                    return np.pad(y,((2800,0),)+((0,0),)*(y.ndim-1))
                z=dict(t=(np.arange(6780)-2800)/500,fn=pad(data[k+'_normal']),
                       h=pad((data[k+'_offset_mm']+[-38,-29,-47,38,47,29])*.001),
                       factor=np.zeros((6780,6,1)),grip=np.zeros((6780,2)))
                z['factor'][2800:,4,0]=data[k+'_factor']
                z['grip'][2800:,1]=data[k+'_grip']
                measures=drag(z)
                for field,value in measures.items():
                    if field.endswith('_mm'):np.testing.assert_allclose(value,row['drag'][field],atol=1e-9)
                print(k,'index mm',slide[:,4].sum(),'weak mm',measures['weak_path_mm'],'min N',f.min())

if __name__=='__main__': check(sys.argv[1])

