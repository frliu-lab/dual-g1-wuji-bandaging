"""Portable audit of the two matched step sizes. Needs only NumPy and the small export."""
from pathlib import Path
import numpy as np
import json,sys
work=Path(__file__).resolve().parents[2]/'outputs/video_retarget/feed'
def verify(key):
    report=json.loads((work/(key+'_axial.json')).read_text())
    if report['case']!=key or not report['passed']:raise ValueError(key)
    with np.load(work/(key+'_comparison.npz')) as f:
        for j,pair in enumerate(report['pairs']):
            for phase,k in [('before',report['baseline']),('after',key)]:
                name=k+('Half' if j else '')
                s=pair[phase]
                path=f[name+'_path']
                offset=f[name+'_offset_mm']
                force=f[name+'_force']
                pressure=f[name+'_normal']
                angles=f[name+'_index_thumb_rad']
                if path.shape!=(15920*(1+j),6) or pressure.shape!=offset.shape or offset.shape!=(3980,6) or angles.shape!=(801,2):
                    raise ValueError('sample count')
                v=np.degrees(abs(np.diff(angles,axis=0)))
                np.testing.assert_allclose([path.sum(),np.max(np.abs(offset)*(pressure>.5)),min(force),max(force),
                                            v[150:173,0].max(),v[250:273,0].max(),v[647:676,1].max()],
                         [s['axial_path_mm'],s['winding_500hz_max_mm'],s['min_N'],s['max_N'],
                          *s['index_peak_40ms_deg'],s['thumb_approach_peak_40ms_deg']],rtol=1e-10,atol=1e-10)
                np.testing.assert_allclose(path.sum(axis=0),s['path_by_pad_mm'])
                np.testing.assert_allclose(force.std(),s['winding_std_N'])
                for evt in s['transfers']:
                    t=round((evt['at_s']-5.6)*500)
                    hit=pressure[t-150:t+151].min(axis=1)>1.5
                    change=np.flatnonzero(np.diff(np.r_[False,hit,False])).reshape(-1,2)
                    duration=max((2*(y-x) for x,y in change),default=0)
                    if duration!=evt['strong_overlap_ms']:raise ValueError('contact duration')
                print(name,'sum axial slide mm',path.sum(),'worst 500 Hz offset mm',s['winding_500hz_max_mm'],'signed N',min(force),max(force))
if __name__=='__main__':verify(sys.argv[1])
