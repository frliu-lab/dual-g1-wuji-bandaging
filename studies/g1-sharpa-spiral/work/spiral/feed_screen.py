"""Early triage for complete raw traces. Final checks use feed_pair.py."""
import numpy as np
import sys
from pathlib import Path
root=Path(__file__).resolve().parents[2]/'outputs/video_retarget/feed'
def screen(k):
    with np.load(root/(k+'.npz')) as z:
        if len(z['q'])!=16001:
            print(k,'truncated',len(z['q']))
            return
        b=(z['bonds'][:,55]>=0).sum(1)
        f=z['fn']
        tt=np.flatnonzero(z['logkey'][:,1]>0)
        before=int(b[tt[0]//5-1]) if len(tt) else -1
        spans=np.flatnonzero(np.diff(np.r_[False,f.min(1)>.8,False])).reshape(-1,2)
        ms=((spans[:,1]-spans[:,0]-1)*2)
        print(k,'pre / post',before,int(b[-1]),'limits',int(z['limits_hit']),'bad',int(z['bad_pairs']),
              'loaded_mm',round(float(z['max_loaded_axial_mm']),3),'overlap_ms',ms[ms>6].tolist(),
              'tension',np.round([z['tension_low'],z['tension_high']],4),flush=True)
def pair(k):
    a,b=(root/(k+v+'.npz') for v in ('','Half'))
    if a.is_file() and b.is_file():
        with np.load(a) as u,np.load(b) as v:
            if 'x' in u and 'x' in v and u['x'].shape==v['x'].shape:
                print('max reel difference mm',np.linalg.norm(u['x']-v['x'],axis=1).max()*1.e3)
if __name__=='__main__':
    for arg in sys.argv[1:]:
        screen(arg)
        pair(arg)

