"""Why 500 Hz centre travel and full-rate shear travel need separate labels."""
import json,sys
import numpy as np
from shift_evidence import ROOT,BASE

def centre(trace,dt):
    # Same interval convention as glide_evidence.check at either sample rate.
    released=trace[:,0]==0.
    ranges=np.flatnonzero(np.diff(np.r_[False,released,False])).reshape(-1,2)
    if len(ranges)!=2:raise ValueError('expected both withdrawals')
    start,stop=ranges[1]
    sl=trace[start-1:(start+stop)//2+1]
    mask=np.minimum(sl[1:,1],sl[:-1,1])>0.
    return float(abs(np.diff(sl[:,2]))[mask].sum()),float(trace[start+round(.008/dt),1])

def run(key):
    doc=json.loads((ROOT/(key+'_shift.json')).read_text())
    if not doc['passed'] or doc['baseline']!=BASE:raise ValueError('incomplete transfer')
    for suffix,pair in zip(('','Half'),doc['pairs'],strict=True):
        dt=pair['dt_ms']/1000.
        for stem,phase in ((BASE,'before'),(key,'after')):
            name=stem+suffix
            with np.load(ROOT/(stem+'_glide.npz')) as pack:
                trace=pack[name+'_release']
            exact,force=centre(trace,dt)
            coarse,check=centre(trace[::round(.002/dt)],.002)
            np.testing.assert_allclose(check,force,atol=1.e-12)
            np.testing.assert_allclose(coarse,pair[phase]['third_release_mm'],atol=1.e-9)
            print(name,'centre travel in mm (native, 500 Hz), residual N at +8 ms',
                  np.round([exact,coarse,force],7))
if __name__=='__main__':run(sys.argv[1])

