"""Blend target corrections in reference time only. Rerun full dynamics separately."""
import sys
import numpy as np
from pathlib import Path
home=Path(__file__).resolve().parents[2]/'outputs/video_retarget/feed'
t=np.arange(801)/25
def get(tag):
    with np.load(home/(tag+'.npz')) as v:
        np.testing.assert_allclose(t,v['t'])
        return v['dq'].copy()
def ramp(a,b):
    x=np.clip((t-a)/(b-a),0,1)
    return (x**3*(10+x*(-15+6*x)))[:,None]
def build(name,p='silk_p0',free='silk_free',peak='silk_peak',hand=.8,transfer=0.,wrist=.85,full=0.,tool=0.,early=0.,pink=1.,ring=1.):
    a=get(free)
    b=get(peak)
    # Do not move a finger twice where the approach already controls it.
    a[:,:29]*=(1-ramp(24.1,24.65))
    a*=hand*(early+(1.-early)*ramp(13.5,14.2))
    w=(transfer*(1-ramp(12,13))+wrist*(ramp(13,14)-ramp(16,16.6))+
       tool*(ramp(16,16.6)-ramp(18,19))+full*(ramp(21,23)-ramp(25,25.6)))
    dq=get(p).copy()
    # Reserve extra clearance around the loose material under the fixture.
    gate=ramp(25.,25.7)*(1.-ramp(26.57,27.18))
    dq[:,20:24]*=1.-gate*(1.-ring)
    dq[:,24:29]*=1.-gate*(1.-pink)
    dq+=a+w*b
    assert np.isfinite(dq).all()
    np.savez_compressed(home/(name+'.npz'),t=t,dq=dq)

if __name__=='__main__':
    import json
    build(sys.argv[1],**json.loads(sys.argv[2]))
