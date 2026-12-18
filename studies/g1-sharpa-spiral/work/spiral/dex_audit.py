"""Audit the same simulated states used by the viewer, not the IK waypoints."""
from solve import *
import hand_self,hand_shell,hand_tool,hashlib,sys
from finger_dynamics import fi
from pathlib import Path
import json
root=out/'dex'
def motion(z):
    # Consecutive frames below 1 degree/sec in every joint of a hand.
    speed=np.diff(z['q'][::20,fi],axis=0).reshape(-1,2,22)*25
    result={}
    for s,key in enumerate(('right','left')):
        v=speed[:,s]
        slow=abs(v).max(1)<np.deg2rad(1.)
        spans=np.flatnonzero(np.diff(np.r_[False,slow,False])).reshape(-1,2)
        result[key]=dict(static_s=float(slow.sum()/25),
          longest_static_s=float(np.diff(spans,axis=1).max(initial=0)/25),
          max_rad_s=float(abs(v).max()),accel_rms_rad_s2=float(np.mean((np.diff(v,axis=0)*25)**2)**.5),
          max_rad_s2=float(abs(np.diff(v,axis=0)*25).max()),
          peak_mcp_flexion_spread_deg=float(np.rad2deg(np.ptp(z['q'][:,fi[s*22+np.array([5,9,13,18])]],axis=1).max())))
    return result
def check(path,old=False,hz=25):
    z=dict(np.load(path))
    assert z['q'].shape==(16001,58) and len(z['web'])==3201
    r=dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),motion=motion(z))
    r['shell']=hand_shell.audit(z,stride=500//hz)
    r['hand']=hand_self.audit(z,stride=500//hz)
    r['interface']=hand_tool.audit(z,hz=hz,grid=10,rim='original' if old else 'conformal')
    r['minimum_mm']={}
    for tag,v in r['shell']['minimum'].items():
        r['minimum_mm'][tag]=v['all_lower_mm']
    for tag,item in [('tool',r['interface']['tool']),('cloth',r['interface']['cloth'])]:
        # Do not classify a soft pad's deflection as a rigid phalanx.
        for kind in ('cap','visual'):
            gaps=[float(v['gap_mm']) for k,v in item.items() if ('_cap' in k)==(kind=='cap')]
            r['minimum_mm'][tag+'_'+kind]=min(gaps,default=None)
    r['hand_clear']=bool(r['hand']['finger_palm']['peak_mm']==0. and r['shell']['sampled_shell_clear'] and
        all(not r['hand'][k]['frames_intersecting'] for k in ['opposite','interdigit']) and
        all((r['minimum_mm'][k] is None or r['minimum_mm'][k]>=0) for k in ('tool_visual','cloth_visual')))
    return r
def main(key,hz=25):
    path=out/'fullbody'/'main.npz' if key=='original' else root/(key+'.npz')
    r=check(path,key=='original',hz)
    (root/(key+'_hands.json')).write_text(json.dumps(r,indent=2))
    print(key,r['minimum_mm'],r['hand']['finger_palm']['peak_mm'],r['motion'])
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 25)
