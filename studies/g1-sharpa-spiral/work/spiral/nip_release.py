"""Fail closed before loading human frames for a paired simulation."""
from pathlib import Path
import json,hashlib,re
import numpy as np

folder=Path(__file__).resolve().parents[2]/'outputs/video_retarget/feed'

def require(condition,label):
    if not condition:
        raise ValueError("Comparison withheld. "+label)

def load_pair(key):
    require(re.fullmatch('[a-zA-Z0-9_]+',key),'Invalid case name')
    def read(name):
        return json.loads((folder/(name+'.json')).read_text())
    rec=read(key+'_record')
    for label in ('paired_wbc_pass','full_rate_transfer_check','both_hands_clear_100hz',
                  'reel_node_check','reel_surface_check','unbroken_tension_check','complete'):
        require(rec[label] is True,label)
    require(len(rec['cases'])==2,'Missing partner')
    pair=read(key+'_pair')
    require(pair['complete'] is True,'Paired result')
    require(max(pair['max_roll_difference_mm'],pair['max_tool_difference_mm'])<.5,'Step divergence')
    for i,case in enumerate(rec['cases']):
        name=key+('Half' if i else '')
        path=folder/(name+'.npz')
        signature=hashlib.sha256(path.read_bytes()).hexdigest()
        require(case['name']==name and case['sha256']==pair[name]['sha256']==signature,'Stale traces')
        require(case['passes_numerical_gates'] and case['clear'] and case['peak_loaded_axial_mm']<5.,
                'Task, grip or hand clearance')
        require(case['roll_surface']['samples']==796 and case['roll_surface']['over_0p01mm']==0,
                'Reel surface')
        require(case['reel_mesh']['full']['over_0p01mm']==0 and case['reel_mesh']['full']['samples']==3201,'Full mesh')
        require(case['low_tension']['nonpositive_steps']==0,'Tension')
        for suffix in ('left','right','left_thumb','web','hands','audit'):
            item=read(name+'_'+suffix)
            require(item['sha256']==signature,suffix+' fingerprint')
            if suffix in ('left','right','left_thumb'):
                require(item['mesh']=='nip' and item['refine']>=3 and item['clear'] and item['intersecting_samples']==0 and item['samples']==3201,suffix)
            elif suffix=='web':
                require(len(item['penetration_mm'])==800 and max(item['penetration_mm'])==0.,'Depth grid')
            elif suffix=='hands':
                require(item['hand_clear'],'Hand shell')
            else:
                require(item['pass'] and all(item['gates'].values()),'Numerical validation')
        with np.load(path,allow_pickle=False) as z:
            require(float(z['dt'])==(.00025 if i else .0005) and float(z['max_loaded_axial_mm'])<5.,
                    'Solver time step or axial error')
            require(int(z['unilateral'])>0 and float(z['guard'])>0,'Missing reel contact')
    target=folder/(key+'_verified')
    target.mkdir(exist_ok=True)
    return target,dict(main=read(key+'_audit')),dict(np.load(folder/(key+'.npz'),allow_pickle=False))

if __name__=='__main__':
    import sys
    load_pair(sys.argv[1])
