"""Compare simulations at matched step sizes. Run only after both pairs pass."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
from nip_release import load_pair,folder

def extract(name):
    path=folder/(name+'.npz')
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    motion=json.loads((folder/(name+'_motion.json')).read_text())
    assert motion['sha256']==sha
    with np.load(path) as z:
        q=z['q']
        stats=z['force_stats']
        assert len(q)==16001 and stats[:,1].min()>0
        assert np.isfinite(q).all()
    v=q[::20]
    s={}
    for hand in ('left','right'):
        t=motion['phases']['all'][hand]
        s[hand]=dict(worst_40ms_deg=t['jump_40ms']['joint_deg']['max'],
            rms_accel_rad_s2=t['visible']['accel_rad_s2']['rms'],
            rms_jerk_rad_s3=t['visible']['jerk_rad_s3']['rms'],
            raw_500Hz_jerk_rad_s3=t['raw']['jerk_rad_s3']['rms'],
            filtered_jerk_rad_s3=t['filtered']['jerk_rad_s3']['rms'],
            quiet_s=t['rhythm']['quiet_s'],
            carry_ring_pinky_similarity=motion['phases']['carry_cut'][hand]['rhythm']['active_ring_pinky_cosine'])
    def jump(col,a,b):
        return float(np.degrees(np.max(np.abs(np.diff(v[round(a*25):round(b*25)+1,col])))))
    def peak(col,a,b):return float(np.degrees(np.max(q[round(a*500):round(b*500)+1,col])))
    s.update(file=name,sha256=sha,release_index_1_deg=jump(43,6.12,6.92),
             release_index_3_deg=jump(43,10.12,10.92),
             approach_pinky_deg=peak(25,25.24,26.85),
             withdraw_thumb_deg=peak(9,28.02,29.84),
             tool_reach_wrist_accel_rad_s2=float(np.max(abs(np.diff(v[358:391,4],n=2)))*625))
    return s

def compare(key):
    for k in ('mesh4v1',key):load_pair(k)
    result=dict(assumptions=[
        'These are measured states from two independent rollouts per configuration. No video interpolation.',
        '25 Hz consecutive-angle differences and finite-difference RMS. See each motion log for 500 Hz raw and filtered diagnostics.',
        'The finger speed metrics are proxies for smoother motion. There is no human-finger ground truth here.'],
        matched=[])
    for suffix in ('','Half'):
        old,new=[extract(q+suffix) for q in ('mesh4v1',key)]
        for h in ('left','right'):
            print(h,suffix,[(k,round(old[h][k],3),round(new[h][k],3)) for k in old[h] if old[h][k] is not None and new[h][k] is not None])
        print('angles',[(k,round(old[k],2),round(new[k],2)) for k in ('release_index_1_deg','release_index_3_deg','approach_pinky_deg','withdraw_thumb_deg','tool_reach_wrist_accel_rad_s2')])
        result['matched'].append(dict(before=old,after=new))
    (folder/(key+'_improvement.json')).write_text(json.dumps(result,indent=2,allow_nan=False))
    with np.load(folder/(key+'_robot.npz')) as z:
        y=dict(z)
        count=int(y['rows'].max())+1
        y['web']=y['web'][:,:count].astype('f')
        np.savez_compressed(folder/(key+'_playback.npz'),**y)
if __name__=='__main__':compare(sys.argv[1])

