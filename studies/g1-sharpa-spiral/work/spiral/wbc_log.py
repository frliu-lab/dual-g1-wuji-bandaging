"""Public 100 Hz policy outputs. Excludes camera and human data."""
from pathlib import Path
import numpy as np,hashlib,json
from wbc_model import dv
p=Path(__file__).resolve().parents[2]/'outputs/video_retarget/fullbody'
def save():
    s=json.loads((p/'results.json').read_text())
    assert s['pass']
    from wbc_ankle import audit
    ankle={}
    for k in ('main','half','probe','probeHalf','lowGrip','lowGripHalf','push','pushHalf'):
        with np.load(p/(k+'.npz')) as z:
            ankle[k]=audit(z)
            assert ankle[k]['no_new_part_intersections'] and ankle[k]['elapsed_interval_s']==[0.,32.]
    (p/'ankles.json').write_text(json.dumps(ankle,indent=2))
    logs={}
    for key in ('main','push'):
        path=p/(key+'.npz')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==s[key]['sha256']
        z=np.load(path)
        q=z['wbc_updates']
        use=q[:,0]*z['dt']>=.12-1e-9
        ix=np.rint((q[use,0]*z['dt']-.12)*500).astype(int)
        assert np.array_equal(ix,np.arange(0,16001,5))
        assert np.max(abs(q[use,1:30]-z['body_motor'][ix]))<1e-7
        logs[key+'_torque']=q[use,1:30].astype('f')
        logs[key+'_acceleration']=q[use,30:65].astype('f')
        logs[key+'_predicted_ground']=q[use,65:].reshape(-1,2,5,3).astype('f')
        logs[key+'_wrench']=z['body_wrench'][ix].astype('f')
        logs[key+'_position']=z['body_q'][ix]
        logs[key+'_velocity']=z['body_v'][ix].astype('f')
    logs.update(time_s=ix*.002,body_dof=dv,body_caps=z['body_caps'])
    np.savez_compressed(p/'wbc_100Hz.npz',**logs)
    print((p/'wbc_100Hz.npz').stat().st_size)
if __name__=='__main__':save()

