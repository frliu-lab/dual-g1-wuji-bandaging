"""Validate left wrist vs torso during cutting, and unloaded post-release reference."""
import hashlib
import json
import numpy as np
from reed_evidence import BASE, ROOT, read, require

RATE = 500
SHEAR = slice(10000, 10701)  # 20.00 to 21.40 s
FREE = slice(12570,12831)    # 25.14 to 25.66 s
LINKS = ('torso_link', 'left_wrist_pitch_link')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def collect(name, fingerprint, packet):
    path = ROOT/(name+'.npz')
    require(sha(path)==fingerprint, 'wrong shear trajectory')
    with np.load(path,allow_pickle=False) as raw:
        np.testing.assert_allclose(raw['t']+5.60,np.arange(16001)/RATE,atol=1.e-9,rtol=0.)
        poses = raw['body_q'][SHEAR,22:29]
        np.testing.assert_array_equal(poses,raw['q'][SHEAR,29:36])
        packet[name] = poses
        packet[name+'_force'] = raw['fn'][FREE,3:6]
        require(raw['rows'][2030]>=57 and raw['logkey'][10150,2]==0, 'already cutting')
        packet[name+'_web']=raw['web'][2030,55:57]
        packet[name+'_tool']=raw['tool'][10150,:12]
        packet[name+'_shift']=np.array(float(raw['edge_shift_mm']) if 'edge_shift_mm' in raw else 0.)
        require(raw['bad_pairs'].item()==0 and raw['limits_hit'].item()==0,'invalid trial')


def distances(model, data, joints):
    import mujoco as mj
    require(joints.shape==(701,7) and np.isfinite(joints).all(), 'invalid wrist packet')
    torso,wrist = (model.geom(name).id for name in LINKS)
    require(model.body(model.geom_bodyid[wrist]).name==LINKS[1]
            and model.body(model.geom_bodyid[torso]).name==LINKS[0]
            and model.joint('left_shoulder_pitch_joint').qposadr[0]==22
            and model.joint('left_wrist_yaw_joint').qposadr[0]==28, 'model mismatch')
    # Both collision bodies share a torso frame. Only the seven left arm
    # angles can affect relative pose. Retain a fixed base during this check.
    data.qpos[:] = model.qpos0
    result = np.empty(len(joints))
    for i,q in enumerate(joints):
        data.qpos[22:29] = q
        mj.mj_fwdPosition(model,data)
        result[i] = 1000.*mj.mj_geomDistance(model,data,torso,wrist,.05,None)
    return result


def free_stats(q, force):
    require(force.shape==(261,3) and (force==0.).all(), 'loaded fingers during release blend')
    x = q[FREE,:13]
    require(x.shape==(261,13) and np.isfinite(x).all(), 'missing finger trajectory')
    j = np.diff(x,n=3,axis=0)*float(RATE)**3
    return dict(left_roll_peak_N=float(force.max()), free_rms_rad_s3=float(np.sqrt((j*j).mean())),
                free_peak_rad_s3=float(abs(j).max()))


def read_edge(packet,name,gain):
    tool = packet[name+'_tool']
    web = packet[name+'_web']
    require(tool.shape==(12,) and web.shape==(2,11,3), 'incomplete cutting pose')
    R = tool[3:].reshape(3,3)
    np.testing.assert_allclose(R.T@R, np.eye(3), atol=1.e-7)
    x = (web-tool[:3])@R
    v = x[1]-x[0]
    require(np.all(np.abs(v[:,2])>1.e-8), 'parallel seam')
    t = -x[0,:,2]/v[:,2]
    require(np.all((0.<=t)&(t<=1.)), 'seam out of range')
    xs = 1.e3*(x[0,:,0]+t*v[:,0])
    dist = float((xs[0]+2*xs[5]+xs[10])/4)
    err = 4.80-dist
    a = min(1.,max(0.,(err-.08)/.12))
    expected = min(.52, gain*err*a**3*(10.-15.*a+6.*a**2))
    measured = float(packet[name+'_shift'])
    require(abs(expected-measured)<1.e-10 and 0. <= measured <= .52, 'edge trim mismatch')
    return dict(centroid_mm=round(dist,9), right_trim_mm=measured)


def replay(key,write,*,baseline,stage):
    import mujoco as mj
    from scene import build
    report = read(key+'_'+stage)
    require(key != baseline and report['case']==key and report['baseline']==baseline
            and report['passed'],'unverified trajectory')
    path = ROOT/(key+'_wrist.npz')
    if write:
        packet = {}
        for i,suffix in enumerate(('', 'Half')):
            for name,role in ((baseline,'before'),(key,'after')):
                collect(name+suffix,report['pairs'][i][role]['sha256'],packet)
        np.savez_compressed(path,**packet)
    model = build('bare')
    data = mj.MjData(model)
    result = dict(case=key, baseline=baseline, hz=RATE, wrist_window_s=[20.,21.4], links=list(LINKS),
                  free_window_s=[25.14,25.66], digest=sha(path), pairs=[])
    with np.load(path,allow_pickle=False) as packet:
        for i,suffix in enumerate(('', 'Half')):
            pair = report['pairs'][i]
            out = dict(dt_ms=pair['dt_ms'])
            for case,role in ((baseline,'before'),(key,'after')):
                name = case+suffix
                d = distances(model,data,packet[name])
                require(0.<d.min()<50., 'invalid wrist clearance')
                with np.load(ROOT/(case+'_left'+suffix+'.npz'),allow_pickle=False) as archive:
                    metrics = free_stats(archive[name],packet[name+'_force'])
                edge = read_edge(packet,name,read(name+'_audit')['config'].get('edge_follow',0.))
                out[role] = dict(name=name,**edge,source=pair[role]['sha256'],min_mm=float(d.min()),
                    samples=len(d),time_s=(SHEAR.start+int(d.argmin()))/RATE,**metrics)
            result['pairs'].append(out)
    if write:
        (ROOT/(key+'_wrist.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    saved = read(key+'_wrist')
    for stored,row in zip(saved['pairs'],result['pairs'],strict=True):
        for role in ('before','after'):
            # Rounding at the last digits can differ across MuJoCo builds.
            require(abs(stored[role]['min_mm']-row[role]['min_mm'])<1.e-8,'distance mismatch')
            row[role]['min_mm']=stored[role]['min_mm']
    require(result==saved,'wrist archive mismatch')
    return result


def check(key,write=False):
    return replay(key,write,baseline=BASE,stage='reed')
