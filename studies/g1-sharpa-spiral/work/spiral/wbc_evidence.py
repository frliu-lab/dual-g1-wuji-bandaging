"""Paired causality checks and presentation-independent traces at both update rates."""
from wbc_check import *
def read(key,expected=None):
    path=work/(key+'.npz')
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    if expected:assert sha==expected
    z=np.load(path)
    return {k:z[k] for k in ('arm_ref','dt','t','trace','q','finger_trace','tool','feedback_gain','contact_log','act_limits')},sha
def onset(x):
    ids=np.flatnonzero(abs(x).max(axis=-1)>1.e-9)
    assert len(ids)>0
    return int(ids[0])
def main():
    base=json.loads((work/'results.json').read_text())
    stress=json.loads((work/'stress.json').read_text())
    assert base['pass'] and stress['pass']
    report={}
    trials={}
    for name in ['main','half','probe','probeHalf','noFeedback','lowGrip','lowGripHalf','lowOpen','lowOpenHalf']:
        expected=base['nominal_sha256'] if name=='main' else stress.get(name,{}).get('sha256')
        z,digest=read(name,expected)
        report[name]={'sha256':digest}
        t=clock(z)
        f=z['finger_trace']
        h=z['trace']
        assert h.shape==(len(t),59)
        assert np.all(np.isfinite(h)) and np.all(np.isfinite(f))
        assert np.all(np.abs(f[:,2])<=z['act_limits']+1e-6)
        # Retain every torque step from before first touch through the release.
        mask=(t>=11.45)&(t<18.52)
        trials[name]=np.column_stack((t[mask]+pre,h[mask,13:16],h[mask,50:53],h[mask,19:22]*float(z['dt'])*1000,h[mask,56:59],h[mask,22])).astype('f')
        if name not in ('main','half','lowGrip','lowGripHalf'):continue
        if name in ('main','half'):
            p,_=read({'main':'probe','half':'probeHalf'}[name])
            g=p['finger_trace']
            assert np.array_equal(f[:,0,:22],g[:,0,:22])
            reaction=onset(f[:,3,:13]-g[:,3,:13])
            feedback=onset(f[:,4,:13]-g[:,4,:13])
            angle=onset(z['q'][:,7:29]-p['q'][:,7:29])
            cmd=onset(f[:,2,:13]-g[:,2,:13])
            assert reaction<feedback<=reaction+2 and reaction<=cmd<=feedback and angle>reaction
            report[name]['load_response']=dict(first_reaction_s=reaction*.002,first_feedback_s=feedback*.002,
                  first_motor_s=cmd*.002,first_angle_s=angle*.002,
                  peak_feedback_delta_Nm=float(abs(f[:,4,:13]-g[:,4,:13]).max()),
                  max_angle_delta_rad=float(abs(z['q'][:,7:29]-p['q'][:,7:29]).max()))
        if name=='half':continue
        alt={'main':'noFeedback','lowGrip':'lowOpen','lowGripHalf':'lowOpenHalf'}[name]
        b,_=read(alt)
        # Right hand commands are identical. The left roll servo still reacts to
        # loads transmitted through the body from first handle contact.
        delta=abs(f[:,0]-b['finger_trace'][:,0])
        first_touch=clock(z)[np.flatnonzero(np.any(z['trace'][:,13:16]>0,axis=1))[0]]
        assert np.all(delta[:,:22]==0) and np.all(delta[z['t']<first_touch]==0)
        assert np.array_equal(z['arm_ref'][:,:7],b['arm_ref'][:,:7])
        assert np.max(delta[:,22:])<5e-5
        report[name]['first_left_target_delta_s']=float(z['t'][np.flatnonzero(np.any(delta[:,22:]>0,axis=1))[0]]+pre)
        report[name]['left_target_delta_rad']=float(delta[:,22:].max())
        report[name]['right_target_delta_rad']=float(delta[:,:22].max())
        use=(z['t']>11.56)&(z['t']<=18.27)
        assert abs(b['finger_trace'][use,4,:13]).max()==0 and abs(f[use,4,:13]).max()>.05
        assert np.max(np.abs(z['q'][use,7:29]-b['q'][use,7:29]))>1e-4
        report[name]['matched_reference_control']=alt
    np.savez_compressed(work/'friction.npz',**trials)
    report['trace_sha256']=hashlib.sha256((work/'friction.npz').read_bytes()).hexdigest()
    (work/'response.json').write_text(json.dumps(report,indent=2))
    print(report['main'],report['half'])
if __name__=='__main__':main()


