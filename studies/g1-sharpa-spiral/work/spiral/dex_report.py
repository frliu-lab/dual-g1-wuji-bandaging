"""Write a compact release record with independent geometric and task outcomes."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
folder=Path(__file__).resolve().parents[2]/'outputs/video_retarget/dex'
def read(key):
    return json.loads((folder/(key+'.json')).read_text())
def series(name):
    a=read(name+'_hands')
    web=read(name+'_web')
    assert a['sha256']==web['sha256']
    w=np.array(web['penetration_mm'])
    signed_gap=a['minimum_mm']['cloth_visual']
    assert len(w)==800 and abs(w.max()-max(0.,-(signed_gap or 0.)))<1.e-5
    hand=a['hand']
    def span(u):
        return dict(positive=int(np.sum(u>0)),above_1mm=int(np.sum(u>1.)),mean_mm=float(u.mean()),max_mm=float(u.max()))
    r=dict(key=name,sha256=a['sha256'],motion=a['motion'],gaps_mm=a['minimum_mm'],
        interdigit=hand['interdigit'],between_hands=hand['opposite'],
        finger_palm_mm=hand['finger_palm']['peak_mm'],finger_palm_above_1mm=hand['finger_palm']['frames_over_1mm'],
        hardware_interface_mm=hand['root_hinge']['peak_mm'],cloth=span(w),
        phases={label:span(w[i:j]) for label,i,j in [('pickup',0,140),('winding',140,340),('hold_cut',340,516),('return_press',516,800)]})
    if name!='original':
        v=read(name+'_audit')
        assert a['sha256']==v['sha256']==hashlib.sha256((folder/(name+'.npz')).read_bytes()).hexdigest()
        r.update(wbc_pass=v['pass'],wbc={k:v[k] for k in ('dt','gates','min_overlap_ms','max_loaded_axial_deviation_mm','roll_error_mm',
                         'min_turns','min_bonds_after_press','release_s','tension_range_N','checked_steps','rigid_pairs')})
        r['complete']=bool(v['pass'] and a['hand_clear'] and hand['finger_palm']['peak_mm']==0 and w.max()==0)
    return r
def compare(keys):
    report={name:series(name) for name in ['original',*keys]}
    x,y=keys
    a,b=(np.load(folder/(k+'.npz')) for k in keys)
    assert a['shape']==b['shape']
    for name,state in [(x,a),(y,b)]:
        cfg=read(name+'_audit')['config']
        assert state['density']==cfg['density'] and state['shape']==cfg['shape']
        assert state['checked_steps']==round(32.12/float(state['dt']))+1
    assert a['dt']==.0005 and b['dt']==.00025
    for k in ['mu','brake','toolmu','density','padding','guard','mass','toolmass']: assert a[k]==b[k]
    report['max_roll_difference_mm']=float(1.e3*np.max(np.linalg.norm(a['x']-b['x'],axis=1)))
    def ends(z):
        tool=z['tool']
        a=tool[:,12:13]
        mat=tool[:,3:12].reshape(-1,3,3)
        return np.stack([tool[:,:3],tool[:,:3]+.17*mat[:,:,1],tool[:,:3]+.17*(np.sin(a)*mat[:,:,0]+np.cos(a)*mat[:,:,1])],1)
    report['max_tool_difference_mm']=float(np.linalg.norm(ends(a)-ends(b),axis=-1).max()*1000)
    report['paired_wbc_pass']=bool(all(report[n]['wbc_pass'] for n in keys) and report['max_roll_difference_mm']<.5 and report['max_tool_difference_mm']<.5)
    report['complete']=report['paired_wbc_pass'] and all(report[n]['complete'] for n in keys)
    export_robot(a)
    with np.load(folder/'robot_25Hz.npz') as u:
        assert len(u['t'])==800 and np.array_equal(u['q'],a['q'][:-1:20].astype('f'))
        assert np.array_equal(u['web'],a['web'][:-1:4,:80])
        assert np.isfinite(u['body_q']).all()
    report['video']=read('video_checks')
    for item in report['video'].values():
        assert item['sha256']==hashlib.sha256((folder/item['file']).read_bytes()).hexdigest()
    assert read('video_source')['sha256']==report[x]['sha256']
    assert read('video_source')['original']==report['original']['sha256']
    (folder/'summary.json').write_text(json.dumps(report,indent=2))
    for key in ['original',*keys]:print(key,report[key]['cloth'],report[key].get('wbc_pass'))
    print('complete',report['complete'],'roll delta',report['max_roll_difference_mm'])
def export_robot(a,dest=folder):
    fields='t q body_q fn sense x axis tool logkey paid'.split()
    subset={k:a[k][:16000:20].astype('f') for k in fields}
    subset.update(rows=a['rows'][:3200:4],web=a['web'][:3200:4,:80],floor_z=a['floor_z'],dynamics=a['dynamics'][:16000:20].astype('f'))
    assert subset['rows'].max()<80
    np.savez_compressed(dest/'robot_25Hz.npz',**subset)
if __name__=='__main__':
    if '--export' in sys.argv:
        key=sys.argv[1]
        dest=folder/(key+'_comparison') if '--tag' in sys.argv else folder
        dest.mkdir(exist_ok=True)
        export_robot(np.load(folder/(key+'.npz')),dest)
    else:compare(sys.argv[1:])
