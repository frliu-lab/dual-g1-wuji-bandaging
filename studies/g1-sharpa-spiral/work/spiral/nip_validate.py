"""Validate full coupled log and separately audit visible triangle intrusions.
Run on the uncompressed timeline. A replay or partial run is not admissible.
"""
from pathlib import Path
import sys,json,hashlib,inspect
import numpy as np
from nip_sim import work, simulate, m,d,mj
from wbc_check import metrics
from dex_audit import check
from dex_report import export_robot
import hand_tool
from nip_surface import material_mesh

def scan(z,fast=False):
    samples=range(135,375,2) if fast else range(800)
    grid=6 if fast else 10
    groups={}
    deepest=np.zeros(800)
    for k in samples:
        j=20*k
        if j>=len(z['q']): break
        d.qpos[:]=z['body_q'][j]
        mj.mj_fwdPosition(m,d)
        surface=material_mesh(z,j//5)
        for side in ('right','left'):
            for name,b,tag,p,n,g in hand_tool.closest(m,d,z['web'][j//5],z['rows'][j//5],z['logkey'][j,2],side,grid=grid,surface=surface):
                v=-g*1000.
                if v>0:
                    a=groups.setdefault(name,np.zeros(800))
                    a[k]=max(v,a[k])
                    deepest[k]=max(deepest[k],v)
    ranges={}
    for name,arr in groups.items():
        ranges[name]=dict(positive=int((arr>0).sum()),above_1mm=int((arr>1).sum()),max_mm=float(arr.max()),worst_s=float(arr.argmax()/25.))
    print('surface',np.sum(deepest>0),np.sum(deepest>1),np.round(deepest.sum(),2),
        ' '.join(f"{k[:-7]}={v['max_mm']:.3f}@{v['worst_s']}" for k,v in sorted(ranges.items(),key=lambda p:-p[1]['max_mm'])[:10]),flush=True)
    return dict(penetration_mm=deepest.tolist(),links=ranges)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def write(key,r):
    (work/(key+'.json')).write_text(json.dumps(r,indent=2,allow_nan=False))
def read(key):
    return json.loads((work/(key+'.json')).read_text())
def standard(path):
    # Subframe nodes are read and checked independently by axis_mesh.
    with np.load(path) as data:
        return {k:data[k] for k in data if k not in ('fine_nodes','fine_rows')}

def validate(key,task=True,hands=True,visual=True):
    path=work/(key+'.npz')
    z=standard(path)
    assert len(z['t'])==16001 and int(z['checked_steps'])==round(32.12/float(z['dt']))+1
    signature=digest(path)
    if task:
        report=metrics(z)
        cfg={p:z[p].item() for p in inspect.signature(simulate).parameters if p in z and z[p].ndim==0}
        from winding_support import TransferSupport
        cfg.update({k:z[k].item() for k in TransferSupport.names if k in z})
        fs=z['force_stats']
        assert np.all(np.isfinite(fs)) and len(fs)==round(7.96/z['dt'])
        report.update(config=cfg,sha256=signature,
            peak_vector_N=float(fs[:,2].max()),peak_vector_s=float(fs[fs[:,2].argmax(),0]),
            tension_p99_N=float(np.quantile(fs[:,1],.99)))
        write(key+'_audit',report)
        print(key,'failed',[k for k,v in report['gates'].items() if not v],
          'overlap',report['min_overlap_ms'],'retention',report['min_bonds_after_press'],
          'vector',round(report['peak_vector_N'],4),flush=True)
    if visual:
        write(key+'_web',dict(sha256=signature,**scan(z)))
    del z
    if hands:
        r=check(path)
        write(key+'_hands',r)
        print(key,'minima',r['minimum_mm'],'finger palm',r['hand']['finger_palm']['peak_mm'],flush=True)

def compare(keys):
    from dex_report import series
    import dex_report
    dex_report.folder=work
    x,y=keys
    paths=[work/(k+'.npz') for k in keys]
    a,b=[standard(p) for p in paths]
    assert float(a['dt'])==.0005 and float(b['dt'])==.00025
    reports=[read(k+'_audit') for k in keys]
    configs=[{k:v for k,v in r['config'].items() if k!='dt'} for r in reports]
    assert configs[0]==configs[1]
    result={k:series(k) for k in keys}
    for k,r in zip(keys,reports):
        result[k].update(peak_vector_N=r['peak_vector_N'],tension_p99_N=r['tension_p99_N'],links=read(k+'_web')['links'])
    def dist(X,Y):
        return float(np.linalg.norm(X-Y,axis=-1).max()*1000)
    def ends(z):
        tool=z['tool']
        angle=tool[:,12:13]
        mat=tool[:,3:12].reshape(-1,3,3)
        return np.stack([tool[:,:3],tool[:,:3]+.17*mat[:,:,1],tool[:,:3]+.17*(np.sin(angle)*mat[:,:,0]+np.cos(angle)*mat[:,:,1])],1)
    result['max_roll_difference_mm']=dist(a['x'],b['x'])
    result['max_tool_difference_mm']=dist(ends(a),ends(b))
    result['paired_wbc_pass']=all(result[k]['wbc_pass'] for k in keys) and max(result['max_roll_difference_mm'],result['max_tool_difference_mm'])<.5
    result['complete']=result['paired_wbc_pass'] and all(result[n]['complete'] for n in keys)
    export_robot(a,dest=work)
    p=work/'robot_25Hz.npz'
    with np.load(p) as src:
        tmp=dict(src)
    np.savez_compressed(p,**tmp,refine=a['refine'],unilateral=a['unilateral'])
    with np.load(work/'robot_25Hz.npz') as archive:
        assert np.array_equal(archive['q'],a['q'][:-1:20].astype('f'))
        assert np.array_equal(archive['web'],a['web'][:-1:4,:80])
    print('paired',result['paired_wbc_pass'],'complete',result['complete'],result['max_roll_difference_mm'],result['max_tool_difference_mm'])
    return result
if __name__=='__main__':
    if sys.argv[1]=='pair':
        from nip_pair import run
        assert sys.argv[3]==sys.argv[2]+'Half'
        run(sys.argv[2])
    elif sys.argv[1]=='quick':
        for key in sys.argv[2:]:
            print(key,end=' ')
            scan(dict(np.load(work/(key+'.npz'))),True)
    else:
        modes=sys.argv[2:] or ['task','hands','web']
        validate(sys.argv[1],'task' in modes,'hands' in modes,'web' in modes)

