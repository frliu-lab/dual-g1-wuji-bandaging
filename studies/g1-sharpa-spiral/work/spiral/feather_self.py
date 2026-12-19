"""500 Hz inter-digit, hand-to-hand and non-root palm surface checks.

A block stores the native hand_self audit, including diagnostics for the
articulated root hinges. Times and frame numbers in that audit are relative
to the block start. Samples have no overlap or interpolation.
"""
import os, sys, json, hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import numpy as np
from nip_release import folder, require

def check(name,sha):
    report=json.loads((folder/(name+'_self.json')).read_text())
    require(report['sha256']==sha and report['hz']==500 and report['name']==name,'finger log')
    last=0
    for block in report['blocks']:
        a=block['mesh']
        require(block['start']==last and a['frames']>0 and a['visual_meshes']==56 and
                a['stride_500hz']==1 and a['pairs_per_frame']>0 and
                all(a[k]['frames_intersecting']==0 for k in ('interdigit','opposite')) and
                a['finger_palm']['peak_mm']==0.,'finger collision or missing samples')
        last+=a['frames']
    require(last==16001,'incomplete finger audit')
    return {k:min(b['mesh'][k]['min_hull_mm'] for b in report['blocks'])
            for k in ('interdigit','opposite')}

def inspect(path,interval):
    import hand_self
    start,end=interval
    with np.load(path) as z:
        q=z['body_q'][start:end]
        require(z['body_q'].shape[0]==16001,'incomplete state')
        np.testing.assert_allclose(z['t'],np.arange(16001)/500-5.6,atol=1e-9,rtol=0)
        a=hand_self.audit({'body_q':q},stride=1,include_endpoint=True)
    return dict(start=start,mesh=a)

def run(name,jobs=3):
    path=folder/(name+'.npz')
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    jobs=max(1,min(8,int(jobs)))
    # Place boundaries exactly on 25 Hz frames.
    pos=[20*(800*i//jobs) for i in range(jobs)]+[16001]
    chunks=list(zip(pos,pos[1:]))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        blocks=list(pool.map(partial(inspect,path),chunks))
    require(hashlib.sha256(path.read_bytes()).hexdigest()==sha,'log changed during audit')
    report=dict(name=name,hz=500,sha256=sha,blocks=blocks)
    (folder/(name+'_self.json')).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(name,check(name,sha))

if __name__=='__main__':
    for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[var]='1'
    for name in sys.argv[1:]:
        # Discard a rejected run as soon as a previous surface veto is available.
        for other in {name,name.removesuffix('Half')}:
            hub=folder/(other+'_hub.json')
            if hub.is_file():
                require(json.loads(hub.read_text())['full']['over_0p01mm']==0,'prior reel crossings')
            for suffix in ('left','right','dense'):
                path=folder/(other+'_'+suffix+'.json')
                if path.is_file():
                    require(json.loads(path.read_text())['clear'],'prior hand crossings')
        run(name)

