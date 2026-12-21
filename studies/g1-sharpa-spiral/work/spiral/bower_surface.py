"""Minimum distance from the left thumb metacarpal to its own palm at solver rate."""
import hashlib
import json
import sys
import numpy as np
from nip_release import folder, require
from scene import build
from reserve_gap import GEOMS, Boxes, mesh, transforms, scan


def native_record(name):
    path = folder/(name+'.npz')
    with np.load(path) as z:
        hz = round(1./float(z['dt']))
        require(hz in (2000,4000),'unexpected solver rate')
        cmc = z['cmc_history']
        require(cmc.shape==(32*hz+1,2) and np.isfinite(cmc).all(),'incomplete thumb trace')
        np.testing.assert_array_equal(cmc[::hz//500],z['body_q'][:,29:31])
        np.testing.assert_array_equal(cmc[::hz//500],z['q'][:,36:38])
        np.testing.assert_array_equal(cmc[round(11.68*hz):round(12.72*hz)],z['fourth_left'][:,:2])
    return cmc,hz


def run(name):
    raw = folder/(name+'.npz')
    digest = hashlib.sha256(raw.read_bytes()).hexdigest()
    ref = json.loads((folder/(name+'_reservegap.json')).read_text())
    require(ref['sha256']==digest and ref['clear'],'incompatible surface reference')
    cmc,hz = native_record(name)
    m = build('bare')
    ids = [m.geom(g).id for g in GEOMS]
    # These are the only moving degrees of freedom between the two meshes.
    # Work in a stationary hand frame and check against all world-frame poses.
    thumb,palm = m.geom_bodyid[ids]
    hinge = m.body_parentid[thumb]
    require(m.body_parentid[hinge]==palm and m.body_jntnum[thumb]==m.body_jntnum[hinge]==1
            and list(m.jnt_qposadr[m.body_jntadr[[hinge,thumb]]])==[29,30],'unexpected CMC chain')
    a,b = (Boxes(*mesh(m,g)) for g in ids)
    q = np.tile(m.qpos0,(len(cmc),1))
    q[:,29:31] = cmc
    rot,x = transforms(m,q,ids)
    R = rot[:,0].transpose(0,2,1)@rot[:,1]
    t = np.einsum('ni,nij->nj',x[:,0]-x[:,1],rot[:,1])
    radius = ref['min_mm']*.001 + 1.e-7
    v,faces,crossings,_ = scan(a,b,R,t,radius)
    k = int(v.argmin())
    require(v[k]<radius and not crossings and v[k]>0 and faces[k].min()>=0,'native clearance')
    np.testing.assert_allclose(v[::hz//500].min()*1000,ref['min_mm'],atol=1.e-8,rtol=0.)
    result = dict(name=name,sha256=digest,cmc_sha256=hashlib.sha256(cmc.tobytes()).hexdigest(),
                  hz=hz,frames=len(cmc),geoms=GEOMS,frame=k,time_s=k/hz,min_mm=float(v[k]*1000),
                  faces=faces[k].tolist(),common_mm=ref['min_mm'],frames_intersecting=0,
                  exact=int((v<radius).sum()),bounded=int((v>=radius).sum()),
                  bound_mm=radius*1000,clear=True)
    require(hashlib.sha256(raw.read_bytes()).hexdigest()==digest,'changed input')
    (folder/(name+'_cmc.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(name,result['frames'],'states',result['min_mm'],'mm at',k/hz,'s')


if __name__=='__main__':
    for arg in sys.argv[1:]:
        run(arg)
