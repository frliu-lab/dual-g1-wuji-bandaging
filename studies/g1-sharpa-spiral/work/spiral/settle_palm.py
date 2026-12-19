"""Audit direct Sharpa finger vs same-hand palm surface crossings at 500 Hz.

Every stored pose contributes to the broad phase. A hierarchy of padded boxes
filters face pairs, including triangles whose vertices all miss the other mesh.
CGAL decides every remaining pair. Rest-intersecting thumb hinge housings are
kept as installation diagnostics. No other same-hand palm pair is exempted.
The result covers surface intersections at the stored instants. It does not
bound motion between records or detect a wholly enclosed, disjoint shell.
"""
import argparse
import hashlib
import json

import mujoco as mj
import numpy as np
from igl.copyleft import cgal

from scene import build
from nip_release import folder, require

EPS = 1e-10  # Metres, expands bounds only.


def mesh(m, g):
    k = m.geom_dataid[g]
    a, b = m.mesh_vertadr[k], m.mesh_faceadr[k]
    return (m.mesh_vert[a:a+m.mesh_vertnum[k]].astype(float),
            m.mesh_face[b:b+m.mesh_facenum[k]].astype(np.int64))


class Boxes:
    """Balanced triangle BVH. Splitting is independent of the motion."""
    def __init__(self, v, f, selected=None):
        self.v, self.f = v, f
        tri = v[f]
        lo, hi = tri.min(1), tri.max(1)
        c = (lo+hi)/2
        order = np.arange(len(f)) if selected is None else selected
        n = len(order)
        edges = np.array([0, n])
        self.levels = []
        while True:
            start = edges[:-1]
            low = np.minimum.reduceat(lo[order], start)
            high = np.maximum.reduceat(hi[order], start)
            self.levels.append(((low+high)/2, (high-low)/2))
            if len(edges) == n+1:
                break
            group = np.repeat(np.arange(len(start)), np.diff(edges))
            axis = (high-low).argmax(1)
            order = order[np.lexsort((c[order, axis[group]], group))]
            edges = np.unique(np.r_[edges, (edges[:-1]+edges[1:])//2])
        self.order = order
        bounds = np.array([0, n])
        self.child = []
        for _ in range(len(self.levels)-1):
            mid = (bounds[:-1]+bounds[1:])//2
            split = np.unique(np.r_[bounds, mid])
            self.child.append(np.searchsorted(split,bounds))
            bounds = split
        self.max_radius = np.linalg.norm(v, axis=1).max()


def hinge_faces(m, rest, i, j, a, b):
    """Conservative face subsets for a direct hinge and a fixed parent.

    In joint coordinates, every point on the moving triangle has constant
    height and radius for any hinge angle. A true common point must belong
    to both triangles' height and radius intervals. Keep *all* overlapping
    intervals, including touching edges and coplanar patches. Nothing here
    depends on sampling the motion or on triangle orientation.
    """
    body = m.geom_bodyid[i]
    joint = m.body_jntadr[body]
    require(m.body_parentid[body]==m.geom_bodyid[j] and m.body_jntnum[body]==1
            and m.jnt_type[joint]==mj.mjtJoint.mjJNT_HINGE and
            np.array_equal(m.jnt_axis[joint],[0.,0.,1.]), 'unexpected hinge topology')
    frame = rest.xmat[body].reshape(3,3)
    origin = rest.xanchor[joint]

    def intervals(g, shape):
        rel = rest.geom_xmat[g].reshape(3,3).T@frame
        offset = (rest.geom_xpos[g]-origin)@frame
        p = (shape.v@rel+offset)[shape.f]
        xy,z = p[:,:,:2],p[:,:,2]
        # The maximum norm on a triangle occurs at a vertex. The minimum
        # occurs on an edge unless the projected triangle contains zero.
        hi = np.linalg.norm(xy,axis=2).max(1)
        edge = np.roll(xy,-1,axis=1)-xy
        num = -(edge*xy).sum(2)
        den = (edge*edge).sum(2)
        alpha = np.clip(np.divide(num,den,out=np.zeros_like(num),where=den>0),0.,1.)
        lo = np.linalg.norm(xy+alpha[:,:,None]*edge,axis=2).min(1)
        side = xy[:,:,0]*edge[:,:,1]-xy[:,:,1]*edge[:,:,0]
        lo[(side.min(1)>=-1.e-14)|(side.max(1)<=1.e-14)] = 0.
        return np.column_stack((lo,hi,z.min(1),z.max(1)))

    left,right = intervals(i,a),intervals(j,b)
    # Each reduction discards only a face whose intervals miss even the
    # overall envelope of the remaining opposite triangles.
    def disjoint_filter(A,B,idx):
        if not len(B):return idx[:0]
        x0,x1,x2,x3 = A[idx].T
        return idx[(x0<=B[:,1].max()+EPS)&(x1>=B[:,0].min()-EPS)&
                   (x2<=B[:,3].max()+EPS)&(x3>=B[:,2].min()-EPS)]

    ia,ib = np.arange(len(left)),np.arange(len(right))
    for _ in range(3):
        ia=disjoint_filter(left,right[ib],ia)
        ib=disjoint_filter(right,left[ia],ib)
    return ia,ib


def candidate_pairs(a, b, R, t, max_sweep=.00050, *, clearance=0.):
    """Pad motion bounds by an optional surface distance in metres."""
    if not np.isfinite(clearance) or clearance < 0.:
        raise ValueError('Invalid surface search distance')
    distance = np.linalg.norm(np.diff(t,axis=0),axis=1)
    distance += a.max_radius*np.linalg.norm(np.diff(R,axis=0),axis=(1,2))/np.sqrt(2.)
    group = np.floor(np.r_[0., np.cumsum(distance)]/max_sweep)
    first = np.r_[0, np.flatnonzero(np.diff(group))+1]
    last = np.r_[first[1:], len(group)]
    mid = (first+last-1)//2
    owner = np.repeat(np.arange(len(mid)), last-first)
    # Frobenius bound for arbitrary matrices, not just rotations.
    pad = np.linalg.norm(t-t[mid[owner]],axis=1)
    pad += a.max_radius*np.linalg.norm(R-R[mid[owner]],axis=(1,2))
    pad = np.maximum.reduceat(pad, first)+EPS+clearance
    rot, trans = R[mid], t[mid]
    ar = np.abs(rot)
    u = np.arange(len(first))
    i = j = np.zeros_like(u)
    la = lb = 0
    while len(u):
        ac, ah = a.levels[la]
        bc, bh = b.levels[lb]
        # Row vectors in the finger frame, transformed into palm coordinates.
        diff = np.einsum('ni,nij->nj',ac[i],rot[u])+trans[u]-bc[j]
        gap = abs(diff)-bh[j]-np.einsum('ni,nij->nj',ah[i],ar[u])
        mask = (gap.max(1)<=pad[u])
        if la+1==len(a.levels) and lb+1==len(b.levels):
            u,i,j=u[mask],i[mask],j[mask]
            break
        u,i,j=u[mask],i[mask],j[mask]
        # A separating plane in either link frame guarantees separation.
        diff = np.einsum('ni,nji->nj',diff[mask],rot[u])
        gap = abs(diff)-ah[i]-np.einsum('ni,nji->nj',bh[j],ar[u])
        mask = gap.max(1)<=pad[u]
        u,i,j=u[mask],i[mask],j[mask]
        if (lb+1==len(b.levels)) or (la+1<len(a.levels) and la<lb):
            starts = a.child[la]
            have = starts[i+1] > starts[i]+1
            i = np.r_[starts[i], starts[i[have]]+1]
            j, u = np.r_[j,j[have]], np.r_[u,u[have]]
            la += 1
        else:
            starts = b.child[lb]
            have = starts[j+1] > starts[j]+1
            j = np.r_[starts[j], starts[j[have]]+1]
            i, u = np.r_[i,i[have]], np.r_[u,u[have]]
            lb += 1
    if not len(u):
        return
    ia, ib = a.order[i], b.order[j]
    for start in range(0,len(ia),30000):
        s=slice(start,start+30000)
        ar=rot[u[s]]
        at=trans[u[s]]
        x = a.v[a.f[ia[s]]] @ ar + at[:,None,:]
        y = b.v[b.f[ib[s]]]
        ia[s][~overlap(x,y,pad[u[s]])] = -1
    keep=ia>=0
    if not keep.any():return
    ia,ib,u=ia[keep],ib[keep],u[keep]
    # Split the narrow-phase workload by pose batch.
    s = np.argsort(u)
    u = u[s]
    cuts = np.r_[0,np.flatnonzero(np.diff(u))+1,len(s)]
    for p,q in zip(cuts[:-1],cuts[1:]):
        row = s[p:q]
        yield first[u[p]],last[u[p]],ia[row],ib[row]


def overlap(x,y,pad):
    """Necessary condition only. The triangle planes may each separate a pair."""
    keep=np.ones(len(x),bool)
    for a,b in ((x,y),(y,x)):
        n=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0])
        scale=np.linalg.norm(n,axis=1)
        dist=np.einsum('ni,nji->nj',n,b-a[:,:1])
        bound=pad*scale+1e-18
        keep &= (dist.max(1)>= -bound)&(dist.min(1)<=bound)
    return keep


def tests(a,b,R,t,indices,margin=.0005):
    """Dynamic triangle AABBs and planes, then CGAL on the retained triangles."""
    result={}
    for start,end,ia,ib in candidate_pairs(a,b,R,t,margin):
        x=a.v[a.f[ia]]
        y=b.v[b.f[ib]]
        by_lo=y.min(1)
        by_hi=y.max(1)
        # Limit the volume of the temporaries for long stationary intervals.
        for i in range(start,end, max(1, 40000//len(ia))):
            stop=min(i+max(1,40000//len(ia)),end)
            u=np.einsum('nki,tij->tnkj',x,R[i:stop])+t[i:stop,None,None,:]
            maybe=np.all((u.max(2)>=by_lo-EPS)&(u.min(2)<=by_hi+EPS),axis=2)
            step,row=np.nonzero(maybe)
            if len(row)==0:continue
            sel=overlap(u[step,row],y[row],EPS)
            step,row=step[sel],row[sel]
            for p in np.unique(step):
                z=row[step==p]
                k=i+p
                # Avoid constructing a full CGAL tree for unrelated faces.
                I=np.unique(ia[z])
                J=np.unique(ib[z])
                left,fi=np.unique(a.f[I].ravel(),return_inverse=True)
                right,fj=np.unique(b.f[J].ravel(),return_inverse=True)
                hits=cgal.intersect_other(a.v[left]@R[k]+t[k],fi.reshape(-1,3),
                                          b.v[right],fj.reshape(-1,3),True,False)[0]
                if len(hits):
                    result[int(indices[k])]=(len(hits),[int(I[hits[0,0]]),int(J[hits[0,1]])])
    return result


def transforms(m, q, ids):
    """Forward kinematics only, from the archived full-body states."""
    d = mj.MjData(m)
    bodies = m.geom_bodyid[ids]
    rot = np.empty((len(q),len(ids),3,3))
    pos = np.empty((len(q),len(ids),3))
    local_rot = np.empty((len(ids),3,3))
    for j,g in enumerate(ids):
        mj.mju_quat2Mat(local_rot[j].ravel(),m.geom_quat[g])
    for j,row in enumerate(q):
        d.qpos[:] = row
        mj.mj_kinematics(m,d)
        rb = d.xmat[bodies].reshape(-1,3,3)
        pos[j] = d.xpos[bodies]+np.einsum('nij,nj->ni',rb,m.geom_pos[ids])
        rot[j] = rb @ local_rot
    return rot,pos


def pose_reports(m, q, indices, *, focus=False, verbose=False):
    ids = []
    names = {}
    for i in np.flatnonzero((m.geom_group==1)&(m.geom_type==mj.mjtGeom.mjGEOM_MESH)):
        name = m.body(m.geom_bodyid[i]).name
        tags = name.split('_')
        if len(tags)<3 or tags[0] not in ('left','right') or tags[1] not in (
                'thumb','index','middle','ring','pinky','hand'):
            continue
        if 'elastomer' in m.mesh(m.geom_dataid[i]).name:
            name += '_pad'
        names[len(ids)] = name
        ids.append(int(i))
    require(len(set(names.values()))==len(ids)==56, 'Sharpa mesh inventory')
    require(q.shape==(len(indices),m.nq) and len(indices)>0 and np.isfinite(q).all(),'body states')
    palms={name.split('_')[0]:i for i,name in names.items() if '_hand_C_MC' in name}
    require(len(palms)==2,'Sharpa palms')
    shapes={j:Boxes(*mesh(m,ids[j])) for j in palms.values()}
    R,x=transforms(m,np.vstack([m.qpos0,q]),ids)
    rest=mj.MjData(m)
    mj.mj_fwdPosition(m,rest)
    crossings={}
    exempt={}
    counts={}
    bad=set()
    for i,name in names.items():
        if i in shapes or (focus and name!='left_thumb_MC'):
            continue
        j=palms[name.split('_')[0]]
        rot=R[:,i].transpose(0,2,1)@R[:,j]
        delta=np.einsum('ni,nij->nj',x[:,i]-x[:,j],R[:,j])
        body=m.geom_bodyid[ids[i]]
        root=m.body_parentid[body]==m.geom_bodyid[ids[j]]
        a,b=Boxes(*mesh(m,ids[i])),shapes[j]
        if root and name in ('left_thumb_CMC_VL','right_thumb_CMC_VL'):
            pairs=cgal.intersect_other(a.v@rot[0]+delta[0],a.f,b.v,b.f,True,False)[0]
            require(len(pairs)>0,'thumb installation not confirmed at rest')
            exempt[name]=dict(palm=names[j],direct_parent=True,
                              rest_triangle_pairs=len(pairs),rest_sample=pairs[0].tolist())
            continue
        if root and name.endswith('_MCP_VL'):
            ia,ib=hinge_faces(m,rest,ids[i],ids[j],a,b)
            if not len(ia) or not len(ib):
                counts[name]=len(q)
                continue
            a,b=Boxes(a.v,a.f,ia),Boxes(b.v,b.f,ib)
        # A single hinge has only one independent coordinate. Sorting it
        # groups nearby poses, with all rigid transforms retained in full.
        order=np.arange(len(q))
        if root:
            order=np.argsort(q[:,m.jnt_qposadr[m.body_jntadr[body]]])
        rot=rot[1:][order]
        delta=delta[1:][order]
        idx=indices[order]
        # Bound temporary memory per group, without discarding any frames.
        arc=np.linalg.norm(np.diff(delta,axis=0),axis=1)
        arc+=a.max_radius*np.linalg.norm(np.diff(rot,axis=0),axis=(1,2))
        splits=np.r_[0,np.flatnonzero(np.diff(np.floor(np.r_[0.,np.cumsum(arc)]/
                                         (.005 if root else .040))))+1,len(q)]
        rows={}
        for lo,hi in zip(splits[:-1],splits[1:]):
            rows.update(tests(a,b,rot[lo:hi],delta[lo:hi],idx[lo:hi],
                              margin=.00015 if root else .0004))
        counts[name]=len(q)
        if rows:
            keys=sorted(rows)
            bad.update(keys)
            crossings[name]=dict(palm=names[j],frames=len(keys),
                first_s=keys[0]/500,last_s=keys[-1]/500,
                peak_triangle_pairs=max(rows[k][0] for k in keys),
                # Index, number of intersecting triangle pairs, and one face pair.
                samples=[[k,*rows[k]] for k in keys])
        if verbose:
            print(name,len(rows),'crossing samples',flush=True)
    return dict(hz=500,frames=len(q),first_index=int(indices[0]),last_index=int(indices[-1]),
        visual_meshes=len(ids),pairs_per_frame=len(counts),checked_by_mesh=counts,
        frames_intersecting=len(bad),by_mesh=crossings,installation=exempt,
        method='CGAL, both same-hand finger/palm surfaces, all recorded poses',
        clear=(not bad and not focus and len(q)==16001))


def check(name,sha256):
    a=json.loads((folder/(name+'_palm.json')).read_text())
    require(a['name']==name and a['sha256']==sha256 and a['hz']==500 and
            (a['frames'],a['first_index'],a['last_index'])==(16001,0,16000) and
            a['visual_meshes']==56 and a['pairs_per_frame']==52,'palm coverage')
    counts=a['checked_by_mesh']
    expected={f'{side}_{digit}_{part}'
              for side in ('left','right')
              for digit in ('thumb','index','middle','ring','pinky')
              for part in ('MCP_VL','PP','DP','DP_pad',
                           'MC' if digit=='thumb' else 'MP')}
    expected.update(('left_pinky_MC','right_pinky_MC'))
    require(set(counts)==expected and all(n==16001 for n in counts.values()),
            'incomplete finger vs palm check')
    require(set(a['installation'])=={'left_thumb_CMC_VL','right_thumb_CMC_VL'} and
            all(rec['direct_parent'] is True and rec['rest_triangle_pairs']>0 and
                rec['palm']==k.split('_')[0]+'_hand_C_MC'
                for k,rec in a['installation'].items()),'installation evidence')
    require(a['clear'] is True and a['frames_intersecting']==0 and a['by_mesh']=={},
            'CGAL detected finger/palm surface crossing')
    return a


def run(name,*,window=None,focus=False,verbose=False):
    require(name.replace('_','').isalnum(),'invalid case name')
    path=folder/(name+'.npz')
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path,allow_pickle=False) as z:
        np.testing.assert_allclose(z['t'],np.arange(16001)/500-5.6,rtol=0,atol=1e-9)
        q=z['body_q']
    require(len(q)==16001,'incomplete log')
    ix=np.arange(len(q))
    if window is not None:
        ix=ix[(ix/500>=window[0])&(ix/500<=window[1])]
    report=pose_reports(build('bare'),q[ix],ix,focus=focus,verbose=verbose)
    report.update(name=name,sha256=sha)
    require(hashlib.sha256(path.read_bytes()).hexdigest()==sha,'log changed')
    print(name,report['frames_intersecting'],
          {k:(v['frames'],v['first_s'],v['last_s'],v['peak_triangle_pairs'])
           for k,v in report['by_mesh'].items()},flush=True)
    if not focus and window is None:
        (folder/(name+'_palm.json')).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('names',nargs='+')
    ap.add_argument('--window',nargs=2,type=float,help='diagnostic window in seconds, no file')
    ap.add_argument('--focus',action='store_true',help='only left thumb MC, no file')
    ap.add_argument('--verbose',action='store_true')
    args=ap.parse_args()
    failed=False
    for key in args.names:
        result=run(key,window=args.window,focus=args.focus,verbose=args.verbose)
        if result['frames_intersecting']:
            failed=True
        elif not args.focus and args.window is None:
            check(key,result['sha256'])
    if failed:
        raise SystemExit(1)

