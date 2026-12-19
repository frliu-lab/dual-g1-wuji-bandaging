"""Triangle-vs-roll diagnostic on the *actual* deployed cloth midsurface.

Checks complete saved 100 Hz states (not the intervals between them).
Outside a finite cylinder's axial slab a triangle cannot penetrate it.
Depth is radial encroachment inside the slab, not translation distance.
The detached dressing and roll remnant are audited separately after the cut.
"""
from pathlib import Path
import sys
import json
import numpy as np
from feed_cylinder import radius

RADIUS=.027
HALF_LENGTH=.059
FIRST_ROLL_NODE=56*11   # Row 55 is the final dressing row after blade passage.
FIELDS=('web','x','axis','rows','logkey','unilateral','refine')


def _candidate_faces(local,F):
    # Only reject a face if all of its vertices violate the same supporting
    # half-space. This retains long triangles with every vertex outside.
    x,y,z=local.T
    r,h=RADIUS+1e-10,HALF_LENGTH+1e-10
    mask=((x>r).astype(np.uint8) | ((x< -r).astype(np.uint8)<<1)
          | ((y>r).astype(np.uint8)<<2) | ((y< -r).astype(np.uint8)<<3)
          | ((z>h).astype(np.uint8)<<4) | ((z< -h).astype(np.uint8)<<5))
    a,b,c=F.T
    return np.flatnonzero((mask[a]&mask[b]&mask[c])==0)


def measure(z):
    """Use a decoded dict, with logkey[:, 2] giving severed blade nodes.

    pre_cut includes partial cuts. during_cut is its subset of open but
    still connected meshes. The winding interval is inclusive on both ends.
    """
    from nip_surface import surface
    n=len(z['web'])
    centers=np.asarray(z['x'][::5],float)
    axis=np.asarray(z['axis'][::5],float)
    opened=np.asarray(z['logkey'][::5,2],float)
    if not n or centers.shape!=(n,3) or axis.shape!=(n,3) or opened.shape!=(n,):
        raise ValueError('Need aligned 100 Hz web and 500 Hz roll/cut traces')
    if not np.isfinite(centers).all() or not np.allclose(np.linalg.norm(axis,axis=1),1.,rtol=0.,atol=1e-6):
        raise ValueError('Invalid cylinder coordinates')
    if not np.isfinite(opened).all() or np.any(opened<0) or np.any(np.diff(opened)<0):
        raise ValueError('Invalid cut progress')
    a=axis / np.linalg.norm(axis,axis=1,keepdims=True)
    u=np.cross(a,np.eye(3)[np.argmin(abs(a),axis=1)])
    u/=np.linalg.norm(u,axis=1,keepdims=True)
    basis=np.stack((u,np.cross(a,u),a),axis=-1)
    # Category 0: uncut surface, or the wound part once separated.
    # Category 1: residual roll-side tail after full separation.
    peak=np.zeros(n*2)
    worst=np.full(n*2,-1,np.int64)
    count=np.zeros(n*2,np.int64)
    exact=np.zeros(n*2,np.int64)
    batches=[]
    size=0
    def flush():
        if not batches:return
        tris,ids,slots=map(np.concatenate,zip(*batches))
        rho=radius(tris,h=HALF_LENGTH)
        if np.isnan(rho).any():
            raise ValueError('NaN triangle distance')
        depth=np.maximum(0.,RADIUS-rho)*1e3
        np.maximum.at(peak,slots,depth)
        on=(depth>0)&(depth==peak[slots])
        worst[slots[on]]=ids[on]
        batches.clear()
    for k in range(n):
        V,F=surface(z,k)
        V=np.asarray(V,dtype=float)
        F=np.asarray(F)
        if (V.ndim!=2 or V.shape[1]!=3 or not np.isfinite(V).all()
           or F.ndim!=2 or F.shape[1]!=3 or not np.issubdtype(F.dtype,np.integer)
           or (len(F) and (F.min()<0 or F.max()>=len(V)))):
            raise ValueError(f'Invalid surface at 100 Hz frame {k}')
        if not len(F):
            if z['rows'][k]>0:raise ValueError(f'No surface at frame {k}')
            continue
        local=(V-centers[k])@basis[k]
        ids=_candidate_faces(local,F)
        if opened[k]>=10:
            # New fine vertices are only added on the roll side of a full cut.
            dressing=(F<FIRST_ROLL_NODE)
            wound=dressing.all(axis=1)
            if np.any(wound!=dressing.any(axis=1)):
                raise ValueError(f'Mesh crosses fully open seam at frame {k}')
            count[2*k]=np.count_nonzero(wound)
            count[2*k+1]=len(F)-count[2*k]
            slots=2*k+(~wound[ids]).astype(np.int64)
            exact[2*k]=np.count_nonzero(wound[ids])
        else:
            count[2*k]=len(F)
            slots=np.full(len(ids),2*k,np.int64)
            exact[2*k]=len(ids)
        exact[2*k+1]=len(ids)-exact[2*k]
        if len(ids):
            batches.append((local[F[ids]],ids,slots))
            size+=len(ids)
        if size>=16384:
            flush()
            size=0
    flush()
    def summary(frames,side=None):
        slots=(2*frames[:,None]+np.arange(2)).ravel() if side is None else (2*frames+side)
        mm=peak[slots]
        per_frame=mm.reshape(-1,2).max(1) if side is None else mm
        worst_slot=slots[int(mm.argmax())] if np.any(mm>0) else None
        return dict(samples=int(len(frames)),hz=100,triangles=int(count[slots].sum()),
            narrow_phase=int(exact[slots].sum()),max_mm=float(mm.max(initial=0.)),
            elapsed_s=float((worst_slot//2)/100) if worst_slot is not None else None,
            face=int(worst[worst_slot]) if worst_slot is not None else None,
            over_1mm=int(np.count_nonzero(per_frame>1.)),
            over_0p01mm=int(np.count_nonzero(per_frame>.01)),
            over_0p001mm=int(np.count_nonzero(per_frame>.001)),
            positive_frames=int(np.count_nonzero(per_frame>0.)))
    k=np.arange(n)
    uncut=k[opened<10]
    split=k[opened>=10]
    return dict(radius_mm=RADIUS*1000,half_length_mm=HALF_LENGTH*1000,
        refinement=int(z.get("refine",3)),web_dtype=str(z["web"].dtype),
        hz=100,first_fully_cut_s=float(split[0]/100) if len(split) else None,
        winding=summary(k[(k>=560)&(k<=1355)]),pre_cut=summary(uncut),
        during_cut=summary(k[(opened>0)&(opened<10)]),
        post_cut_roll=summary(split,1),post_cut_wrap=summary(split,0),full=summary(k))


if __name__=='__main__':
    root=Path(__file__).resolve().parents[2]/'outputs/video_retarget/feed'
    for key in sys.argv[1:]:
        with np.load(root/(key+'.npz')) as f:
            z={k:f[k] for k in FIELDS if k in f}
        print(key,json.dumps(measure(z),indent=2,allow_nan=False))

