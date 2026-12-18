"""Inspect every stored cloth sample against the left thumb triangles.
Narrow-phase tests use CGAL intersection predicates, not a finite cloth grid.
Reject by local axis-aligned bounding boxes only before testing triangles.
"""
from pathlib import Path
import argparse
import json,sys,hashlib
import numpy as np
from igl.copyleft import cgal
from feed_sim import m,d,mj,work
from hand_tool import parts,cells

def audit(path,token='left_thumb'):
    with np.load(path) as f:
        web,body,rows,blade=[f[k] for k in ['web','body_q','rows','logkey']]
    side=token.split('_')[0]
    names,cache=parts(m,side)
    ids=[g for g in names if g in cache and m.geom(g).name.startswith(token)]
    assert ids and len(body)==5*(len(web)-1)+1
    local_bounds={i:(cache[i][0][cache[i][1]].min(1),cache[i][0][cache[i][1]].max(1))
        for i in ids}
    events={m.geom(g).name:[] for g in ids}
    narrow=0
    for k,w in enumerate(web):
        d.qpos[:]=body[5*k]
        mj.mj_fwdPosition(m,d)
        F,_=cells(int(rows[k]),int(blade[5*k,2]))
        V=w[:1+rows[k]].reshape(-1,3).astype(float)
        # Rigidly transformed mesh bounds and the web's bounding box
        # avoid most per-link queries while keeping every possible crossing.
        P=d.geom_xpos[ids]
        radii=m.geom_rbound[ids,None]
        candidates=np.all((P+radii>=V.min(0)-1e-7)&(P-radii<=V.max(0)+1e-7),axis=1)
        for j in np.flatnonzero(candidates):
            i=ids[j]
            p=d.geom_xpos[i];Q=d.geom_xmat[i].reshape(3,3)
            v,f,_,lo,hi=cache[i]
            X=(V-p)@Q
            if np.any((X.max(0)<lo)|(X.min(0)>hi)): continue
            # Discard triangles lying strictly outside any separating slab.
            outside=np.hstack((X<lo,X>hi))
            use=~np.all(outside[F],axis=1).any(1)
            if not np.any(use):continue
            ff=F[use].astype(np.int64)
            xl,xh=X[ff].min((0,1)),X[ff].max((0,1))
            low,high=local_bounds[i]
            keep=np.all((high>=xl)&(low<=xh),axis=1)
            if not np.any(keep):continue
            narrow+=1
            pairs=cgal.intersect_other(v,f[keep],X,ff,True,True)[0]
            if len(pairs):
                events[m.geom(i).name].append(k)
    steps=sorted(set(sum(events.values(),[])))
    result=dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),hz=100,samples=len(web),
        left_thumb_only=token=='left_thumb',narrow_phase_calls=narrow,intersecting_samples=len(steps),
        first_s=steps[0]/100 if steps else None,last_s=steps[-1]/100 if steps else None,
        crossings_by_link=events,clear=len(steps)==0)
    dest=work/(path.stem+'_'+token+'.json')
    dest.write_text(json.dumps(result,indent=2))
    print(path.stem,token,len(steps),steps[:5],steps[-5:],flush=True)
    return result
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('keys',nargs='+')
    ap.add_argument('--both',action='store_true')
    args=ap.parse_args()
    for key in args.keys:
        for group in (('left','right') if args.both else ('left_thumb',)):
            audit(work/(key+'.npz'),group)

