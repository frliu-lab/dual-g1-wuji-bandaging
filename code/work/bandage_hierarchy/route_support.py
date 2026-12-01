"""Route a passive handle strut outside the registered convex Wuji collision meshes."""
import heapq
from itertools import product

import mujoco
import numpy as np
from scipy.spatial import ConvexHull


def hand_hulls(model,state,origin,rotation):
    hulls=[]
    for g in range(model.ngeom):
        if not model.geom_contype[g] or model.geom_type[g]!=mujoco.mjtGeom.mjGEOM_MESH: continue
        if not model.body(model.geom_bodyid[g]).name.startswith("g1_b/wuji_left/"): continue
        mesh=model.geom_dataid[g]
        vertices=model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh]+model.mesh_vertnum[mesh]]
        local=(vertices@state.geom_xmat[g].reshape(3,3).T+state.geom_xpos[g]-origin)@rotation
        eq=np.unique(np.round(ConvexHull(local).equations,9),axis=0)
        hulls.append((local.min(axis=0),local.max(axis=0),eq))
    return hulls


def clearance(points,hulls):
    # Outside a convex solid the maximum signed plane distance is a lower bound.
    result=np.full(len(points),.012)
    for lo,hi,planes in hulls:
        idx=np.flatnonzero(np.all(points>=lo-.012,axis=1)&np.all(points<=hi+.012,axis=1))
        for first in range(0,len(idx),512):
            block=idx[first:first+512]
            dist=np.max(points[block]@planes[:,:3].T+planes[:,3],axis=1)
            result[block]=np.minimum(result[block],dist)
    return result


def samples(a,b):
    return np.linspace(a,b,1+max(1,int(np.ceil(np.linalg.norm(b-a)/.0007))))


def route(hulls,local,near,side,radius,arc):
    best=None
    for offset in np.deg2rad(np.arange(-90,91,10)):
        angle=np.linspace(-np.deg2rad(arc)/2,np.deg2rad(arc)/2,11)+offset
        ring=local+radius*(np.cos(angle)[:,None]*near+np.sin(angle)[:,None]*side)
        clear=clearance(np.vstack([samples(a,b) for a,b in zip(ring,ring[1:])]),hulls).min()
        key=(min(clear,.003),-abs(offset))
        if best is None or key>best[0]: best=(key,ring,clear)
    _,ring,ring_clear=best
    shaft=np.c_[np.zeros((19,2)),np.linspace(.029,.101,19)]
    all_pts=np.vstack([shaft,ring])
    step=.0035
    lo=all_pts.min(axis=0)-.022
    axes=[np.arange(a,b+.022+step,step) for a,b in zip(lo,all_pts.max(axis=0))]
    shape=tuple(map(len,axes))
    grid=np.stack(np.meshgrid(*axes,indexing="ij"),axis=-1).reshape(-1,3)
    free=(clearance(grid,hulls)>.0034).reshape(shape)
    def cell(p):
        return tuple(np.rint((p-lo)/step).astype(int))
    def xyz(k):
        return lo+step*np.asarray(k)
    starts={cell(p):p for p in shaft if free[cell(p)] and clearance(samples(p,xyz(cell(p))),hulls).min()>.002}
    goals={cell(p):p for p in ring if free[cell(p)] and clearance(samples(p,xyz(cell(p))),hulls).min()>.002}
    if not starts or not goals: raise ValueError("No clear attachment at shaft or support arc")
    goal_pts=np.array(list(goals))
    def heuristic(k):
        return float(np.linalg.norm(goal_pts-k,axis=1).min())
    queue=[(heuristic(k),0.,k) for k in starts]
    heapq.heapify(queue)
    cost={k:0. for k in starts}
    parent={}
    moves=[(d,float(np.linalg.norm(d))) for d in product((-1,0,1),repeat=3) if any(d)]
    while queue:
        _,length,k=heapq.heappop(queue)
        if length>cost[k]: continue
        if k in goals: break
        for delta,dist in moves:
            n=(k[0]+delta[0],k[1]+delta[1],k[2]+delta[2])
            if any(v<0 or v>=m for v,m in zip(n,shape)) or not free[n]: continue
            v=length+dist
            if v>=cost.get(n,np.inf): continue
            cost[n],parent[n]=v,k
            heapq.heappush(queue,(v+heuristic(n),v,n))
    else:
        raise ValueError("No clear shaft-to-support route")
    path=[goals[k],xyz(k)]
    while k in parent:
        k=parent[k]
        path.append(xyz(k))
    path.append(starts[k])
    path.reverse()
    simplified=[path[0]]
    i=0
    while i<len(path)-1:
        for j in range(len(path)-1,i,-1):
            if clearance(samples(path[i],path[j]),hulls).min()>.002: break
        else:
            raise ValueError("Support strut failed continuous clearance check")
        simplified.append(path[j])
        i=j
    bridge=list(zip(simplified,simplified[1:]))
    bridge_clear=clearance(np.vstack([samples(a,b) for a,b in bridge]),hulls).min()
    return ring,bridge,dict(arc_centerline_clearance_mm=1000*ring_clear,strut_centerline_clearance_mm=1000*bridge_clear,
                            strut_nodes_spool_m=np.asarray(simplified).tolist())
