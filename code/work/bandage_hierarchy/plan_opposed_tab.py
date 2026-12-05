"""Fit and independently check opposed distal contacts in a measured flexible-plant state."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares


def fit(model,data,start,axis,side,offset,face_plane=False):
    tab=model.geom("free_lead_grip_surface").id
    frame=data.geom_xmat[tab].reshape(3,3).copy()
    center=data.geom_xpos[tab].copy()
    digit_names=("thumb","index_finger")
    groups=[]
    for name in digit_names:
        prefix="g1_b/wuji_right/r_"+name
        group=[]
        for g in range(model.ngeom):
            if model.body(model.geom_bodyid[g]).name not in (prefix+"_distal",prefix+"_tip_sensor_frame"): continue
            if not model.geom_contype[g] or model.geom_type[g]!=mj.mjtGeom.mjGEOM_MESH: continue
            mid=model.geom_dataid[g]
            group.append((g,model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid]+model.mesh_vertnum[mid]]))
        groups.append(group)
    joints=[j for j in range(model.njnt) if model.joint(j).name.startswith(("g1_b/right_shoulder","g1_b/right_elbow",
            "g1_b/right_wrist","g1_b/wuji_right/"))]
    q=model.jnt_qposadr[joints];v=model.jnt_dofadr[joints]
    lo,hi=model.jnt_range[joints].T
    seed=start[q].copy()
    targets=[center+s*(frame[:,axis]*(model.geom_size[tab,axis]+.00005)+frame[:,0]*offset) for s in (side,-side)]
    right={g for g in range(model.ngeom) if model.body(model.geom_bodyid[g]).name.startswith(
           ("g1_b/right_shoulder","g1_b/right_elbow","g1_b/right_wrist","g1_b/wuji_right/"))}
    distal={g for group in groups for g,_ in group}
    active=set()
    def update(x):
        data.qpos[q]=x
        mj.mj_kinematics(model,data);mj.mj_comPos(model,data)
    def point_jac(g,p):
        jp=np.zeros((3,model.nv))
        mj.mj_jac(model,data,jp,None,p,model.geom_bodyid[g])
        return jp[:,v]
    def rows(x,deriv):
        update(x)
        result=[]
        for target,group,sign in zip(targets,groups,(side,-side)):
            nearest=None
            supporting=None
            face_normal=sign*frame[:,axis]
            for g,vertices in group:
                R=data.geom_xmat[g].reshape(3,3)
                local=R.T@(target-data.geom_xpos[g])
                ds=np.sum((vertices-local)**2,axis=1)
                k=np.argmin(ds)
                if nearest is None or ds[k]<nearest[0]: nearest=(ds[k],g,data.geom_xpos[g]+R@vertices[k])
                if face_plane:
                    support=int(np.argmin(vertices@(R.T@face_normal)))
                    point=data.geom_xpos[g]+R@vertices[support]
                    depth=(point-target)@face_normal
                    if supporting is None or depth<supporting[0]: supporting=(depth,g,point)
            _,g,p=nearest
            result.extend(point_jac(g,p) if deriv else p-target)
            if supporting is not None:
                depth,sg,sp=supporting
                # Keep the rest of the fingertip on its assigned side while the selected point
                # approaches the face interior. A near-zero box distance can also occur at an edge.
                if deriv: result.append(4*face_normal@point_jac(sg,sp) if depth<0 else np.zeros(len(q)))
                else: result.append(4*min(0.,depth))
            distances=[]
            for geom,_ in group:
                witness=np.zeros(6)
                gap=mj.mj_geomDistance(model,data,geom,tab,.2,witness)
                distances.append((gap,geom,witness))
            gap,geom,witness=min(distances,key=lambda item:item[0])
            if deriv:
                normal=(witness[:3]-witness[3:])/gap if abs(gap)>1e-10 else np.zeros(3)
                result.append(5*normal@point_jac(geom,witness[:3]))
            else:
                result.append(5*(gap-.0001))
        for a,b in sorted(active):
            pts=np.zeros(6)
            sep=mj.mj_geomDistance(model,data,a,b,.008,pts)
            margin=-.00008 if tab in (a,b) and (a in distal or b in distal) else .0008
            if deriv:
                row=np.zeros(len(q)) if sep>=margin or abs(sep)<1e-10 else 5*((pts[:3]-pts[3:])/sep)@(point_jac(a,pts[:3])-point_jac(b,pts[3:]))
                result.append(row)
            else: result.append(5*min(0.,sep-margin))
        if deriv: return np.vstack((result,.001*np.eye(len(q))))
        return np.r_[result,.001*(x-seed)]
    x=np.clip(seed,lo,hi)
    for _ in range(7):
        x=least_squares(lambda z:rows(z,False),x,jac=lambda z:rows(z,True),bounds=(lo,hi),max_nfev=55).x
        update(x);mj.mj_fwdPosition(model,data)
        pairs={tuple(sorted(c.geom)) for c in data.contact if min(c.geom)>=0 and
               any(g in right for g in c.geom) and c.dist<0}
        if not pairs-active: break
        active.update(pairs)
    undesired=[(float(-1000*c.dist),[model.body(model.geom_bodyid[g]).name for g in c.geom])
               for c in data.contact if min(c.geom)>=0 and any(g in right for g in c.geom) and
               not (tab in c.geom and any(g in distal for g in c.geom)) and c.dist<0]
    contacts=[]
    for sign,group in zip((side,-side),groups):
        best=None
        for g,_ in group:
            pts=np.zeros(6)
            gap=mj.mj_geomDistance(model,data,g,tab,.05,pts)
            if best is None or gap<best[0]: best=(gap,pts.copy(),int(model.geom_bodyid[g]))
        gap,pts,link=best
        local=frame.T@(pts[3:]-center)
        normal=(pts[:3]-pts[3:])/gap if abs(gap)>1.e-9 else np.zeros(3)
        body=data.body(link)
        contacts.append(dict(gap_mm=float(1000*gap),tab_point_mm=(1000*local).tolist(),link=body.name,
                             link_point_m=(body.xmat.reshape(3,3).T@(pts[:3]-body.xpos)).tolist(),
                             facing=float(sign*normal@frame[:,axis]),correct_side=bool(sign*local[axis]>0)))
    good=not undesired and all(-.0001<=c["gap_mm"]*.001<=.0005 and c["correct_side"] and c["facing"]>.65 for c in contacts)
    sweep_peak=None
    routed=None
    if good:
        sweep_peak=0.
        for fraction in np.linspace(0,1,65):
            update(seed+fraction*(x-seed))
            mj.mj_fwdPosition(model,data)
            for contact in data.contact:
                pair=contact.geom
                if min(pair)<0 or not any(g in right for g in pair): continue
                if tab in pair and any(g in distal for g in pair): continue
                sweep_peak=max(sweep_peak,float(-1000*contact.dist))
        # Bend the joint path away from rigid obstacles using signed contact normals.
        # The measured endpoints stay fixed, including collisions already present.
        knots=np.linspace(seed,x,33)
        def violation(z):
            update(z);mj.mj_fwdPosition(model,data)
            return max([0.]+[-float(c.dist)-(.0001 if tab in c.geom and any(g in distal for g in c.geom) else 0.)
                             for c in data.contact if min(c.geom)>=0 and any(g in right for g in c.geom)])
        for _ in range(32):
            old=knots.copy()
            for i in range(1,len(knots)-1):
                update(old[i]);mj.mj_fwdPosition(model,data)
                J=[]; deficits=[]
                for c in data.contact:
                    a,b=c.geom
                    if min(a,b)<0 or not (a in right or b in right): continue
                    allowed=.0001 if tab in (a,b) and (a in distal or b in distal) else 0.
                    if c.dist>=-allowed: continue
                    J.append(c.frame[:3]@(point_jac(b,c.pos)-point_jac(a,c.pos)))
                    deficits.append(.0004-allowed-c.dist)
                delta=.25*(old[i-1]+old[i+1]-2*old[i])
                if J:
                    J=np.asarray(J)
                    delta+=np.linalg.solve(J.T@J+.000015*np.eye(len(q)),J.T@(deficits-J@delta))
                current=max([0.]+[float(e-.0004) for e in deficits])
                for scale in (1.,.4,.1):
                    proposed=np.clip(old[i]+scale*np.clip(delta,-.04,.04),lo,hi)
                    if violation(proposed)<=current+1.e-9:
                        knots[i]=proposed
                        break
        depths=[]
        tab_depths=[]
        for t in np.linspace(0,len(knots)-1,129):
            i=min(int(t),len(knots)-2)
            update(knots[i]+(t-i)*(knots[i+1]-knots[i]));mj.mj_fwdPosition(model,data)
            depths.append(max([0.]+[float(-1000*c.dist) for c in data.contact if min(c.geom)>=0
                         and any(g in right for g in c.geom) and not (tab in c.geom and any(g in distal for g in c.geom))]))
            tab_depths.append(max([0.]+[-1000*float(c.dist) for c in data.contact if tab in c.geom and any(g in distal for g in c.geom)]))
        routed=dict(initial_unwanted_mm=depths[0],peak_unwanted_mm=max(depths),
                    peak_tab_penetration_mm=max(tab_depths),
                    last_colliding_fraction=max((i/128 for i,vv in enumerate(depths) if vv>0),default=None),
                    waypoints=knots.tolist())
        if violation(seed)<=1e-7 and violation(x)<=1e-7:
            rng=np.random.default_rng(1701)
            def extend(tree,target):
                nodes,parents=tree
                nearest=int(np.argmin(np.linalg.norm(np.asarray(nodes)-target,axis=1)))
                diff=target-nodes[nearest]
                candidate=nodes[nearest]+diff*min(1.,.18/max(1e-12,np.linalg.norm(diff)))
                count=max(2,int(np.ceil(max(abs(candidate-nodes[nearest]))/.012)))
                if any(violation(z)>1e-7 for z in np.linspace(nodes[nearest],candidate,count+1)[1:]): return None
                nodes.append(candidate);parents.append(nearest)
                return len(nodes)-1
            def backtrace(tree,i):
                path=[]
                while i>=0:
                    path.append(tree[0][i]);i=tree[1][i]
                return path[::-1]
            trees=[([seed],[-1]),([x],[-1])]
            for it in range(2400):
                a,b=trees[it%2],trees[1-it%2]
                alpha=rng.uniform()
                target=(1-alpha)*seed+alpha*x
                if it%5: target=np.clip(target+rng.normal(0,.23 if it%3 else .48,len(x)),lo,hi)
                ia=extend(a,target)
                if ia is None: continue
                for _ in range(50):
                    ib=extend(b,a[0][ia])
                    if ib is None: break
                    if np.linalg.norm(b[0][ib]-a[0][ia])<1e-8:
                        path=backtrace(a,ia)+backtrace(b,ib)[-2::-1]
                        routed["sampled_path"]=(path if it%2==0 else path[::-1])
                        routed["sampled_path"]=[p.tolist() for p in routed["sampled_path"]]
                        break
                if "sampled_path" in routed: break
    return dict(accepted_rigid_geometry=good,axis=axis,thumb_side=side,tangential_offset_m=offset,contacts=contacts,
                interpolated_approach_peak_unwanted_mm=sweep_peak,
                rerouted_approach=routed,
                worst_unwanted=max(undesired,default=None),joints=[model.joint(j).name for j in joints] if good else [],
                q_reference=x.tolist() if good else [])


def verify_sampled_routes(model,data,recorded,screen,shortcut=False):
    tab=model.geom("free_lead_grip_surface").id
    right={g for g in range(model.ngeom) if model.body(model.geom_bodyid[g]).name.startswith(
        ("g1_b/right_shoulder","g1_b/right_elbow","g1_b/right_wrist","g1_b/wuji_right/"))}
    distal={g for g in right if model.body(model.geom_bodyid[g]).name in {
        "g1_b/wuji_right/r_"+digit+suffix for digit in ("thumb","index_finger")
        for suffix in ("_distal","_tip_sensor_frame")} and model.geom_type[g]==mj.mjtGeom.mjGEOM_MESH}
    for trial in screen["trials"]:
        route=trial.get("rerouted_approach") or {}
        if "sampled_path" not in route: continue
        path=np.asarray(route["sampled_path"])
        q=np.array([model.joint(n).qposadr[0] for n in trial["joints"]])
        if not (np.allclose(path[0],recorded["qpos"][q],atol=1e-8,rtol=0) and
                np.allclose(path[-1],trial["q_reference"],atol=1e-8,rtol=0)):
            raise ValueError("Sampled approach endpoints disagree with the measurement or grasp target")
        data.qpos[:]=recorded["qpos"]
        data.qvel[:]=recorded["qvel"]
        def edge_clear(start,end):
            count=max(4,int(np.ceil(np.max(abs(end-start))/.003)))
            for z in np.linspace(start,end,count+1):
                data.qpos[q]=z
                mj.mj_fwdPosition(model,data)
                for c in data.contact:
                    a,b=c.geom
                    if min(a,b)<0 or not (a in right or b in right): continue
                    allowance=.0001 if tab in (a,b) and (a in distal or b in distal) else 0.
                    if c.dist < -allowance: return False
            return True
        if shortcut:
            kept=[0]
            while kept[-1]<len(path)-1:
                i=kept[-1]
                j=next((j for j in range(len(path)-1,i,-1) if edge_clear(path[i],path[j])),None)
                if j is None: break
                kept.append(j)
            if kept[-1]==len(path)-1: path=path[kept]
        unwanted=tab_depth=0.
        samples=0
        for start,end in zip(path,path[1:]):
            count=max(4,int(np.ceil(np.max(abs(end-start))/.003)))
            for z in np.linspace(start,end,count+1):
                data.qpos[q]=z
                mj.mj_fwdPosition(model,data)
                samples+=1
                for c in data.contact:
                    a,b=c.geom
                    if min(a,b)<0 or not (a in right or b in right): continue
                    depth=max(0.,float(-1000*c.dist))
                    if tab in (a,b) and (a in distal or b in distal): tab_depth=max(tab_depth,depth)
                    else: unwanted=max(unwanted,depth)
        route["sampled_screen"]=dict(configurations=samples,peak_unwanted_mm=unwanted,peak_tab_penetration_mm=tab_depth)
        if unwanted==0 and tab_depth<=.1:
            route.update(waypoints=path.tolist(),peak_unwanted_mm=unwanted,peak_tab_penetration_mm=tab_depth,
                         last_colliding_fraction=None,path_kind="sampled_shortcut" if shortcut else "sampled")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("snapshot",type=Path)
    parser.add_argument("--face-plane",action="store_true")
    parser.add_argument("--verify-sampled",type=Path)
    parser.add_argument("--shortcut",action="store_true")
    parser.add_argument("--offset-mm",type=float,nargs="+",default=[0.,4.,-4.,2.,-2.,6.,-6.])
    args=parser.parse_args()
    model=mj.MjModel.from_binary_path(str(args.snapshot.with_suffix(".mjb")))
    recorded=np.load(args.snapshot.with_suffix(".npz"))
    data=mj.MjData(model)
    if args.verify_sampled:
        screen=json.loads(args.verify_sampled.read_text(encoding="utf8"))
        if abs(screen["sample_s"]-float(recorded["time_s"]))>1.e-8: raise ValueError("Snapshot time mismatch")
        verify_sampled_routes(model,data,recorded,screen,args.shortcut)
        suffix="_shortcut_opposition.json" if args.shortcut else "_rescreened_opposition.json"
        out=args.verify_sampled.with_name(args.verify_sampled.stem.removesuffix("_opposition")+suffix)
        out.write_text(json.dumps(screen,indent=2),encoding="utf8")
        print(out.name)
        raise SystemExit(0)
    trials=[]
    for axis in (1,2):
        for side in (-1,1):
            for offset_mm in args.offset_mm:
                offset=.001*offset_mm
                data.qpos[:]=recorded["qpos"];data.qvel[:]=recorded["qvel"]
                mj.mj_fwdPosition(model,data)
                trials.append(fit(model,data,recorded["qpos"],axis,side,offset,args.face_plane))
    subset="" if args.offset_mm==[0.,4.,-4.,2.,-2.,6.,-6.] else "_offset"+"-".join(f"{offset:g}" for offset in args.offset_mm)
    out=args.snapshot.with_name(args.snapshot.stem+("_faceplane" if args.face_plane else "")+subset+"_opposition.json")
    out.write_text(json.dumps(dict(scope="Fixed-state rigid contact geometry within a flexible scene. Dynamics and approach are tested separately.",
                                  sample_s=float(recorded["time_s"]),trials=trials),indent=2),encoding="utf8")
    print(sum(t["accepted_rigid_geometry"] for t in trials),"/",len(trials))
