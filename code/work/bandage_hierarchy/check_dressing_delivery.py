"""Release the dressing to gravity and drive a screened A-arm delivery trajectory."""
import copy
from collections import deque
import json
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from wound_surface import upper_skin_point,skin_in_pad


def pickup_seed(directory,model,data,include_elbow=False):
    manifest=json.loads((directory/"joint_dressing_pickup_sustained_one_second_demo_manifest.json").read_text())
    pilot=Path(manifest["source_pilot"])
    source=mujoco.MjModel.from_xml_path(str(directory/"joint_spool_grasp_static_z0p78_axisx_root0p55_rooty0p1_rootyawm30p0_spoolz0p702_handle_variant.xml"))
    saved=np.load(directory/(pilot.stem+"_final_state.npz"))
    prior=mujoco.MjData(source)
    prior.qpos[:]=saved["qpos"]
    prior.qvel[:]=saved["qvel"]
    for j in range(model.njnt):
        name=model.joint(j).name
        if not (name.startswith("g1_a/") or name=="dressing_pad_free" or (include_elbow and name=="training_elbow_hinge")): continue
        data.joint(name).qpos[:]=prior.joint(name).qpos
        data.joint(name).qvel[:]=prior.joint(name).qvel
    mujoco.mj_forward(model,data)
    mujoco.mj_forward(source,prior)
    error=max(np.linalg.norm(data.body(name).xpos-prior.body(name).xpos) for name in
              ("dressing_pad","g1_a/wuji_right/r_wrist","g1_a/wuji_left/l_wrist"))
    if error>1.e-5: raise ValueError(f"Pickup checkpoint registration error {error} m")
    return json.loads((directory/pilot).read_text())["trace"][-1]["digit_joint_error_rad"]


def restore_carrier(directory,model,data):
    manifest=json.loads((directory/"joint_handle_pickup_20mm_joint_pass_manifest.json").read_text())
    stem=Path(manifest["source_report"]).stem
    ref=mujoco.MjModel.from_xml_path(str(directory/"joint_spool_grasp_static_z0p78_axisx_root0p55_rooty0p1_rootyawm30p0_spoolz0p702_handle_variant.xml"))
    saved=np.load(directory/(stem+"_final_state.npz"))
    original=mujoco.MjData(ref)
    original.qpos[:]=saved["qpos"]
    original.qvel[:]=saved["qvel"]
    mujoco.mj_forward(ref,original)
    for j in range(model.njnt):
        n=model.joint(j).name
        if n.startswith("g1_b/") or n=="bandage_spool_free":
            data.joint(n).qpos[:]=original.joint(n).qpos
            data.joint(n).qvel[:]=original.joint(n).qvel
    mujoco.mj_forward(model,data)
    names=("bandage_handle_prototype","bandage_roll")
    errors={n:float(1000*np.linalg.norm(data.geom(n).xpos-original.geom(n).xpos)) for n in names}
    if max(errors.values())>.1: raise ValueError(f"Carrier checkpoint geometry mismatch: {errors}")
    commands={ref.joint(j).name:float(saved["reference_qpos"][ref.jnt_qposadr[j]]) for j in range(ref.njnt)
              if ref.joint(j).name.startswith(("g1_b/wuji_left/","g1_b/left_shoulder","g1_b/left_elbow","g1_b/left_wrist"))}
    return dict(source=stem,registration_mm=errors,qualified_pickup_lift_mm=1000*manifest["spool_lift_m"],carrier_reference=commands)


def apply_grip(data,trial):
    data.joint("dressing_pad_free").qpos[:3]+=np.array(trial["initial_object_shift_mm"])*.001
    if trial.get("grasp_fit"):
        data.joint("dressing_pad_free").qpos[3:]=trial["initial_object_quat"]
        for name,angle in trial["initial_hand_q_rad"].items():
            data.joint(name).qpos[:]=angle
            data.joint(name).qvel[:]=0.


def seat_supporting_palm(m,d,thumb_cradle=0,underside=False,palm_under=False):
    """Fit the supporting palm and two finger pads to the mannequin before the episode."""
    from scipy.optimize import least_squares
    arm=m.geom("manikin_forearm").id
    wrist="g1_a/wuji_left/l_wrist"
    joints=[j for j in range(m.njnt) if m.joint(j).name.startswith(("g1_a/left_shoulder","g1_a/left_elbow","g1_a/left_wrist",
            "g1_a/wuji_left/l_middle_finger_","g1_a/wuji_left/l_ring_finger_"))]
    if thumb_cradle: joints.extend(j for j in range(m.njnt) if m.joint(j).name.startswith("g1_a/wuji_left/l_thumb_"))
    q=m.jnt_qposadr[joints]
    v=m.jnt_dofadr[joints]
    start=d.qpos[q].copy()
    surfaces=[g for g in range(m.ngeom) if m.geom_contype[g] and m.body(m.geom_bodyid[g]).name.startswith("g1_a/wuji_left/")]
    moving=set(surfaces)|{g for g in range(m.ngeom) if m.geom_contype[g] and m.body(m.geom_bodyid[g]).name.startswith(
                          ("g1_a/left_shoulder","g1_a/left_elbow","g1_a/left_wrist"))}
    groups=[[g for g in surfaces if m.body(m.geom_bodyid[g]).name==name] for name in
            (wrist,"g1_a/wuji_left/l_middle_finger_distal","g1_a/wuji_left/l_ring_finger_distal")]
    chosen={min(group,key=lambda g:mujoco.mj_geomDistance(m,d,g,arm,.12,None)) for group in groups}
    thumb=m.body("g1_a/wuji_left/l_thumb_distal").id
    frame=d.geom_xmat[arm].reshape(3,3).copy()
    center=d.geom_xpos[arm].copy()
    ring=m.body("g1_a/wuji_left/l_ring_finger_distal").id
    if underside:
        down=np.array([0.,0.,-1.])
        down-=frame[:,2]*(frame[:,2]@down)
        down/=np.linalg.norm(down)
        side_vec=d.xpos[ring]-center
        side_vec-=frame[:,2]*(frame[:,2]@side_vec)+down*(down@side_vec)
        side_vec/=max(1.e-8,np.linalg.norm(side_vec))
        radial_goal=(.65*down+.76*side_vec)*(m.geom_size[arm,0]+.006)
        if palm_under:
            palm_geom=min(groups[0],key=lambda g:mujoco.mj_geomDistance(m,d,g,arm,.12,None))
            witness=np.zeros(6)
            mujoco.mj_geomDistance(m,d,palm_geom,arm,.12,witness)
            palm_seed=d.body(wrist)
            support_patch=palm_seed.xmat.reshape(3,3).T@(witness[:3]-palm_seed.xpos)
            axis=frame[:,2]
            axial=axis*((witness[3:]-center)@axis)
            initial_radial=witness[3:]-center-axial
            initial_radial/=np.linalg.norm(initial_radial)
            desired=.80*down+.60*side_vec
            angle=np.arctan2(axis@np.cross(initial_radial,desired),initial_radial@desired)
            palm_orientation=Rotation.from_rotvec(angle*axis).as_matrix()@palm_seed.xmat.reshape(3,3)
            palm_contact_goal=center+axial+(m.geom_size[arm,0]+.00015)*desired
    if thumb_cradle:
        candidates=[g for g in surfaces if m.geom_bodyid[g]==thumb]
        chosen.add(min(candidates,key=lambda g:mujoco.mj_geomDistance(m,d,g,arm,.2,None)))
        thumb_start=frame.T@(d.xpos[thumb]-center)
        ring_start=frame.T@(d.xpos[ring]-center)
        theta=np.arctan2(ring_start[1],ring_start[0])
        side=np.sign(ring_start[0]*thumb_start[1]-ring_start[1]*thumb_start[0]) or 1.
        theta+=side*np.deg2rad(float(thumb_cradle))
        thumb_xy=(m.geom_size[arm,0]+.007)*np.array([np.cos(theta),np.sin(theta)])
    avoid=set()
    def rows(x,jacobian):
        d.qpos[q]=x
        mujoco.mj_kinematics(m,d)
        mujoco.mj_comPos(m,d)
        result=[]
        for g in surfaces:
            points=np.zeros(6)
            gap=mujoco.mj_geomDistance(m,d,g,arm,.12,points)
            target_gap=(.00020 if g in chosen else .00045) if underside else -.00015
            active=g in chosen or gap<target_gap
            weight=5. if (thumb_cradle or underside) and g not in chosen else 1.
            if not jacobian: result.append(weight*(gap-target_gap) if active else 0.)
            elif not active or abs(gap)<1e-9 or gap>=.12: result.append(np.zeros(len(q)))
            else:
                jac=np.zeros((3,m.nv))
                mujoco.mj_jac(m,d,jac,None,points[:3],m.geom_bodyid[g])
                result.append(weight*((points[:3]-points[3:])/gap)@jac[:,v])
        for a,b in sorted(avoid):
            points=np.zeros(6)
            gap=mujoco.mj_geomDistance(m,d,a,b,.01,points)
            if not jacobian: result.append(4.*min(0.,gap-.0005))
            elif gap>=.0005 or abs(gap)<1e-9: result.append(np.zeros(len(q)))
            else:
                ja=np.zeros((3,m.nv)); jb=np.zeros_like(ja)
                mujoco.mj_jac(m,d,ja,None,points[:3],m.geom_bodyid[a])
                mujoco.mj_jac(m,d,jb,None,points[3:],m.geom_bodyid[b])
                result.append(4.*((points[:3]-points[3:])/gap)@(ja[:,v]-jb[:,v]))
        if palm_under:
            body=d.body(wrist)
            point=body.xpos+body.xmat.reshape(3,3)@support_patch
            if jacobian:
                jp=np.zeros((3,m.nv)); jr=np.zeros_like(jp)
                mujoco.mj_jac(m,d,jp,jr,point,body.id)
                result.extend(jp[:,v]); result.extend(.035*jr[:,v])
            else:
                result.extend(point-palm_contact_goal)
                result.extend(.035*Rotation.from_matrix(body.xmat.reshape(3,3)@palm_orientation.T).as_rotvec())
        elif underside:
            if jacobian:
                ring_jac=np.zeros((3,m.nv))
                mujoco.mj_jacBody(m,d,ring_jac,None,ring)
                result.extend(frame.T[:2]@ring_jac[:,v])
            else:
                result.extend(frame.T[:2]@(d.xpos[ring]-center-radial_goal))
        if thumb_cradle:
            locations=[(frame.T@(d.xpos[b]-center))[:2] for b in (thumb,ring)]
            polar=[np.arctan2(xy[1],xy[0]) for xy in locations]
            angular_error=polar[0]-polar[1]-side*np.deg2rad(float(thumb_cradle))
            if jacobian:
                jac=np.zeros((3,m.nv))
                mujoco.mj_jacBody(m,d,jac,None,thumb)
                result.extend(.35*frame.T[:2]@jac[:,v])
                deriv=np.zeros(len(q))
                for b,xy,sign in zip((thumb,ring),locations,(1.,-1.)):
                    mujoco.mj_jacBody(m,d,jac,None,b)
                    deriv+=sign*(np.array([-xy[1],xy[0]])@frame.T[:2]@jac[:,v])/(xy@xy)
                result.append(.025*deriv)
            else:
                result.extend(.35*((frame.T@(d.xpos[thumb]-center))[:2]-thumb_xy))
                result.append(.025*np.arctan2(np.sin(angular_error),np.cos(angular_error)))
        if jacobian: return np.vstack((result,.002*np.eye(len(q))))
        return np.r_[result,.002*(x-start)]
    lo,hi=m.jnt_range[joints].T
    x=start
    for _ in range(8):
        span=1.15 if thumb_cradle or underside else .5
        fit=least_squares(lambda x:rows(x,False),x,jac=lambda x:rows(x,True),
                          bounds=(np.minimum(start,np.maximum(lo,start-span)),np.maximum(start,np.minimum(hi,start+span))),max_nfev=120)
        x=fit.x
        d.qpos[q]=x
        mujoco.mj_forward(m,d)
        collisions={tuple(sorted(c.geom)) for c in d.contact if min(c.geom)>=0 and
                    (arm not in c.geom or not any(g in surfaces for g in c.geom)) and
                    any(g in moving for g in c.geom) and c.dist<0}
        if not collisions-avoid: break
        avoid.update(collisions)
    d.qvel[v]=0.
    mujoco.mj_forward(m,d)
    gaps=[1000*mujoco.mj_geomDistance(m,d,g,arm,.12,None) for g in sorted(chosen)]
    intrusion=max((max(0.,-1000*c.dist) for c in d.contact if min(c.geom)>=0 and any(g in surfaces for g in c.geom)),default=0.)
    thumb_vec=(frame.T@(d.xpos[thumb]-center))[:2]
    ring_vec=(frame.T@(d.xpos[ring]-center))[:2]
    arc=np.rad2deg(np.arccos(np.clip(thumb_vec@ring_vec/(np.linalg.norm(thumb_vec)*np.linalg.norm(ring_vec)),-1.,1.)))
    underneath=float((d.xpos[ring]-center)@down) if underside else None
    return dict(accepted=bool(max(gaps)<2. and intrusion<.6 and not collisions and (not thumb_cradle or arc>70) and (not underside or underneath>.012)),
                ring_below_axis_mm=1000*underneath if underside else None,
                contact_gap_mm=gaps,worst_hand_overlap_mm=intrusion,thumb_to_ring_angle_deg=float(arc),
                unwanted_collision_pairs=[[m.body(m.geom_bodyid[g]).name for g in pair] for pair in sorted(collisions)])


def configure_flat_grip(model,data,bank,hang_angle=0.):
    if bank.get("prototype_handle_full_size_mm")!=[16,36,80] or bank.get("gravity_aligned_to_reel_axis"):
        raise ValueError("Need a nominal-gravity, dimension-matched flat carrier")
    row=next(r for r in bank["reel"] if r["controller"]=="rollout fit" and r["passed"])
    joint=data.joint("bandage_spool_free")
    joint.qpos[:3]+=.001*np.array(row["initial_object_shift_mm"])
    joint.qpos[3:]=row["initial_object_quat"]
    joint.qvel[:]=0.
    for name,angle in row["initial_hand_q_rad"].items():
        data.joint(name).qpos[:]=angle
        data.joint(name).qvel[:]=0.
    mujoco.mj_forward(model,data)
    bodies={model.body(n).id for n in ("bandage_spool","payout_drum")}
    def external_depth():
        worst=0.
        for c in data.contact:
            if min(c.geom)<0: continue
            a,b=model.geom_bodyid[c.geom]
            if (a in bodies)==(b in bodies): continue
            other=b if a in bodies else a
            if not model.body(other).name.startswith("g1_b/wuji_left/"): worst=max(worst,-c.dist)
        return worst
    def contact_detail(c):
        return dict(depth_mm=-1000*c.dist,bodies=[model.body(model.geom_bodyid[g]).name for g in c.geom],
                    geoms=[model.geom(g).name for g in c.geom])
    wrist=model.body("g1_b/wuji_left/l_wrist").id
    joints=[j for j in range(model.njnt) if model.joint(j).name.startswith(("g1_b/left_shoulder","g1_b/left_elbow","g1_b/left_wrist"))]
    q,v=model.jnt_qposadr[joints],model.jnt_dofadr[joints]
    if hang_angle:
        original_reel=joint.qpos.copy()
        palm=data.xpos[wrist].copy()
        palm_R=data.xmat[wrist].reshape(3,3).copy()
        grip=data.geom("bandage_handle_prototype").xpos.copy()
        arm=data.subtree_com[model.body("bandage_spool").id]-grip
        arm/=np.linalg.norm(arm)
        down=np.array([0.,0.,-1.])
        axis=np.cross(arm,down)
        angle=min(np.deg2rad(hang_angle),np.arccos(np.clip(arm@down,-1.,1.)))
        turn=Rotation.from_rotvec(axis/max(np.linalg.norm(axis),1.e-8)*angle)
        target_R=turn.as_matrix()@palm_R
        for _ in range(80):
            jp,jr=np.zeros((3,model.nv)),np.zeros((3,model.nv))
            mujoco.mj_jacBody(model,data,jp,jr,wrist)
            err=np.r_[palm+np.array([0.,0.,.04])-data.xpos[wrist],.13*Rotation.from_matrix(target_R@data.xmat[wrist].reshape(3,3).T).as_rotvec()]
            jac=np.vstack((jp[:,v],.13*jr[:,v]))
            dq=jac.T@np.linalg.solve(jac@jac.T+.00002*np.eye(6),err)
            data.qpos[q]=np.clip(data.qpos[q]+np.clip(dq,-.08,.08),*model.jnt_range[joints].T)
            mujoco.mj_forward(model,data)
        actual=data.xmat[wrist].reshape(3,3)@palm_R.T
        joint.qpos[:3]=data.xpos[wrist]+actual@(original_reel[:3]-palm)
        joint.qpos[3:]=np.roll((Rotation.from_matrix(actual)*Rotation.from_quat(np.roll(original_reel[3:],-1))).as_quat(),1)
        data.qvel[v]=0.
        mujoco.mj_forward(model,data)
    start=data.xpos[wrist].copy()
    orientation=data.xquat[wrist].copy()
    for _ in range(60):
        if external_depth()<.0005: break
        jp,jr=np.zeros((3,model.nv)),np.zeros((3,model.nv))
        mujoco.mj_jacBody(model,data,jp,jr,wrist)
        rot=np.empty(3)
        mujoco.mju_subQuat(rot,orientation,data.xquat[wrist])
        amount=min(.003,external_depth()+.001)
        goal=np.r_[0.,0.,amount,data.xmat[wrist].reshape(3,3)@rot*.1]
        jac=np.vstack((jp[:,v],.1*jr[:,v]))
        delta=jac.T@np.linalg.solve(jac@jac.T+1.e-6*np.eye(6),goal)
        prev=data.xpos[wrist].copy()
        data.qpos[q]=np.clip(data.qpos[q]+delta,*model.jnt_range[joints].T)
        mujoco.mj_forward(model,data)
        joint.qpos[:3]+=data.xpos[wrist]-prev
        mujoco.mj_forward(model,data)
    if external_depth()>.0005: raise ValueError("Flat carrier starts in collision with its surroundings")
    contacts=sorted((contact_detail(c) for c in data.contact if min(c.geom)>=0 and c.dist<0 and
                     (bodies.intersection(model.geom_bodyid[c.geom]) or
                      any(model.body(model.geom_bodyid[g]).name.startswith("g1_b/wuji_left/") for g in c.geom))),
                    key=lambda c:-c["depth_mm"])[:6]
    return dict(command=row["fitted_reference"],initial_contacts=contacts,initial_wrist_shift_mm=(1000*(data.xpos[wrist]-start)).tolist(),
                initial_external_overlap_mm=1000*external_depth())


def add_spindle_seats(scene,m,d,height_mm,clearance_mm):
    """Add open contact ridges around the two pinching pads on the flat prototype."""
    handle=m.geom("bandage_handle_prototype").id
    base=m.geom_bodyid[handle]
    rot=d.geom_xmat[handle].reshape(3,3)
    size=m.geom_size[handle]
    parent=scene.find(".//body[@name='bandage_spool']")
    height=.001*height_mm
    for digit in ("thumb","index_finger"):
        points=[]
        for g in range(m.ngeom):
            body=m.body(m.geom_bodyid[g]).name
            if not (body.startswith("g1_b/wuji_left/l_"+digit+"_") and m.geom_contype[g] and m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH): continue
            mesh=m.geom_dataid[g]
            vertices=m.mesh_vert[m.mesh_vertadr[mesh]:m.mesh_vertadr[mesh]+m.mesh_vertnum[mesh]]
            local=(d.geom_xpos[g]+vertices@d.geom_xmat[g].reshape(3,3).T-d.geom_xpos[handle])@rot
            points.extend(local[(np.abs(local[:,0])<size[0]+height+.001)&(np.abs(local[:,1])<size[1]+.004)&(np.abs(local[:,2])<size[2]+.004)])
        if not points: raise ValueError("No contacting mesh near "+digit)
        points=np.asarray(points)
        sign=np.sign(np.median(points[:,0]))
        for axis in (1,2):
            other=3-axis
            for side in (-1,1):
                center=np.mean(points,axis=0)
                center[0]=sign*(size[0]+height/2)
                center[axis]=side*(np.max(side*points[:,axis])+.001+.001*clearance_mm)
                if abs(center[axis])>size[axis]: continue
                center[other]=np.clip(center[other],-.7*size[other],.7*size[other])
                half=np.full(3,.001)
                half[0]=height/2
                half[other]=min(.009,size[other]-abs(center[other]))
                pos=m.geom_pos[handle]+d.xmat[base].reshape(3,3).T@rot@center
                ET.SubElement(parent,"geom",name=f"seat_{digit}_{axis}_{side}",type="box",size=" ".join(map(str,half)),pos=" ".join(map(str,pos)),quat=" ".join(map(str,m.geom_quat[handle])),mass=".0004",friction=" ".join(map(str,m.geom_friction[handle])),contype=str(m.geom_contype[handle]),conaffinity=str(m.geom_conaffinity[handle]))


def fit_open_palm_stops(scene,model,state,clearance_mm,load_bearing=False):
    from scipy.spatial import ConvexHull
    handle=model.geom("bandage_handle_prototype").id
    origin=state.geom_xpos[handle]
    frame=state.geom_xmat[handle].reshape(3,3)
    size=model.geom_size[handle]
    observed_axis=np.array([.684,-.535,.495])
    radius=.0025
    meshes=[]
    candidates=[]
    for g in range(model.ngeom):
        link=model.body(model.geom_bodyid[g]).name
        if not (link.startswith("g1_b/wuji_left/") and model.geom_contype[g] and model.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH): continue
        mesh=model.geom_dataid[g]
        vertices=model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh]+model.mesh_vertnum[mesh]]
        points=(vertices@state.geom_xmat[g].reshape(3,3).T+state.geom_xpos[g]-origin)@frame
        hull=ConvexHull(points)
        meshes.append((hull.equations,points.min(axis=0),points.max(axis=0)))
        if not link.endswith(("/l_wrist","/l_middle_finger_proximal")): continue
        for tri,plane in zip(hull.simplices,hull.equations):
            face=points[tri].mean(axis=0)
            normal=plane[:3]
            start=np.clip(face,-size,size)
            if (start-face)@normal<.012: continue
            end=face+(radius+clearance_mm*.001)*normal
            length=np.linalg.norm(end-start)
            if not .012<length<.08: continue
            lever=float(np.cross(face,-normal)@observed_axis)
            candidates.append((lever,start,end,link,length,float(frame[2]@normal)))
    chosen=[]
    for direction in ((1,-1,0) if load_bearing else (1,-1)):
        for lever,start,end,link,length,up in sorted(candidates,key=lambda c:direction*c[0] if direction else c[5],reverse=True):
            if direction and direction*lever<.006: break
            if not direction and up<.65: break
            if any(np.linalg.norm(end-old[2])<.014 for old in chosen): continue
            line=np.linspace(start,end,1+int(np.ceil(length/.001)))
            if any(np.any(np.max(line@eq[:,:3].T+eq[:,3],axis=1)<radius+.00025)
                   for eq,lo,hi in meshes if np.all(line.max(axis=0)+radius+.001>=lo) and np.all(line.min(axis=0)-radius-.001<=hi)): continue
            chosen.append((lever,start,end,link,length,up))
            break
    body=model.geom_bodyid[handle]
    parent=scene.find(".//body[@name='bandage_spool']")
    report=[]
    for i,(lever,start,end,link,length,up) in enumerate(chosen):
        pts=(np.array([start,end])@frame.T+origin-state.xpos[body])@state.xmat[body].reshape(3,3)
        mass=1100*np.pi*radius**2*(length+4*radius/3)
        ET.SubElement(parent,"geom",name=f"seat_palm_stop_{i}",type="capsule",fromto=" ".join(map(str,pts.flat)),
                      size=str(radius),mass=str(mass),friction="1 .003 .0001")
        report.append(dict(link=link,lever_mm=1000*lever,mass_g=1000*mass,handle_endpoints_mm=(1000*np.array([start,end])).tolist()))
        if load_bearing: report[-1]["upward_normal_component"]=up
    return report


def run(root,source,seed,plan,checkpoint_errors=None,use_wbc=False,tactile=False,grip_trial=None):
    scene=copy.deepcopy(root)
    if grip_trial and grip_trial.get("palm_stop_gap_mm"):
        stops=fit_open_palm_stops(scene,source,seed,grip_trial["palm_stop_gap_mm"],grip_trial.get("bearing_stop"))
        grip_trial["palm_stop_geometry"]=stops
        if not stops: return dict(scope="No clear palm stop fits this handle",conditional_grip_initialization=grip_trial,trials=[])
        if grip_trial.get("bearing_stop") and len(stops)<3:
            return dict(scope="No separate load-bearing palm stop clears the hand",conditional_grip_initialization=grip_trial,trials=[])
    if grip_trial and grip_trial.get("tube_wall_mm"):
        drum=scene.find(".//body[@name='payout_drum']")
        radius,half_length=source.geom("bandage_core").size[:2]
        inner=radius-.001*grip_trial["tube_wall_mm"]
        tube_mass=1100*np.pi*(radius**2-inner**2)*(2*half_length)
        # Hollow polymer cylinder plus two 2.5 gram end discs at the tube ends.
        cap_mass=.005
        axial=.5*(tube_mass*(radius**2+inner**2)+cap_mass*radius**2)
        transverse=tube_mass*(3*(radius**2+inner**2)+4*half_length**2)/12+cap_mass*(radius**2/4+half_length**2)
        inertial=drum.find("inertial")
        if inertial is not None: drum.remove(inertial)
        ET.SubElement(drum,"inertial",pos="0 0 0",mass=str(tube_mass+cap_mass),diaginertia=f"{transverse} {transverse} {axial}")
        grip_trial["prototype_drum_mass_kg"]=float(tube_mass+cap_mass)
    if grip_trial and grip_trial.get("drum_flanges"):
        drum=scene.find(".//body[@name='payout_drum']")
        radius=.033
        hole=.018
        thickness=.0016
        z=.014
        flange_mass=1100*np.pi*(radius**2-hole**2)*thickness
        for sign in (-1,1):
            ET.SubElement(drum,"geom",name=f"bandage_flange_{sign}",type="cylinder",
                          size=f"{radius} {thickness/2}",pos=f"0 0 {sign*z}",mass=str(flange_mass),
                          friction=".35 .001 .0001",rgba=".5 .7 .8 1")
        inertial=drum.find("inertial")
        if inertial is not None:
            inertia=np.fromstring(inertial.get("diaginertia"),sep=" ")
            lateral=flange_mass*((radius**2+hole**2)/4+thickness**2/12+z**2)
            inertia+=np.array([2*lateral,2*lateral,flange_mass*(radius**2+hole**2)])
            inertial.set("diaginertia"," ".join(map(str,inertia)))
            inertial.set("mass",str(float(inertial.get("mass"))+2*flange_mass))
            grip_trial["prototype_drum_mass_kg"]=float(inertial.get("mass"))
    if grip_trial and grip_trial.get("contour_mm"):
        parent=scene.find(".//body[@name='bandage_spool']")
        handle=source.geom("bandage_handle_prototype").id
        geom_basis=seed.geom_xmat[handle].reshape(3,3)
        body=source.geom_bodyid[handle]
        meshes=[g for g in range(source.ngeom) if source.geom_contype[g] and source.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH
                and source.body(source.geom_bodyid[g]).name.startswith("g1_b/wuji_left/")]
        count=0
        for side in (-1,1):
            direction=geom_basis[:,0]*side
            for y in np.arange(-.0151,.0152,.005):
                for z in np.arange(-.035,.0351,.005):
                    origin=seed.geom_xpos[handle]+geom_basis@np.array([0.,y,z])
                    distances=[]
                    for u,v0 in ((0,0),(.0015,0),(-.0015,0),(0,.0015),(0,-.0015)):
                        ray=origin+geom_basis[:,1]*u+geom_basis[:,2]*v0
                        hits=[mujoco.mj_rayMesh(source,seed,g,ray,direction) for g in meshes]
                        distances.extend(h for h in hits if h>=0)
                    if not distances: continue
                    depth=min(distances)-source.geom_size[handle,0]-.00065
                    if not .0004<depth<.011: continue
                    depth=min(depth,.001*grip_trial["contour_mm"])
                    world=origin+direction*(source.geom_size[handle,0]+depth/2)
                    pos=seed.xmat[body].reshape(3,3).T@(world-seed.xpos[body])
                    ET.SubElement(parent,"geom",name=f"grip_contour_{count}",type="box",
                                  size=f"{depth/2} .0015 .0015",pos=" ".join(map(str,pos)),
                                  quat=" ".join(map(str,source.geom_quat[handle])),mass=str(depth*.003**2*1100))
                    count+=1
        grip_trial["contour_tiles"]=count
    if grip_trial and (grip_trial.get("palm_rest") or grip_trial.get("middle_rest")):
        handle=source.geom("bandage_handle_prototype").id
        base=source.geom_bodyid[handle]
        support_link="l_middle_finger_proximal" if grip_trial.get("middle_rest") else "l_wrist"
        palm=source.body("g1_b/wuji_left/"+support_link).id
        candidates=[]
        for g in range(source.ngeom):
            if source.geom_bodyid[g]!=palm or not source.geom_contype[g]: continue
            line=np.zeros(6)
            gap=mujoco.mj_geomDistance(source,seed,handle,g,.15,line)
            if .008<gap<.08: candidates.append((gap,line.copy()))
        if not candidates:
            grip_trial["stage_result"]=dict(accepted=False,reason="No reachable collision surface on "+support_link)
            return dict(scope="Carrier support geometry screen",conditional_grip_initialization=grip_trial,trials=[])
        gap,line=min(candidates,key=lambda pair:pair[0])
        direction=(line[3:]-line[:3])/gap
        radius=.003
        def local(pos): return seed.xmat[base].reshape(3,3).T@(pos-seed.xpos[base])
        ends=np.r_[local(line[:3]),local(line[3:]-(radius+.0008)*direction)]
        ET.SubElement(scene.find(".//body[@name='bandage_spool']"),"geom",name="spindle_palm_rest",type="capsule",
                      fromto=" ".join(map(str,ends)),size=str(radius),mass=".0015",friction="1 .005 .0001")
    if grip_trial and grip_trial.get("balance_fraction"):
        geom=source.geom("bandage_handle_prototype").id
        body=source.geom_bodyid[geom]
        center=seed.geom_xpos[geom]
        direction=center-seed.subtree_com[body]
        # Counterweight entirely beyond the open end of the handle.
        offset=.065*direction/np.linalg.norm(direction)
        pos=seed.xmat[body].reshape(3,3).T@(center+offset-seed.xpos[body])
        mass=source.body_subtreemass[body]*np.linalg.norm(direction)/.065*grip_trial["balance_fraction"]
        radius=(3*mass/(4*np.pi*7800.))**(1./3.)
        ET.SubElement(scene.find(".//body[@name='bandage_spool']"),"geom",name="spindle_balance_cap",
                      type="sphere",size=str(radius),pos=" ".join(map(str,pos)),mass=str(mass))
        grip_trial["counterweight_mass_kg"]=float(mass)
    if grip_trial and grip_trial.get("finger_seats_mm"):
        add_spindle_seats(scene,source,seed,grip_trial["finger_seats_mm"],grip_trial.get("seat_clearance_mm",.5))
    if grip_trial and grip_trial.get("torsion_radius_mm"):
        for geom in scene.find(".//body[@name='bandage_spool']").findall("geom"):
            if geom.get("name","").startswith(("bandage_handle_prototype","seat_")):
                geom.set("condim","4")
                geom.set("priority","1")
                friction=source.geom("bandage_handle_prototype").friction.copy()
                friction[1]=grip_trial["torsion_radius_mm"]*.001
                geom.set("friction"," ".join(map(str,friction)))
    if grip_trial and grip_trial.get("handle_impedance"):
        for geom in scene.find(".//body[@name='bandage_spool']").findall("geom"):
            if geom.get("name","").startswith(("bandage_handle_prototype","seat_")):
                geom.set("priority","1")
                val=grip_trial["handle_impedance"]
                geom.set("solimp",f"{val} {val} .001 .5 2")
    world=scene.find("worldbody")
    for flex in list(world.findall("flexcomp")): world.remove(flex)
    size=scene.find("size")
    if size is not None:
        for key in ("njmax","nconmax","nstack"): size.attrib.pop(key,None)
        size.set("memory","32M")
    eq=scene.find("equality")
    if eq is not None:
        for link in list(eq):
            if not (link.get("joint1","").startswith(("g1_a/","g1_b/")) or
                    link.get("tendon1","").startswith(("g1_a/","g1_b/"))): eq.remove(link)
    if grip_trial and (grip_trial.get("quarter_step") or grip_trial.get("half_step")):
        scene.find("option").set("timestep","0.00025" if grip_trial.get("quarter_step") else "0.0005")
    if grip_trial and grip_trial.get("implicit_dynamics"):
        scene.find("option").set("integrator","implicit")
    m=mujoco.MjModel.from_xml_string(ET.tostring(scene,encoding="unicode"))
    if grip_trial and grip_trial.get("friction_iterations"):
        m.opt.noslip_iterations=grip_trial["friction_iterations"]
    d=mujoco.MjData(m)
    for j in range(m.njnt):
        name=m.joint(j).name
        other=mujoco.mj_name2id(source,mujoco.mjtObj.mjOBJ_JOINT,name)
        if other>=0:
            d.joint(name).qpos[:]=seed.joint(name).qpos
            d.joint(name).qvel[:]=seed.joint(name).qvel
    if grip_trial:
        apply_grip(d,grip_trial)
        calibrated=grip_trial.get("calibrated_grasp")
        if calibrated:
            mujoco.mj_forward(m,d)
            palm=d.body("g1_b/wuji_left/l_wrist")
            basis=palm.xmat.reshape(3,3)
            joint=d.joint("bandage_spool_free")
            fraction=grip_trial.get("calibration_fraction",1.)
            joint.qpos[:3]+=fraction*(palm.xpos+basis@np.array(calibrated["local_center_m"])-joint.qpos[:3])
            old=Rotation.from_quat(np.roll(joint.qpos[3:],-1))
            goal=Rotation.from_matrix(basis@np.array(calibrated["local_rotation"]))
            joint.qpos[3:]=np.roll((Rotation.from_rotvec(fraction*(goal*old.inv()).as_rotvec())*old).as_quat(),1)
            for name,val in calibrated["fingers_rad"].items():
                d.joint(name).qpos[0]+=fraction*(val-d.joint(name).qpos[0])
                d.joint(name).qvel[0]=0.
    registered_skin=None
    if grip_trial and grip_trial.get("near_wound_seed"):
        mujoco.mj_forward(m,d)
        registered_skin=upper_skin_point(m,d)
        record=grip_trial["near_wound_seed"]
        for name,values in record["joints"].items():
            if not (name.startswith("g1_a/") or name in ("dressing_pad_free","training_elbow_hinge")): raise ValueError("Unexpected precontact joint")
            d.joint(name).qpos[:]=values[0]
            d.joint(name).qvel[:]=values[1]
        mujoco.mj_forward(m,d)
    postural_delta=np.zeros(m.nq)
    if grip_trial and grip_trial.get("support_drop_mm"):
        from support_stance import fit_support_stance
        before=d.qpos.copy()
        grip_trial["support_stance_fit"]=fit_support_stance(m,d,.001*grip_trial["support_drop_mm"])
        if not grip_trial["support_stance_fit"]["accepted"]:
            return dict(scope="Support robot standing posture screen",conditional_grip_initialization=grip_trial,trials=[])
        postural_delta=d.qpos-before
    if grip_trial and grip_trial.get("stage_receiver"):
        from loaded_delivery_plant import stage_receiver
        # Preserve the balanced carrier/receiver posture while the passive dispenser presents a free lead.
        # The live controller must traverse the resulting distance to the actual tab.
        staged_rows=0 if grip_trial.get("balanced_start") else grip_trial.get("lead_rows",0)
        grip_trial["stage_result"]=stage_receiver(m,d,grip_trial.get("register_receiver",False),grip_trial.get("presentation_m",.14),staged_rows,grip_trial.get("open_stage",False),grip_trial.get("neutral_carrier",False),grip_trial.get("balance_receiver",False),grip_trial.get("hanging_lead",False),grip_trial.get("stage_tab",False),grip_trial.get("present_height_mm",0.)*.001,grip_trial.get("digital_pregrasp",False),grip_trial.get("tuck_receiver",False),grip_trial.get("tab_offset_mm",10.)*.001,grip_trial.get("park_carrier_digits",False),grip_trial.get("mount_clearance",False),grip_trial.get("dress_fit",False),grip_trial.get("park_gap_mm",0.)*.001,grip_trial.get("tripod",False),grip_trial.get("face_tab",False),grip_trial.get("folded_tab",False),.001*grip_trial.get("staged_standoff_mm",0.),grip_trial.get("outlet_tray",False))
        if not grip_trial["stage_result"]["accepted"]:
            return dict(scope="Initial receiver posture screen",conditional_grip_initialization=grip_trial,trials=[])
    if grip_trial and grip_trial.get("bedside"):
        from loaded_delivery_plant import place_bedside
        wound=registered_skin if registered_skin is not None else upper_skin_point(m,d)
        grip_trial["bedside_result"]=place_bedside(m,d,plan if grip_trial.get("swept_bedside") else None,grip_trial.get("separation_m",0.),wound if grip_trial.get("wound_stance") or grip_trial.get("side_entry") else None,grip_trial.get("side_entry",False),grip_trial.get("bedside_yaw"))
        if not grip_trial["bedside_result"]["accepted"]:
            return dict(scope="Bedside initial layout screen",conditional_grip_initialization=grip_trial,trials=[])
        if grip_trial.get("pickup_lane_mm"):
            away=d.body("g1_b/wuji_right/r_wrist").xpos-d.body("g1_a/wuji_right/r_wrist").xpos
            away[2]=0.
            translation=away*(.001*grip_trial["pickup_lane_mm"]/max(1.e-8,np.linalg.norm(away)))
            for name in ("g1_b/floating_base","bandage_spool_free"):
                d.joint(name).qpos[:3]+=translation
            mujoco.mj_forward(m,d)
            def belongs_to_station(g):
                link=m.body(m.geom_bodyid[g]).name
                return link.startswith("g1_b/") or link in ("payout_drum","bandage_spool")
            blocked=any(c.dist<0 and min(c.geom)>=0 and belongs_to_station(c.geom1)!=belongs_to_station(c.geom2)
                        and all(m.geom(g).name!="floor" for g in c.geom) for c in d.contact)
            grip_trial["bedside_result"].update(pickup_lane_translation_m=translation.tolist(),accepted=not blocked)
            if blocked: return dict(scope="Offset pickup station intersects the bedside scene",conditional_grip_initialization=grip_trial,trials=[])
    if grip_trial and (grip_trial.get("park_arm_mm") or grip_trial.get("knuckle_roll_deg") or grip_trial.get("shoulder_space")):
        from loaded_delivery_plant import park_receiving_arm
        fit=park_receiving_arm(m,d,.001*grip_trial.get("park_arm_mm",0.),grip_trial.get("knuckle_roll_deg",0.),grip_trial.get("shoulder_space",False))
        grip_trial["park_arm_fit"]=fit
        if not fit["accepted"]:
            return dict(scope="Collision-screened receiving arm parking",conditional_grip_initialization=grip_trial,trials=[])
    if grip_trial and grip_trial.get("seat_support"):
        before=d.qpos.copy()
        underside=grip_trial.get("underside_support")
        grip_trial["support_fit"]=seat_supporting_palm(m,d,grip_trial.get("thumb_cradle",False),underside,grip_trial.get("palm_under_arm"))
        if underside: postural_delta+=d.qpos-before
        if not grip_trial["support_fit"]["accepted"]:
            return dict(scope="Supporting hand preload geometry screen",conditional_grip_initialization=grip_trial,trials=[])
    initial=d.qpos.copy()
    initial_vel=d.qvel.copy()
    mujoco.mj_forward(m,d)
    if grip_trial and grip_trial.get("drum_flanges"):
        flange={m.geom("bandage_flange_"+str(sign)).id for sign in (-1,1)}
        collisions=[(float(-1000*c.dist),m.body(m.geom_bodyid[g]).name) for c in d.contact if
                    min(c.geom)>=0 and any(h in flange for h in c.geom) and c.dist<0 for g in c.geom if g not in flange]
        if collisions:
            grip_trial["stage_result"]=dict(accepted=False,reason="Drum flange starts in contact",worst=max(collisions))
            return dict(scope="Flanged roll geometry screen",conditional_grip_initialization=grip_trial,trials=[])
    if grip_trial and grip_trial.get("palm_stop_gap_mm"):
        stop_ids={m.geom(f"seat_palm_stop_{i}").id for i in range(len(grip_trial["palm_stop_geometry"]))}
        if any(c.dist<0 and stop_ids.intersection(c.geom) for c in d.contact):
            return dict(scope="Palm stop failed the assembled-scene clearance check",conditional_grip_initialization=grip_trial,trials=[])
    if grip_trial and grip_trial.get("elbow_bolster"):
        forearm=d.geom("manikin_forearm")
        elbow=d.xanchor[m.joint("training_elbow_hinge").id]
        axis=forearm.xpos-elbow
        axis/=np.linalg.norm(axis)
        below=np.array([0.,0.,-1.])
        below-=axis*(axis@below)
        below/=np.linalg.norm(below)
        radius=.035
        center=elbow+.09*axis+below*(radius+m.geom(forearm.id).size[0]+.0005)
        ET.SubElement(scene.find("worldbody"),"geom",name="bedside_proximal_bolster",type="sphere",size=str(radius),
                      pos=" ".join(map(str,center)),solref=".065 1",solimp=".75 .94 .009",priority="1",rgba=".4 .55 .65 1")
        m=mujoco.MjModel.from_xml_string(ET.tostring(scene,encoding="unicode"))
        d=mujoco.MjData(m)
        d.qpos[:]=initial
        d.qvel[:]=initial_vel
        mujoco.mj_forward(m,d)
        grip_trial["bolster_center_m"]=center.tolist()
    if grip_trial and grip_trial.get("middle_rest"):
        rest=m.geom("spindle_palm_rest").id
        for contact in d.contact:
            if rest not in contact.geom or contact.dist>=0: continue
            other=contact.geom[1] if contact.geom[0]==rest else contact.geom[0]
            link=m.body(m.geom_bodyid[other]).name
            if link=="g1_b/wuji_left/l_middle_finger_proximal" and contact.dist>=-.0005: continue
            grip_trial["stage_result"]=dict(accepted=False,reason="Open support starts in collision",link=link,
                                            penetration_mm=float(-1000*contact.dist))
            return dict(scope="Carrier support geometry screen",conditional_grip_initialization=grip_trial,trials=[])
    paths=[p for c in plan["candidates"] for p in c.get("lift_transfer_lower",[]) if p["passed"]]
    if not paths: raise ValueError("No checked delivery path leads from this pickup configuration to the wound")
    best=min(paths,key=lambda p:(p["peak_unintended_mm"],p["peak_pad_tracking_mm"]))
    nodes=np.asarray(best["q_path"])
    ids=[m.joint(n).id for n in plan["joints"]]
    q,v=m.jnt_qposadr[ids],m.jnt_dofadr[ids]
    pad=m.geom("dressing_pad_contact").id
    tab=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,"dressing_pull_tab")
    if tab<0: tab=pad
    arm=m.geom("manikin_forearm").id
    skin_point=upper_skin_point(m,d) if registered_skin is None else registered_skin
    handle=m.geom("bandage_handle_prototype").id
    reel_index=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,"bandage_spool_free")
    reel=m.jnt_qposadr[reel_index] if reel_index>=0 else None
    carrier_wrist=m.body("g1_b/wuji_left/l_wrist").id
    reel_body=m.body("bandage_spool").id
    reel_bodies={reel_body,m.body("payout_drum").id}
    carrier_local=d.xmat[carrier_wrist].reshape(3,3).T@(d.xpos[reel_body]-d.xpos[carrier_wrist])
    carrier_start=d.xpos[carrier_wrist].copy()
    carrier_start_rotation=d.xmat[carrier_wrist].reshape(3,3).copy()
    reel_relative_rotation=d.xmat[carrier_wrist].reshape(3,3).T@d.xmat[reel_body].reshape(3,3)
    handle_in_palm=d.xmat[carrier_wrist].reshape(3,3).T@(d.geom_xpos[handle]-carrier_start)
    wrist=m.body("g1_a/wuji_right/r_wrist").id
    center_local=d.xmat[wrist].reshape(3,3).T@(d.geom_xpos[pad]-d.xpos[wrist])
    acts=[a for a in range(m.nu) if m.joint(m.actuator_trnid[a,0]).name.startswith("g1_a/wuji_right/")]
    fj=m.actuator_trnid[acts,0]
    fq,fv=m.jnt_qposadr[fj],m.jnt_dofadr[fj]
    free_joints=[m.joint("dressing_pad_free").id,m.joint("training_elbow_hinge").id,*fj]
    free_q=np.concatenate([np.arange(m.jnt_qposadr[j],m.jnt_qposadr[j]+(7 if m.jnt_type[j]==0 else 1)) for j in free_joints])
    free_v=np.concatenate([np.arange(m.jnt_dofadr[j],m.jnt_dofadr[j]+(6 if m.jnt_type[j]==0 else 1)) for j in free_joints])
    lock_q,lock_v=np.setdiff1d(np.arange(m.nq),free_q),np.setdiff1d(np.arange(m.nv),free_v)
    digit_names=("thumb","index_finger","middle_finger")
    hand_geoms={g for g in range(m.ngeom) if m.geom_contype[g] and m.body(m.geom_bodyid[g]).name.startswith("g1_a/wuji_right/")}
    rows=[]
    edge=[]
    for digit in digit_names:
        gs=[g for g in hand_geoms if m.body(m.geom_bodyid[g]).name.endswith((digit+"_distal",digit+"_tip_sensor_frame"))]
        surf=min(gs,key=lambda g:mujoco.mj_geomDistance(m,d,tab,g,.3,None))
        p=np.zeros(6)
        gap=mujoco.mj_geomDistance(m,d,tab,surf,.3,p)
        jac=np.zeros((3,m.nv))
        mujoco.mj_jac(m,d,jac,None,p[3:],m.geom_bodyid[surf])
        rows.append(((p[3:]-p[:3])/gap@jac[:,fv],gap))
        surfaces=[g for g in hand_geoms if ("/r_"+digit+"_") in m.body(m.geom_bodyid[g]).name]
        surface=min(surfaces,key=lambda g:mujoco.mj_geomDistance(m,d,pad,g,.3,None))
        gap=mujoco.mj_geomDistance(m,d,pad,surface,.3,p)
        body=m.geom_bodyid[surface]
        local=d.xmat[body].reshape(3,3).T@(p[3:]-d.xpos[body])
        normal=d.geom_xmat[pad].reshape(3,3).T@((p[3:]-p[:3])/gap)
        pad_local=d.geom_xmat[pad].reshape(3,3).T@(p[:3]-d.geom_xpos[pad])
        edge.append((body,local,pad_local,normal))
    J=np.array([row for row,_ in rows])
    gaps=np.array([g for _,g in rows])
    dt=m.opt.timestep
    trials=[]
    modes=[("tab",v) for v in (-8.,0.,4.,12.,24.)]+[("pad_edge",v) for v in (1.,3.,6.)]
    if checkpoint_errors: modes.extend([("pickup_reference",v) for v in (1.,1.5,2.)])
    if use_wbc:
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"wuji_multiagent"))
        from joint_wbc import JointWBC
        from cvxpy.error import SolverError
        def robot_contact(model,contact):
            if grip_trial and grip_trial.get("elbow_bolster") and {model.geom(g).name for g in contact.geom if g>=0}=={"manikin_forearm","bedside_proximal_bolster"}:
                return True
            if grip_trial and grip_trial.get("skin_wbc") and set(contact.geom)=={pad,arm}:
                return True
            return any(model.body(model.geom_bodyid[g]).name.startswith(("g1_a/","g1_b/")) for g in contact.geom if g>=0)
        endpoints=["g1_a/wuji_left/l_wrist","g1_a/wuji_right/r_wrist","g1_b/wuji_left/l_wrist","g1_b/wuji_right/r_wrist"]
        stance=grip_trial.get("stance_weight") if grip_trial else None
        feet=[f"g1_{agent}/{side}_ankle_roll_link" for agent in ("a","b") for side in ("left","right")] if stance else []
        carrier_stance=grip_trial.get("carrier_stance") if grip_trial else None
        if carrier_stance and not stance:
            feet=["g1_b/left_ankle_roll_link","g1_b/right_ankle_roll_link","g1_b/pelvis"]
        support_frames=["g1_a/left_ankle_roll_link","g1_a/right_ankle_roll_link","g1_a/pelvis"] if grip_trial and grip_trial.get("support_balance") else []
        tracked=list(dict.fromkeys(endpoints+feet+support_frames))
        wbc=JointWBC(m,initial,palm_names=tracked,contact_filter=robot_contact)
        if grip_trial and grip_trial.get("carrier_com"):
            root_b=m.body("g1_b/pelvis").id
            members=[b for b in range(m.nbody) if m.body(b).name.startswith("g1_b/") and m.body_mass[b]>0.]
            if not np.isclose(m.body_mass[members].sum(),m.body_subtreemass[root_b]): raise ValueError("B mass center body list is incomplete")
            feet_mid=np.mean([d.body("g1_b/"+side+"_ankle_roll_link").xpos[:2] for side in ("left","right")],axis=0)
            carrier_balance_task=(root_b,members,.6*d.subtree_com[root_b,:2]+.4*feet_mid)
            if grip_trial.get("ankle_balance"):
                roll_dofs=np.array([m.joint(f"g1_b/{side}_ankle_roll_joint").dofadr[0] for side in ("left","right")])
                balance_risk=0.
                capture_margin=None
                if grip_trial.get("capture_balance"):
                    from scipy.spatial import ConvexHull,QhullError
                    balance_floor=m.geom("floor").id
                    balance_feet={g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith(("g1_b/left_ankle","g1_b/right_ankle"))}
            if not grip_trial.get("phase_balance"): wbc.balance_com=carrier_balance_task
        if grip_trial and grip_trial.get("clearance_wbc"):
            from loaded_delivery_plant import clearance_damper
            wbc.robot_clearance=clearance_damper(m,grip_trial.get("clearance_mm",14.)*.001,grip_trial.get("receiver_clearance",False),grip_trial.get("guard_pinky",False),grip_trial.get("arm_braking",False))
        if grip_trial and grip_trial.get("skin_wbc"): wbc.skin_normal_goal_n=.2
        if grip_trial and grip_trial.get("tuck_receiver"):
            for j in range(m.njnt):
                if m.joint(j).name.startswith(("g1_b/wuji_right/r_middle_finger_","g1_b/wuji_right/r_ring_finger_","g1_b/wuji_right/r_pinky_")):
                    wbc.weights[m.jnt_dofadr[j]]=18.
        if grip_trial and grip_trial.get("ankle_damping"):
            for agent in ("a","b"):
                for side in ("left","right"):
                    dof=m.joint(f"g1_{agent}/{side}_ankle_roll_joint").dofadr[0]
                    wbc.kd[dof]=32.
                    wbc.weights[dof]=35.
        if stance:
            wbc.palm_position_weights[4:]=10*stance
            wbc.palm_rotation_weights[4:]=stance
            for j in range(m.njnt):
                if any(part in m.joint(j).name for part in ("_ankle_","_knee_","_hip_")):
                    wbc.weights[m.jnt_dofadr[j]]=stance
        elif carrier_stance:
            wbc.palm_position_weights[4:7]=[2000.,2000.,carrier_stance]
            wbc.palm_rotation_weights[4:7]=[100.,100.,carrier_stance]
            for j in range(m.njnt):
                name=m.joint(j).name
                if name.startswith("g1_b/") and any(s in name for s in ("_ankle_","_knee_","_hip_")):
                    wbc.weights[m.jnt_dofadr[j]]=carrier_stance
        if support_frames:
            frame_ids=[tracked.index(name) for name in support_frames]
            wbc.palm_position_weights[frame_ids]=[2500.,2500.,400.]
            wbc.palm_rotation_weights[frame_ids]=[120.,120.,90.]
            support_home=[d.body(name).xpos.copy() for name in support_frames]
            support_rot=[d.body(name).xmat.reshape(3,3).copy() for name in support_frames]
            support_pelvis=m.body(support_frames[-1]).id
            support_com_home=d.subtree_com[support_pelvis,:2].copy()
            support_balance_offset=np.zeros(2)
        if grip_trial and grip_trial.get("quiet_offer"):
            supply_frame=tracked.index(m.body(carrier_wrist).name)
            wbc.palm_position_weights[supply_frame]=max(4000.,wbc.palm_position_weights[supply_frame])
            wbc.palm_rotation_weights[supply_frame]=max(180.,wbc.palm_rotation_weights[supply_frame])
        wbc.dressing_contact_normal_goal_n=.7
        wbc.dressing_lift_min_n=.12
        wbc.support_palm_force_goal_n=11.5
        wbc.forearm_contact_force_limit_n=12.
        wbc.forearm_finger_force_limit_n=2.
        wbc.b_spool_contact_force_cap_n=1.5
        if grip_trial and grip_trial.get("carrier_checkpoint"):
            wbc.b_handle_stick=True
            wbc.b_handle_lift_force_goal_n=float(m.body_subtreemass[m.body("bandage_spool").id]*abs(m.opt.gravity[2]))
            if grip_trial.get("carrier_load") is not None:
                for name,value in grip_trial["carrier_checkpoint"]["carrier_reference"].items():
                    wbc.qref[m.joint(name).qposadr[0]]=value
                wbc.spool_contact_normal_goal_n=1.25
                wbc.b_handle_lift_min_n=grip_trial["carrier_load"]*wbc.b_handle_lift_force_goal_n
        if grip_trial:
            wbc.hand_position_mode=True
            wbc.force_control_indices=set(wbc.hand_indices)-set(acts)
            if grip_trial.get("park_spare"):
                spare=[a for a in wbc.hand_indices if m.joint(m.actuator_trnid[a,0]).name.startswith(
                       ("g1_b/wuji_right/r_middle_finger_","g1_b/wuji_right/r_ring_finger_","g1_b/wuji_right/r_pinky_"))]
                wbc.force_control_indices-=set(spare)
                wbc.hand_commands[spare]=d.qpos[wbc.act_qadr[spare]]*wbc.act_gear[spare]
            if grip_trial.get("support_servo") or grip_trial.get("support_during_lift"):
                support_motors=[a for a in wbc.hand_indices if m.joint(m.actuator_trnid[a,0]).name.startswith("g1_a/wuji_left/")]
                if grip_trial.get("support_servo"):
                    wbc.force_control_indices-=set(support_motors)
                    wbc.hand_commands[support_motors]=d.qpos[wbc.act_qadr[support_motors]]*wbc.act_gear[support_motors]
            if grip_trial.get("flat_carrier"):
                bacts=[a for a in range(m.nu) if m.joint(m.actuator_trnid[a,0]).name.startswith("g1_b/wuji_left/")]
                wbc.force_control_indices-=set(bacts)
                wbc.hand_commands[bacts]=grip_trial["flat_carrier"]["command"]
                if grip_trial.get("park_carrier_digits"):
                    parked_digits=[a for a in bacts if any(token in m.joint(m.actuator_trnid[a,0]).name for token in ("/l_pinky_","/l_ring_finger_"))]
                    wbc.hand_commands[parked_digits]=initial[wbc.act_qadr[parked_digits]]
                if grip_trial.get("forecast_carrier"):
                    from reel_grip_policy import ReelGripPolicy
                    reel_policy=ReelGripPolicy(scene,m,d,wbc.hand_commands[bacts])
                if grip_trial.get("separate_hands"):
                    wbc.hand_position_mode=bool(grip_trial.get("coupled_carrier"))
                    wbc.force_control_indices=set(wbc.hand_indices)
                    if wbc.hand_position_mode:
                        wbc.force_control_indices-=set(bacts)
                        wbc.soft_servo_tracking=bool(grip_trial.get("soft_servo_tracking"))
            wbc.hard_hand_indices=set() if grip_trial.get("blend_torque") else set(acts)
            wbc.hand_commands[acts]=np.asarray(grip_trial["fitted_reference"])
        if tactile:
            pad_body=m.geom_bodyid[pad]
            tip_refs={}
            for body,_,_,axis in edge[:2]:
                name=m.body(body).name
                tip_refs[name]=d.geom_xmat[pad].reshape(3,3).T@(d.xpos[body]-d.geom_xpos[pad])-.001*axis
                wbc.tip_reference_body_ids[name]=pad_body
            wbc.tip_position_weight=2500.
            wbc.dressing_up_force_goal_n=.13
            wbc.weights[m.joint("dressing_pad_free").dofadr[0]:m.joint("dressing_pad_free").dofadr[0]+6]=10.
            target_fk=mujoco.MjData(m)
            target_fk.qpos[:]=initial
            pad_rot_local=d.xmat[wrist].reshape(3,3).T@d.geom_xmat[pad].reshape(3,3)
            record=(grip_trial or {}).get("near_wound_seed",{})
            if "controller" in record:
                memory=record["controller"]
                center_local=np.asarray(memory["center_local"])
                pad_rot_local=np.asarray(memory["pad_rot_local"])
                tip_refs={n:np.asarray(x) for n,x in memory["tip_refs"].items()}
                skin_point=np.asarray(memory["skin_point"])
                for name,vals in memory["qref"].items():
                    j=d.joint(name)
                    start=m.jnt_qposadr[j.id]
                    if grip_trial.get("seat_support") and name.startswith(("g1_a/left_shoulder","g1_a/left_elbow","g1_a/left_wrist","g1_a/wuji_left/")):
                        wbc.qref[start]=target_fk.qpos[start]=initial[start]
                        continue
                    wbc.qref[start:start+j.qpos.size]=np.asarray(vals)+postural_delta[start:start+j.qpos.size]
                    target_fk.qpos[start:start+j.qpos.size]=memory["fk"][name]
                for name,pos in memory["world_pos"].items(): wbc.palm_world_position_targets[name]=np.asarray(pos)
                for name,rot in memory["world_rot"].items(): wbc.palm_world_rotation_targets[name]=np.asarray(rot)
                if grip_trial.get("seat_support"):
                    wbc.palm_world_position_targets[endpoints[0]]=d.body(endpoints[0]).xpos.copy()
                    wbc.palm_world_rotation_targets[endpoints[0]]=d.body(endpoints[0]).xmat.reshape(3,3).copy()
        modes=[("wbc",1.)]
    for mode,pinch_mm in modes:
        mujoco.mj_resetData(m,d)
        d.qpos[:]=initial
        d.qvel[:]=initial_vel
        reference=initial[fq].copy()
        if pinch_mm:
            target=np.minimum(np.maximum(gaps,0),.02)+pinch_mm*.001 if pinch_mm>0 else np.full(3,pinch_mm*.001)
            bias=-J.T@np.linalg.solve(J@J.T+1.e-6*np.eye(3),target)
        else: bias=np.zeros_like(reference)
        last=nodes[0]
        min_gap=np.inf
        held=longest=0.
        wound_hold=longest_wound_hold=0.
        both_hold=longest_both_hold=0.
        max_slip=0.
        peak_prepress=0.
        worst_slip_components=None
        spool_slip=0.
        peak_spool_slip=0.
        combined_streak=longest_combined=0.
        four_streak=longest_four=0.
        reception_peak=0.
        handle_peak=0.
        handle_reception_peak=0.
        lift_slip_peak=lift_handle_peak=thumb_rail_depth=thumb_tray_depth=0.
        reception_time=press_overlap=0.
        tray_lift=None
        lift_clock=0.
        peak_lift_clock=0.
        unsupported_tail=longest_unsupported_tail=0.
        web_tray_depth=0.
        web_crossed_tray=False
        web_tray_tracking={}
        geometrically_clear=longest_geometrically_clear=lip_depth=0.
        simultaneous_clear=longest_simultaneous_clear=0.
        grasp_samples=[]
        lift_peak=0.
        last_lift_contact=None
        lift_attempts=0
        balance_start=None
        first_lift=None
        crossing_previous=None
        crossing_linked=False
        crossing_seen=False
        pin_audit=dict(initial_threaded=None,first_unthreaded_s=None,first_grip_s=None,
                       threaded_at_grip=False,lifted_clear_under_grasp_s=None)
        continuous_pin_grasp=False
        first_clear_transfer=None
        pinch_snapshot_saved=False
        entry=None
        entry_ref=None
        entry_fraction=0.
        entry_elapsed=0.
        entry_tracking_goal=None
        tab_correction_xyz=np.zeros(3)
        tab_correction_R=np.eye(3)
        index_around_edge=False
        index_edge_sign=None
        live_route_ready=False
        early_entry_started=False
        route_retry_s=0.
        edge_started=None
        edge_seated=False
        if grip_trial and (grip_trial.get("guide_end_entry") or grip_trial.get("index_edge") or grip_trial.get("early_index_guard") or grip_trial.get("park_index") or grip_trial.get("wait_outside")):
            index_motors=[a for a in wbc.hand_indices if m.joint(m.actuator_trnid[a,0]).name.startswith("g1_b/wuji_right/r_index_finger_")]
            if len(index_motors)!=4: raise ValueError("Expected four driven index joints")
        if grip_trial and grip_trial.get("planned_entry"):
            screen=json.loads(Path(grip_trial["planned_entry"]).read_text(encoding="utf8"))
            eligible=[p for p in screen["trials"] if p["accepted_rigid_geometry"] and
                      p["rerouted_approach"]["peak_tab_penetration_mm"]<=.1 and
                      p["rerouted_approach"]["peak_unwanted_mm"]==0.]
            if grip_trial.get("entry_offset_mm") is not None:
                eligible=[p for p in eligible if abs(1000*p["tangential_offset_m"]-grip_trial["entry_offset_mm"])<1.e-7]
            if not eligible: raise ValueError("No screened approach meets the requested contact and clearance limits")
            entry_plan=min(eligible,key=lambda p:p["rerouted_approach"]["peak_unwanted_mm"])
            grip_trial["entry_selection"]=dict(axis=entry_plan["axis"],side=entry_plan["thumb_side"],
                                               offset_mm=1000*entry_plan["tangential_offset_m"],sample_s=screen["sample_s"],
                                               sweep_peak_mm=entry_plan["rerouted_approach"]["peak_unwanted_mm"])
            entry_path=np.asarray(entry_plan["rerouted_approach"]["waypoints"])
            entry_times=None
            if entry_plan["rerouted_approach"].get("path_kind")=="sampled_shortcut":
                spans=np.max(abs(np.diff(entry_path,axis=0)),axis=1)
                # A cubic with zero endpoint velocity peaks at 1.5 D/T and 6 D/T².
                # These are simulation reference limits in rad/s and rad/s².
                durations=np.maximum(.02,np.maximum(1.5*spans/2.5,np.sqrt(6*spans/12.)))
                entry_times=np.r_[0.,np.cumsum(durations)]
                grip_trial["entry_selection"]["reference_duration_s"]=float(entry_times[-1])
            entry_q=np.array([m.joint(n).qposadr[0] for n in entry_plan["joints"]])
            entry_motors=np.array([a for a in wbc.hand_indices if wbc.act_qadr[a] in entry_q])
            entry=mujoco.MjData(m)
            entry_origin=None
            entry_digit_motors=[[a for a in entry_motors if digit in m.joint(m.actuator_trnid[a,0]).name] for digit in ("thumb","index_finger")]
            if any(len(group)!=4 for group in entry_digit_motors): raise ValueError("Incomplete planned-entry finger motor mapping")
            entry_depth=np.zeros(2)
            entry_start=screen["sample_s"]
        jaw_local=None
        guide_rotation=None
        straddle_ready=None
        straddle_side=None
        straddle_goals=None
        straddle_fingers=[]
        repair_stage=None
        repair_started=None
        repair_axis=None
        park_offsets=None
        park_blend=0.
        waiting_pose=None
        if grip_trial and grip_trial.get("straddle_tab"):
            for digit in ("thumb","index_finger"):
                name="g1_b/wuji_right/r_"+digit
                group=[a for a in wbc.hand_indices if m.joint(m.actuator_trnid[a,0]).name.startswith(name+"_")]
                if len(group)!=4: raise ValueError("Incomplete receiver motor mapping for "+name)
                surfaces=[g for g in range(m.ngeom) if m.geom_contype[g] and m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH and
                          m.body(m.geom_bodyid[g]).name in (name+"_distal",name+"_tip_sensor_frame")]
                clouds=[]
                for g in surfaces:
                    mesh=m.geom_dataid[g]
                    vertices=m.mesh_vert[m.mesh_vertadr[mesh]:m.mesh_vertadr[mesh]+m.mesh_vertnum[mesh]]
                    clouds.append((g,np.asarray(vertices).copy()))
                if not clouds: raise ValueError("No receiving distal collision mesh for "+digit)
                straddle_fingers.append((group,clouds))
        last_on_wound=False
        stable_start=0.
        motion_start=None
        transport_clock=0.
        settle=bool(grip_trial and grip_trial.get("settle_both"))
        history=deque(maxlen=round(.25/dt)+1)
        captured=None
        settled_streak=longest_settled=0.
        carrier_motion=0.
        worst_forearm_finger_mm=0.
        press=None
        withdraw_progress=0.
        parked=None
        press_commands=None
        parked_patch=None
        support_targets={}
        support_anchor=None
        support_contact_velocity=None
        support_normal_offset=0.
        support_load=0.
        support_trim=0.
        palm_seat_trim=np.zeros(3)
        pressing_tip_local=None
        pressing_depth=0.
        wound_trim=np.zeros(3)
        feed_start=None
        feed_distance=None
        feed_fraction=0.
        wrap_angle=0.
        handoff_anchor=None
        transport_refs={}
        handoff_time=None
        min_lead_gap=None
        min_loaded_lead_gap=None
        common_start={}
        common_advance=np.zeros(3)
        first_lead_gap=None
        forearm_reached=False
        paired_path=None
        approach_speed=0.
        last_opposed=-1.
        path_clock=0.
        pinky_act=[a for a in range(m.nu) if m.joint(m.actuator_trnid[a,0]).name.startswith("g1_b/wuji_right/r_pinky_")]
        pinky_surface=[g for g in range(m.ngeom) if m.geom_contype[g] and m.body(m.geom_bodyid[g]).name.startswith("g1_b/wuji_right/r_pinky_")]
        press_middle=[g for g in range(m.ngeom) if m.geom_contype[g] and m.body(m.geom_bodyid[g]).name.startswith("g1_a/wuji_right/r_middle_finger_")]
        tripod_depth=0.
        seated_clock=0.
        balance_offset=np.zeros(2)
        pelvis_b=m.body("g1_b/pelvis").id
        lift_stance_slots=None
        foot_b=[m.body("g1_b/"+side+"_ankle_roll_link").id for side in ("left","right")]
        pelvis_start=d.xpos[pelvis_b].copy()
        feet_center=d.xpos[foot_b,:2].mean(axis=0)
        support_force_goal=2.
        loaded_support=None
        surface_adjust=np.zeros(3)
        pad_pivot=None
        pad_pivot_angle=0.
        path_start={}
        closure_contact=False
        release_started=None
        pressure_gap_after_pickup_s=0.
        pressure_acquired_s=None
        pressure_gap_after_first_press_s=0.
        press_fault_steps=dict(off_wound=0,skin_unloaded=0,pressing_digit_unloaded=0,support_unloaded=0,pad_gap=0)
        first_press_loss=None
        first_limit_violation=None
        peak_loaded_spool_slip=0.
        retreat_refs={}
        receiving_frame=None
        pinch_local=None
        tab_axis=None
        edge_targets={}
        lead_contact_lost=0.
        reopen_until=0.
        pinch_depth=np.zeros(2)
        captured=[]
        capture_seen=-1.
        prior_reel_error=np.zeros(3)
        reel_error_velocity=np.zeros(3)
        previous_lead=None
        presentation_shift=np.zeros(3)
        lead_velocity=np.zeros(3)
        receiver_enabled=False
        receiver_approach=0.
        reach_joints=[j for j in range(m.njnt) if m.joint(j).name.startswith(("g1_b/waist_","g1_b/right_shoulder","g1_b/right_elbow","g1_b/right_wrist","g1_b/left_shoulder","g1_b/left_elbow","g1_b/left_wrist"))]
        reach_q=m.jnt_qposadr[reach_joints]
        reach_v=m.jnt_dofadr[reach_joints]
        parked_adjustment=np.zeros(3)
        grip_integral=np.zeros(2)
        slip_offset=np.zeros((2,3))
        cradle=None
        lift_support_active=False
        support_digits=[]
        support_surfaces={}
        support_patch_tracking=False
        backup_pressure={}
        support_grasp_anchors={}
        pinch_pairs=[]
        if grip_trial and grip_trial.get("pinch_clearance"):
            prefix="g1_b/wuji_right/r_"
            digits=[[g for g in range(m.ngeom) if m.geom_contype[g] and
                     m.body(m.geom_bodyid[g]).name.startswith(prefix+name+"_")] for name in ("thumb","index_finger")]
            core=[m.geom(name).id for name in ("bandage_core","bandage_roll","bandage_handle_prototype")]
            if grip_trial.get("drum_flanges"): core.extend(m.geom(f"bandage_flange_{sign}").id for sign in (-1,1))
            pinch_pairs=[(a,b) for a in digits[0] for b in digits[1]]+[(g,h) for digit in digits for g in digit for h in core]
            pinch_motors=np.array([a for a in range(m.nu) if m.joint(m.actuator_trnid[a,0]).name.startswith((prefix+"thumb_",prefix+"index_finger_"))])
        if grip_trial and grip_trial.get("cup_support"):
            for digit in ("index_finger","middle_finger","ring_finger","pinky","thumb"):
                prefix="g1_a/wuji_left/l_"+digit+"_"
                surfaces=[g for g in range(m.ngeom) if m.geom_contype[g] and m.body(m.geom_bodyid[g]).name.startswith(prefix)]
                if not surfaces: continue
                support_surfaces[prefix]=surfaces
                g=min(surfaces,key=lambda geom:mujoco.mj_geomDistance(m,d,geom,arm,.08,None))
                if not grip_trial.get("bridge_support") and mujoco.mj_geomDistance(m,d,g,arm,.08,None)>(.045 if grip_trial.get("backup_finger") else .025): continue
                motors=np.array([a for a in range(m.nu) if m.joint(m.actuator_trnid[a,0]).name.startswith(prefix)])
                support_digits.append((prefix,g,motors))
        loaded_skin_time=press_streak=longest_press=0.
        skin_load=0.
        normal_trim=0.
        pad_preload_offset=0.
        if grip_trial and grip_trial.get("near_wound_seed"):
            record=grip_trial["near_wound_seed"]
            transport_clock=5*record["phase"]
            motion_start=0.
            normal_trim=record["normal_trim"]
        seating_trim=np.zeros(3)
        last_digits=np.zeros(2)
        slip=0.
        restore=bool(grip_trial and grip_trial.get("restore_frame"))
        failure=None
        retries=0
        carrier_reference=None
        compliance_offset=np.zeros(3)
        compliance_angle=np.zeros(3)
        regrasp_steps=0
        traces=[]
        plant=None
        if grip_trial and grip_trial.get("loaded_roll"):
            from loaded_delivery_plant import LoadedDeliveryPlant
            mujoco.mj_forward(m,d)
            plant=LoadedDeliveryPlant(scene,m,d,grip_trial.get("lead_rows",0),grip_trial.get("pull_tab",False),
                                      grip_trial.get("bedside_wrap",False),grip_trial.get("presentation_tray",False),grip_trial.get("catch_tray",False),grip_trial.get("hanging_lead",False),grip_trial.get("feed_guide",False),grip_trial.get("tab_offset_mm",10.)*.001,grip_trial.get("precut_finish",False),grip_trial.get("fit_strip",False),grip_trial.get("dress_fit",False),grip_trial.get("pickup_rest",False),grip_trial.get("guide_channel",False),grip_trial.get("inner_clip",False),grip_trial.get("edge_tray",False),grip_trial.get("narrow_guide",False),grip_trial.get("folded_tab",False),grip_trial.get("guide_cutback_mm",0.),grip_trial.get("slotted_tray",False),grip_trial.get("guide_row",8),grip_trial.get("rolled_edge",False),grip_trial.get("landing_shelf",False),grip_trial.get("fixed_upstream",0),grip_trial.get("thin_jaw",False),grip_trial.get("outlet_tray",False),grip_trial.get("catch_pocket",False),grip_trial.get("overhang_mm",0.),grip_trial.get("open_side",False),grip_trial.get("tab_detent",False),grip_trial.get("rear_span_mm",0.),grip_trial.get("rail_setback_mm",0.),grip_trial.get("fixed_relief_mm",0.),grip_trial.get("tray_depth_mm",0.),grip_trial.get("thumb_notch",False),grip_trial.get("backing_cradle",False),grip_trial.get("parking_eyelet",False),grip_trial.get("pull_lip",False),grip_trial.get("guided_pin",False),grip_trial.get("bearing_pin",False),grip_trial.get("outboard_eyelet",False),grip_trial.get("swivel_eyelet",False),grip_trial.get("tab_saddle",False),grip_trial.get("relieved_seat",False),grip_trial.get("clear_mount",False),grip_trial.get("axial_mount",False))
            if grip_trial.get("lip_qp") or grip_trial.get("fixture_guard"):
                previous_clearance=wbc.robot_clearance
                wbc.clearance_rows=(8 if previous_clearance else 0)+3
                def simultaneous_clearance(state):
                    rows,lower=plant.dispenser_acceleration_bounds(m,state,carrier_wrist,grip_trial.get("fixture_guard",False))
                    if previous_clearance is None: return rows,lower
                    existing,bounds=previous_clearance(state)
                    return np.vstack((existing,rows)),np.r_[bounds,lower]
                wbc.robot_clearance=simultaneous_clearance
            if plant.tab is not None: grip_trial["initial_presentation"]=plant.start_presentation
            if grip_trial.get("inspect_pin"):
                pin_audit["initial_sweep"]=plant.pin_sweep()
                if grip_trial.get("outboard_eyelet") or grip_trial.get("relieved_seat"):
                    print("Initial rigid withdrawal sweep",[(s["rise_mm"],s["contacts"][:1]) for s in pin_audit["initial_sweep"][::4]],flush=True)
            brake_pairs=[]
            sweep_pairs=[]
            yielding_middle=None
            pinch_clearance_motors=None
            if grip_trial.get("clear_pinch_pads"):
                finger_prefix="g1_b/wuji_right/r_"
                pad_groups=[[g for g,n in enumerate(plant.body_names) if plant.model.geom_contype[g] and
                             n.startswith(finger_prefix+digit+"_") and ("distal" in n or "tip_sensor" in n)]
                            for digit in ("thumb","index_finger")]
                pinch_clearance_motors=[a for a in wbc.hand_indices if m.joint(m.actuator_trnid[a,0]).name.startswith(
                    (finger_prefix+"thumb_",finger_prefix+"index_finger_"))]
                obstacles=sorted(plant.retainer_geoms|plant.shelves)
                guard_pairs=[(g,h) for group in pad_groups for g in group for h in obstacles]
                guard_pairs.extend((g,h) for g in pad_groups[0] for h in pad_groups[1])
                brake_pairs.append((pinch_clearance_motors,guard_pairs))
            if grip_trial.get("protected_entry"):
                pm=plant.model
                receiver_base=[g for g,n in enumerate(plant.body_names) if pm.geom_contype[g] and n=="g1_b/wuji_right/r_wrist"]
                drum=pm.geom("bandage_roll").id
                sweep_pairs.extend((g,drum) for g in receiver_base)
                bmiddle=[g for g,n in enumerate(plant.body_names) if pm.geom_contype[g] and n.startswith("g1_b/wuji_right/r_middle_finger_")]
                if grip_trial.get("yield_middle"):
                    amiddle=[g for g,n in enumerate(plant.body_names) if pm.geom_contype[g] and n.startswith("g1_a/wuji_right/r_middle_finger_")]
                    yielding_middle=[a for a in wbc.hand_indices if m.joint(m.actuator_trnid[a,0]).name.startswith("g1_a/wuji_right/r_middle_finger_")]
                    brake_pairs.append((yielding_middle,[(g,h) for g in amiddle for h in bmiddle]))
                if grip_trial.get("bilateral_middle"):
                    amiddle=[g for g,n in enumerate(plant.body_names) if pm.geom_contype[g] and n.startswith("g1_a/wuji_right/r_middle_finger_")]
                    both=[a for a in wbc.hand_indices if m.joint(m.actuator_trnid[a,0]).name.startswith(("g1_a/wuji_right/r_middle_finger_","g1_b/wuji_right/r_middle_finger_"))]
                    brake_pairs.append((both,[(g,h) for g in bmiddle for h in amiddle]))
                press_prefixes=("g1_a/wuji_right/r_index_finger_",)
                if grip_trial.get("middle_clearance"): press_prefixes+=("g1_a/wuji_right/r_middle_finger_",)
                aindex=[g for g,n in enumerate(plant.body_names) if pm.geom_contype[g] and n.startswith(press_prefixes)]
                sweep_pairs.extend((g,h) for g in bmiddle for h in aindex)
                if grip_trial.get("middle_clearance"):
                    middle_motors=[a for a in wbc.hand_indices if m.joint(m.actuator_trnid[a,0]).name.startswith("g1_b/wuji_right/r_middle_finger_")]
                    brake_pairs.append((middle_motors,[(g,h) for g in bmiddle for h in aindex]))
                if grip_trial.get("entry_arm_ik"):
                    for g,n in enumerate(plant.body_names):
                        if n.startswith("g1_b/wuji_right/") and pm.geom_contype[g] and g not in receiver_base:
                            sweep_pairs.append((g,drum))
                    arm_joints=[j for j in range(m.njnt) if m.joint(j).name.startswith(("g1_b/right_shoulder","g1_b/right_elbow","g1_b/right_wrist"))]
                    arm_q=m.jnt_qposadr[arm_joints]; arm_v=m.jnt_dofadr[arm_joints]
                    arm_goal=mujoco.MjData(m)
            if grip_trial.get("separate_digits"):
                pm=plant.model
                finger_prefix="g1_b/wuji_right/r_"
                ulnar_groups=[[g for g,n in enumerate(plant.body_names) if pm.geom_contype[g] and
                               n.startswith(finger_prefix+digit+"_") and any(seg in n for seg in ("distal","middle","tip_sensor"))]
                              for digit in ("middle_finger","ring_finger")]
                ulnar_motors=[a for a in wbc.hand_indices if m.joint(m.actuator_trnid[a,0]).name.startswith(
                    tuple(finger_prefix+digit+"_" for digit in ("middle_finger","ring_finger")))]
                brake_pairs.append((ulnar_motors,[(g,h) for g in ulnar_groups[0] for h in ulnar_groups[1]]))
            free_middle_motors=[a for a in wbc.hand_indices if m.joint(m.actuator_trnid[a,0]).name.startswith("g1_b/wuji_right/r_middle_finger_")] if grip_trial.get("middle_damping") else []
            if grip_trial.get("thumb_braking") or grip_trial.get("jaw_braking"):
                pm=plant.model
                fixed=pm.geom("lead_guide_lip_-1").id
                obstacles=[fixed]
                digits=["thumb"]
                if grip_trial.get("jaw_braking"):
                    obstacles+=[g for g,n in enumerate(plant.body_names) if pm.geom_contype[g] and n.startswith(("lead_guide_spring","inner_clip_"))]
                    digits.append("index_finger")
                for digit in digits:
                    prefix="g1_b/wuji_right/r_"+digit+"_"
                    motors=[a for a in wbc.hand_indices if m.joint(m.actuator_trnid[a,0]).name.startswith(prefix)]
                    pairs=[(g,h) for g,n in enumerate(plant.body_names) if n.startswith(prefix) and pm.geom_contype[g] for h in obstacles]
                    brake_pairs.append((motors,pairs))
            if grip_trial.get("guard_press_finger") and grip_trial.get("jaw_braking"):
                for digit in ("middle", "ring", "pinky"):
                    prefix=f"g1_b/wuji_right/r_{digit}_finger_"
                    motors=[a for a in wbc.hand_indices if m.joint(m.actuator_trnid[a,0]).name.startswith(prefix)]
                    targets=[g for g,n in enumerate(plant.body_names) if plant.model.geom_contype[g] and n.startswith("g1_a/wuji_right/r_index_finger_")]
                    surfaces=[g for g,n in enumerate(plant.body_names) if plant.model.geom_contype[g] and n.startswith(prefix)]
                    if motors and surfaces and targets:
                        brake_pairs.append((motors,[(g,h) for g in surfaces for h in targets]))
                        sweep_pairs.extend(brake_pairs[-1][1])
            spare_pairs=[]
            if grip_trial.get("release_spare"):
                pm=plant.model
                for digit in ("middle_finger","ring_finger","pinky"):
                    prefix="g1_b/wuji_right/r_"+digit+"_"
                    motors=[a for a in wbc.hand_indices if m.joint(m.actuator_trnid[a,0]).name.startswith(prefix)]
                    surfaces=[g for g,n in enumerate(plant.body_names) if pm.geom_contype[g] and n.startswith(prefix)]
                    targets=[g for g,n in enumerate(plant.body_names) if pm.geom_contype[g] and n.startswith("g1_b/wuji_left/")]
                    pairs=[(g,h) for g in surfaces for h in (*targets,*plant.tab_geoms)]
                    spare_pairs.append((motors,pairs))
            pin_pairs=set()
            if grip_trial.get("pin_approach"):
                pm=plant.model
                left_pinky=[g for g,n in enumerate(plant.body_names) if pm.geom_contype[g] and n.startswith("g1_b/wuji_left/l_pinky_")]
                peg=pm.geom("bedside_lead_shelf_eyelet_pin").id
                for digit in ("thumb","index_finger","middle_finger"):
                    prefix="g1_b/wuji_right/r_"+digit+"_"
                    motors=[a for a in wbc.hand_indices if m.joint(m.actuator_trnid[a,0]).name.startswith(prefix)]
                    surfaces=[g for g,n in enumerate(plant.body_names) if pm.geom_contype[g] and n.startswith(prefix)]
                    targets=left_pinky if digit=="middle_finger" else [peg]
                    pairs=[(g,h) for g in surfaces for h in targets]
                    brake_pairs.append((motors,pairs))
                    sweep_pairs.extend(pairs)
                    pin_pairs.update(pairs)
            def protect_receiver_approach():
                receiving_wrist_body=d.body(endpoints[3])
                ref=wbc.palm_world_position_targets.get(endpoints[3],receiving_wrist_body.xpos)
                requested=ref-receiving_wrist_body.xpos
                delta=requested.copy()
                planes=[]
                joint_planes=[]
                for g,h in sweep_pairs:
                    pts=np.zeros(6)
                    gap=mujoco.mj_geomDistance(plant.model,plant.data,g,h,.045,pts)
                    if gap>=.045 or abs(gap)<1.e-9: continue
                    normal=(pts[:3]-pts[3:])/gap
                    plane=(.0015 if (g,h) in pin_pairs else .008)-gap
                    planes.append((normal,plane))
                    if grip_trial.get("entry_arm_ik"):
                        jp=np.zeros((3,pm.nv)); jo=np.zeros_like(jp)
                        mujoco.mj_jac(pm,plant.data,jp,None,pts[:3],pm.geom_bodyid[g])
                        mujoco.mj_jac(pm,plant.data,jo,None,pts[3:],pm.geom_bodyid[h])
                        relative=normal@(jp-jo)
                        jac_row=relative[plant.v[arm_v]]
                        other_rate=relative@plant.data.qvel-jac_row@d.qvel[arm_v]
                        joint_planes.append((jac_row,.005-gap-.045*min(0.,other_rate)))
                for _ in range(4):
                    for normal,plane in planes:
                        delta+=normal*max(0.,plane-normal@delta)
                correction=delta-requested
                if grip_trial.get("entry_arm_ik") and joint_planes:
                    jt=np.zeros((3,m.nv)); jr=np.zeros_like(jt)
                    mujoco.mj_jacBody(m,d,jt,jr,receiving_wrist_body.id)
                    orientation=wbc.palm_world_rotation_targets.get(endpoints[3],receiving_wrist_body.xmat.reshape(3,3))
                    turn=Rotation.from_matrix(orientation@receiving_wrist_body.xmat.reshape(3,3).T).as_rotvec()
                    J=np.vstack((jt[:,arm_v],.06*jr[:,arm_v]))
                    goal=np.r_[requested,.06*turn]
                    increment=np.linalg.solve(J.T@J+.0002*np.eye(len(arm_q)),J.T@goal)
                    q=d.qpos[arm_q]
                    lower=np.maximum(-.14,m.jnt_range[arm_joints,0]-q)
                    upper=np.minimum(.14,m.jnt_range[arm_joints,1]-q)
                    increment=np.clip(increment,lower,upper)
                    for _ in range(6):
                        for row,bound in joint_planes:
                            increment=np.clip(increment+row*max(0.,bound-row@increment)/(row@row+.000001),lower,upper)
                    arm_goal.qpos[:]=d.qpos
                    arm_goal.qpos[arm_q]=q+increment
                    mujoco.mj_kinematics(m,arm_goal)
                    reachable=arm_goal.body(endpoints[3])
                    correction=reachable.xpos-ref
                    wbc.qref[arm_q]=q+increment
                    wbc.palm_world_rotation_targets[endpoints[3]]=reachable.xmat.reshape(3,3).copy()
                wbc.palm_world_position_targets[endpoints[3]]=ref+correction
                for name in wbc.tip_position_targets:
                    if name.startswith("g1_b/wuji_right/"):
                        wbc.tip_position_targets[name]=wbc.tip_position_targets[name]+correction
            plant.face_grip=bool(grip_trial.get("face_grip"))
            plant.wound_local=skin_point.copy()
            plant.end_step_observation=bool(grip_trial.get("sampled_hands"))
            servo_ticks=max(1,round(.0005/dt))
            plant.track_feed=bool(grip_trial.get("feed_wrench"))
            plant.track_carrier_patches=bool(grip_trial.get("patch_wrench_scale"))
            plant.hardware_force=grip_trial.get("hardware_force",False)
            if grip_trial.get("cloth_force_feedback") or plant.hardware_force:
                plant.measured_force=np.zeros(m.nv)
                wbc.measured_cloth_force=plant.measured_force
        measured_grasp=None
        if plant and grip_trial.get("pressure_interlock"):
            offer_start=None
            offer_blend=0.
            parked_hands={n:(d.body(n).xpos.copy(),d.body(n).xmat.reshape(3,3).copy()) for n in endpoints[2:4]}
            receive_motors=[a for a in wbc.hand_indices if m.joint(m.actuator_trnid[a,0]).name.startswith("g1_b/wuji_right/")]
            parked_fingers=d.qpos[wbc.act_qadr[receive_motors]].copy()
        end_time=(9. if settle else 6.4)+(grip_trial.get("observe_press_s") or 0. if grip_trial else 0.)
        finish_enabled=bool(grip_trial and grip_trial.get("precut_finish"))
        max_time=end_time+(18. if finish_enabled else 0.)
        for i in range(round(max_time/dt)):
            t=i*dt
            if finish_enabled and t>=end_time and (handoff_anchor is None or plant.longest_release>=1.75):
                break
            phase=np.clip((t-.4)/5.,0.,1.) if not use_wbc else (0. if motion_start is None else min(1.,(t-motion_start)/5.))
            if tactile:
                if motion_start is not None and min(last_digits)>.05 and (not restore or slip<5.): transport_clock+=dt
                phase=min(1.,transport_clock/5.)
            k=(len(nodes)-1)*phase
            a=min(int(k),len(nodes)-2)
            target=nodes[a]+(k-a)*(nodes[a+1]-nodes[a])
            if not use_wbc:
                d.qpos[lock_q]=initial[lock_q]
                d.qvel[lock_v]=0
                d.qpos[q]=target
                d.qvel[v]=(target-last)/dt
            last=target
            command=reference+min(t/.2,1.)*bias
            if mode in ("pickup_reference","wbc"):
                command=reference.copy()
                for digit,label in (("thumb","thumb"),("index_finger","index")):
                    slots=[k for k,j in enumerate(fj) if "/r_"+digit+"_" in m.joint(j).name]
                    command[slots]-=pinch_mm*np.array(checkpoint_errors[label])
            if mode=="pad_edge":
                mujoco.mj_kinematics(m,d)
                mujoco.mj_comPos(m,d)
                jacobians=[]
                errors=[]
                pad_rot=d.geom_xmat[pad].reshape(3,3)
                for body,local,pad_local,axis in edge[:2]:
                    from_point=d.xpos[body]+d.xmat[body].reshape(3,3)@local
                    to_point=d.geom_xpos[pad]+pad_rot@(pad_local-.001*pinch_mm*axis)
                    jac=np.zeros((3,m.nv))
                    mujoco.mj_jac(m,d,jac,None,from_point,body)
                    jacobians.append(jac[:,fv])
                    errors.append(to_point-from_point)
                mat=np.vstack(jacobians)
                delta=mat.T@np.linalg.solve(mat@mat.T+.00004*np.eye(6),np.concatenate(errors))
                command=d.qpos[fq]+np.clip(2.5*delta,-.35,.35)+.08*(reference-d.qpos[fq])
            if use_wbc:
                if i%max(1,round((.005 if tactile else .02)/dt))==0:
                    if carrier_reference is not None:
                        name,pos,rot=carrier_reference
                        wbc.palm_world_position_targets[name]=pos
                        if rot is None: wbc.palm_world_rotation_targets.pop(name,None)
                        else: wbc.palm_world_rotation_targets[name]=rot
                        carrier_reference=None
                    if grip_trial and len(wbc.cache)>8:
                        del wbc.cache[next(iter(wbc.cache))]
                    wbc.qref[q]=target+postural_delta[q]
                    wbc.qref[fq]=command
                    if grip_trial:
                        blend=1. if grip_trial.get("blend_torque") else min(1.,t/.15)
                        wbc.hand_commands[acts]=(1-blend)*initial[fq]+blend*np.asarray(grip_trial["fitted_reference"])
                        flat=grip_trial.get("flat_carrier") or {}
                        if grip_trial.get("raise_carrier_mm"):
                            if grip_trial.get("seated_sequence"):
                                if press_streak>.15 and spool_slip<4.2: seated_clock+=.005
                                lift=np.clip(seated_clock/2.,0.,1.)
                            else:
                                lift=np.clip((t-.15)/1.25,0.,1.)
                            shift=.001*grip_trial["raise_carrier_mm"]*lift*lift*(3.-2.*lift)
                            wbc.palm_world_position_targets[m.body(carrier_wrist).name]=carrier_start+np.r_[0.,0.,shift]
                            if grip_trial.get("approach_mm") and press_streak>=.25 and feed_start is None:
                                feed_start=(t,d.xpos[carrier_wrist].copy(),d.xpos[reel_body].copy())
                            if feed_start is not None:
                                start_time,from_wrist,from_reel=feed_start
                                to_patch=d.geom_xpos[arm]+d.geom_xmat[arm].reshape(3,3)@skin_point-from_reel
                                distance=np.linalg.norm(to_patch)
                                advance=min(grip_trial["approach_mm"]*.001,max(0.,distance-.10))
                                if press_streak>0: feed_fraction=min(1.,feed_fraction+.005/2.)
                                fraction=feed_fraction
                                wbc.palm_world_position_targets[m.body(carrier_wrist).name]=from_wrist+to_patch/max(distance,1.e-8)*advance*fraction*fraction*(3.-2.*fraction)
                                feed_distance=float(np.linalg.norm(d.xpos[reel_body]-from_reel))
                            if settle and captured is not None:
                                sweep=np.clip((t-captured[0])/1.5,0.,1.)
                                wbc.palm_world_position_targets[m.body(carrier_wrist).name][0]+=.035*sweep*sweep*(3.-2.*sweep)
                        if flat.get("ramp_s"):
                            ramp=min(1.,t/flat["ramp_s"])
                            wbc.hand_commands[bacts]=(1-ramp)*initial[wbc.act_qadr[bacts]]+ramp*np.array(flat["command"])
                    mujoco.mj_forward(m,d)
                    if plant and grip_trial.get("guide_tail"):
                        guide_name="g1_b/wuji_right/r_wrist"
                        guide=d.body(guide_name)
                        tips=[d.body("g1_b/wuji_right/r_"+digit+"_tip_sensor_frame") for digit in ("thumb","index_finger")]
                        middle=.5*(tips[0].xpos+tips[1].xpos)
                        tip_offsets=None
                        if grip_trial.get("surface_wrist") and plant.tab is not None:
                            tip_offsets=plant.tab_contact_offsets(tips)
                            middle=middle+.5*(tip_offsets[0]+tip_offsets[1])
                        rows=plant.data.flexvert_xpos.reshape(-1,2,3)
                        dest=rows[-2].mean(axis=0)
                        if plant.tab is not None: dest=plant.data.geom_xpos[plant.tab].copy()
                        if grip_trial.get("park_at_handle") and park_offsets is None:
                            hold=d.body(endpoints[2])
                            R=hold.xmat.reshape(3,3)
                            park_offsets=[R.T@(p.xpos-hold.xpos) for p in (guide,*tips)]
                            park_rot=R.T@guide.xmat.reshape(3,3)
                        if grip_trial.get("present_lead") and handoff_anchor is None:
                            if press_streak>.08 and not plant.guide_pinch:
                                relative_error=middle-dest
                                presentation_shift+=.005*relative_error*min(1.,.035/max(1e-8,np.linalg.norm(relative_error)))
                                presentation_shift*=min(1.,.11/max(1e-8,np.linalg.norm(presentation_shift)))
                            wbc.palm_world_position_targets[endpoints[2]]+=presentation_shift
                        if grip_trial.get("predict_lead"):
                            still_held=plant.guide_pinch if grip_trial.get("reacquire_pinch") else plant.guide_hold>0
                            lead_contact_lost=0. if still_held else lead_contact_lost+.005
                            if lead_contact_lost>.035:
                                if pinch_local is not None and grip_trial.get("reacquire_pinch"):
                                    reopen_until=t+.08
                                    tab_axis=None
                                receiving_frame=None
                                pinch_local=None
                                pinch_depth.fill(0.)
                            if previous_lead is not None:
                                lead_velocity+=.35*((dest-previous_lead)/.005-lead_velocity)
                            previous_lead=dest.copy()
                            horizon=0. if plant.guide_pinch else .06
                            dest=dest+lead_velocity*min(horizon,.025/max(1.e-8,np.linalg.norm(lead_velocity)))
                        previous=wbc.palm_world_position_targets.get(guide_name,guide.xpos.copy())
                        if press_streak<=0:
                            receiver_enabled=False
                            if grip_trial.get("sync_receiver"): receiving_frame=None
                        elif press_streak>=(.15 if grip_trial.get("seated_sequence") else .08):
                            receiver_enabled=not grip_trial.get("seated_sequence") or spool_slip<4.2
                        if plant.pickup_rest and not grip_trial.get("docked_pickup") and (plant.rest_force>.005 or d.xpos[reel_body,2]-initial[reel+2]<.008): receiver_enabled=False
                        staged_transfer=grip_trial.get("stage_tab") and grip_trial.get("sync_receiver")
                        if staged_transfer:
                            receiver_approach=np.clip(receiver_approach+(.005/.30 if receiver_enabled else -.005/.20),0.,1.)
                            dest=dest+np.array([0.,0.,(.001*grip_trial.get("park_gap_mm",0.) or .008)*(1.-receiver_approach)])
                            lateral_standoff=grip_trial.get("park_arm_mm") or grip_trial.get("staged_standoff_mm") or grip_trial.get("radial_entry_mm")
                            if lateral_standoff:
                                outward=plant.data.geom_xpos[plant.tab]-d.xpos[reel_body]
                                outward=outward.copy();outward[2]=0.
                                dest+=.001*lateral_standoff*(1.-receiver_approach)*outward/max(1.e-8,np.linalg.norm(outward))
                        elif grip_trial.get("sync_receiver") and not receiver_enabled:
                            # Stage the open fingers beside the free end while A loads the pad.
                            dest=dest+np.array([0.,0.,.022])
                        pivot_correction=np.zeros(3)
                        if grip_trial.get("orient_tab") and plant.tab is not None and handoff_anchor is None and tray_lift is None:
                            wrist_R=guide.xmat.reshape(3,3)
                            if jaw_local is None:
                                jaw_local=wrist_R.T@(tips[1].xpos-tips[0].xpos)
                                jaw_local/=max(np.linalg.norm(jaw_local),1.e-8)
                                guide_rotation=wrist_R.copy()
                            span=guide_rotation@jaw_local
                            tab_R=plant.data.geom_xmat[plant.tab].reshape(3,3)
                            axis=2 if grip_trial.get("face_tab") else 1
                            target_axis=tab_R[:,axis]*np.sign(span@tab_R[:,axis])
                            cross=np.cross(span,target_axis)
                            angle=np.arctan2(np.linalg.norm(cross),span@target_axis)
                            change=Rotation.from_rotvec(cross*(min(.005,angle)/max(1.e-8,np.linalg.norm(cross))))
                            desired=change.as_matrix()@guide_rotation
                            error=Rotation.from_matrix(desired@wrist_R.T).as_rotvec()
                            rel=Rotation.from_rotvec(error*min(1.,.22/max(1e-8,np.linalg.norm(error))))
                            guide_rotation=rel.as_matrix()@wrist_R
                            wbc.palm_world_rotation_targets[guide_name]=guide_rotation
                            pivot_correction=(np.eye(3)-rel.as_matrix())@(middle-guide.xpos)
                        delta=guide.xpos+dest-middle+pivot_correction-previous
                        max_step=.0014 if grip_trial.get("predict_lead") else .00045
                        wbc.palm_world_position_targets[guide_name]=previous+delta*min(1.,max_step/max(1.e-8,np.linalg.norm(delta)))
                        if grip_trial.get("hold_tail") and plant.guide_hold>=.015 and receiving_frame is None and (receiver_enabled or not grip_trial.get("sync_receiver")):
                            receiving_frame=(guide.xpos-d.xpos[reel_body]).copy()
                        if receiving_frame is not None:
                            wbc.palm_world_position_targets[guide_name]=d.xpos[reel_body]+receiving_frame
                        straddle_goals=None
                        if grip_trial.get("repair_pinch") and repair_stage is None and plant.guide_hold>=.005 and not plant.guide_pinch and press_streak>.08:
                            repair_stage=0
                            repair_started=t
                            frame=plant.data.geom_xmat[plant.tab].reshape(3,3)
                            local=frame.T@(plant.guide_points[0]-plant.data.geom_xpos[plant.tab])
                            repair_axis=int(np.argmax(np.abs(frame.T@plant.guide_normals[0])))
                            # Keep the tab's free edge available for the index to pass around.
                            if repair_axis==0: repair_axis=1
                            straddle_side=-1. if local[repair_axis]>0 else 1.
                        if straddle_fingers and plant.tab is not None and receiver_enabled and handoff_anchor is None and tray_lift is None and (not grip_trial.get("repair_pinch") or repair_stage is not None):
                            tab_pos=plant.data.geom_xpos[plant.tab].copy()
                            tab_rot=plant.data.geom_xmat[plant.tab].reshape(3,3)
                            axis=repair_axis if repair_stage is not None else (2 if grip_trial.get("face_tab") else 1)
                            jaw=tab_rot[:,axis]
                            if straddle_side is None:
                                straddle_side=1. if jaw@(tips[1].xpos-tips[0].xpos)>=0 else -1.
                            jaw=jaw*straddle_side
                            tangent=tab_rot[:,0]
                            half=plant.model.geom_size[plant.tab,axis]
                            contacts=[]
                            for sign,(group,clouds) in zip((-1.,1.),straddle_fingers):
                                face_point=tab_pos+sign*half*jaw
                                nearest=None
                                for g,vertices in clouds:
                                    R=d.geom_xmat[g].reshape(3,3)
                                    local=R.T@(face_point-d.geom_xpos[g])
                                    dist=np.sum((vertices-local)**2,axis=1)
                                    idx=np.argmin(dist)
                                    if nearest is None or dist[idx]<nearest[0]:
                                        nearest=(dist[idx],g,d.geom_xpos[g]+R@vertices[idx])
                                contacts.append(nearest[1:])
                            outside=all(sign*(point-tab_pos)@jaw>=half-.001 for sign,(_,point) in zip((-1.,1.),contacts))
                            if outside and straddle_ready is None: straddle_ready=t
                            slide=0. if straddle_ready is None else np.clip((t-straddle_ready)/.20,0.,1.)
                            lift_off=(1.-slide)*(.014*tangent)
                            aperture=half+.004-.0048*slide
                            straddle_goals=[(g,point,tab_pos+lift_off+sign*aperture*jaw) for sign,(g,point) in zip((-1.,1.),contacts)]
                            if grip_trial.get("tracked_pinch"):
                                for k,(sign,(geom,point)) in enumerate(zip((-1.,1.),contacts)):
                                    relative=point-tab_pos
                                    axial=sign*(relative@jaw)
                                    edge=relative@tangent
                                    if plant.guide_load[k]>.06 and axial>0.:
                                        goal=point+sign*jaw*np.clip(.0009*(plant.guide_load[k]-.7),-.0008,.0006)
                                    elif axial<half+.001 and edge<.012 and not outside:
                                        goal=tab_pos+.014*tangent+(relative@jaw)*jaw
                                    elif axial<half+.001 and not outside:
                                        goal=tab_pos+.014*tangent+sign*(half+.002)*jaw
                                    else:
                                        goal=tab_pos+sign*(half-.0005)*jaw
                                    straddle_goals[k]=(geom,point,goal)
                            if repair_stage is not None:
                                index_contact=contacts[1][1]-tab_pos
                                if repair_stage==0 and index_contact@tangent>.013: repair_stage=1
                                if repair_stage==1 and index_contact@jaw>=half+.0005: repair_stage=2
                                index_target=tab_pos+(max(.017,index_contact@tangent) if repair_stage<2 else 0.)*tangent
                                index_target+=jaw*(index_contact@jaw if repair_stage==0 else half+(.003 if repair_stage==1 else -.0006))
                                straddle_goals=[(*contacts[0],tab_pos-jaw*(half-.0006)),(*contacts[1],index_target)]
                            error=np.mean([target-point for _,point,target in straddle_goals],axis=0)
                            limit=.003 if repair_stage is not None else .025
                            wbc.palm_world_position_targets[guide_name]=guide.xpos+np.clip(error,-limit,limit)
                            if grip_trial.get("contact_pivot") and (plant.guide_load>.08).sum()==1:
                                # Use the measured contact as the center of wrist rotation.
                                held=int(np.argmax(plant.guide_load))
                                anchor=plant.guide_points[held]
                                _,other,goal=straddle_goals[1-held]
                                lever=other-anchor
                                rotvec=np.cross(lever,goal-other)/max(.0001,lever@lever)
                                rotvec*=min(1.,.08/max(1.e-8,np.linalg.norm(rotvec)))
                                turn=Rotation.from_rotvec(rotvec)
                                correction=straddle_goals[held][2]-contacts[held][1]
                                correction*=min(1.,.001/max(1.e-8,np.linalg.norm(correction)))
                                wbc.palm_world_position_targets[guide_name]=anchor+turn.apply(guide.xpos-anchor)+correction
                                wbc.palm_world_rotation_targets[guide_name]=turn.as_matrix()@guide.xmat.reshape(3,3)
                        elif not receiver_enabled: straddle_ready=None
                        if grip_trial.get("reach_tail"):
                            # Keep the registered loaded palm stationary while B turns to reach the strip.
                            jac_mid=np.zeros((3,m.nv))
                            for tip in tips:
                                jac=np.zeros_like(jac_mid)
                                mujoco.mj_jacBody(m,d,jac,None,tip.id)
                                jac_mid+=.5*jac
                            jp=np.zeros_like(jac_mid); jr=np.zeros_like(jac_mid)
                            mujoco.mj_jacBody(m,d,jp,jr,carrier_wrist)
                            J=np.vstack((jac_mid[:,reach_v],3*jp[:,reach_v],.3*jr[:,reach_v]))
                            err=np.r_[np.clip(dest-middle,-.035,.035),np.zeros(6)]
                            dq=J.T@np.linalg.solve(J@J.T+.0001*np.eye(9),err)
                            wbc.qref[reach_q]=np.clip(d.qpos[reach_q]+np.clip(dq,-.08,.08),*m.jnt_range[reach_joints].T)
                            wbc.palm_position_weights[2]=4000.
                        if np.linalg.norm(dest-middle)<(.20 if grip_trial.get("reach_tail") else .05):
                            closing=tips[1].xpos-tips[0].xpos
                            closing/=max(np.linalg.norm(closing),1.e-8)
                            if plant.tab is not None:
                                normal=plant.data.geom_xmat[plant.tab].reshape(3,3)[:,2]
                                closing=normal if normal@closing>=0 else -normal
                            gap=max(.0008,min(.027,.18*np.linalg.norm(dest-middle)))
                            if plant.tab is not None and grip_trial.get("edge_pinch"):
                                tab_frame=plant.data.geom_xmat[plant.tab].reshape(3,3)
                                if grip_trial.get("face_tab"):
                                    if tab_axis is None: tab_axis=(2,1. if (tips[1].xpos-tips[0].xpos)@tab_frame[:,2]>=0 else -1.)
                                if tab_axis is None:
                                    projection=tab_frame[:,:2].T@(tips[1].xpos-tips[0].xpos)
                                    axis=1 if grip_trial.get("stage_tab") else int(np.argmax(np.abs(projection)))
                                    tab_axis=(axis,1. if projection[axis]>=0 else -1.)
                                axis,side=tab_axis
                                closing=side*tab_frame[:,axis]
                                gap=.009+min(.008,.35*np.linalg.norm(dest-middle))
                                if grip_trial.get("surface_wrist"):
                                    along=closing@ (dest-middle)
                                    off_axis=np.linalg.norm(dest-middle-along*closing)
                                    gap=.008+np.clip(off_axis-.012,0.,.009)
                                if grip_trial.get("face_tab"):
                                    lateral=dest-middle-closing*((dest-middle)@closing)
                                    gap=.002+np.clip(np.linalg.norm(lateral)-.004,0.,.012)
                                else: dest=dest+normal*np.sign(normal[2])*.002
                            if staged_transfer: gap=max(gap,.018-(.016 if grip_trial.get("face_tab") else .009)*receiver_approach)
                            elif grip_trial.get("sync_receiver") and not receiver_enabled: gap=max(gap,.018)
                            if t<reopen_until: gap=max(gap,.009+.009*(reopen_until-t)/.08)
                            offsets=tip_offsets if tip_offsets is not None else (plant.tab_contact_offsets(tips) if grip_trial.get("surface_pinch") and plant.tab is not None else (0.,0.))
                            for sign,tip,offset in zip((-1.,1.),tips,offsets):
                                target_tip=dest+sign*gap*closing-offset
                                wbc.tip_position_targets[m.body(tip.id).name]=target_tip
                                if grip_trial.get("edge_pinch"): edge_targets[tip.id]=target_tip
                        elif grip_trial.get("predict_lead"):
                            edge_targets.clear()
                            tab_axis=None
                            for tip in tips:
                                wbc.tip_position_targets.pop(m.body(tip.id).name,None)
                        if park_offsets is not None and handoff_anchor is None and tray_lift is None:
                            hold=d.body(endpoints[2])
                            R=hold.xmat.reshape(3,3)
                            park_blend=np.clip(park_blend+(.005/.75 if receiver_enabled else -.005/.5),0.,1.)
                            u=park_blend**2*(3.-2.*park_blend)
                            outward=plant.data.geom_xpos[plant.tab]-d.xpos[reel_body]
                            outward/=max(np.linalg.norm(outward),1.e-8)
                            excursion=.024*4.*u*(1.-u)*outward
                            parked_wrist=hold.xpos+R@park_offsets[0]
                            wbc.palm_world_position_targets[guide_name]=(1.-u)*parked_wrist+u*wbc.palm_world_position_targets[guide_name]+excursion
                            if u<1.: wbc.palm_world_rotation_targets[guide_name]=R@park_rot
                            for tip,local in zip(tips,park_offsets[1:]):
                                name=m.body(tip.id).name
                                parked_tip=hold.xpos+R@local
                                approach=wbc.tip_position_targets.get(name,tip.xpos)
                                goal=(1.-u)*parked_tip+u*approach+excursion
                                wbc.tip_position_targets[name]=goal
                                edge_targets[tip.id]=goal
                        if grip_trial.get("wait_outside") and handoff_anchor is None and tray_lift is None:
                            if waiting_pose is None:
                                waiting_pose=[p.xpos.copy() for p in (guide,*tips)]
                                waiting_rot=guide.xmat.reshape(3,3).copy()
                                waiting_joints=d.qpos[wbc.act_qadr[index_motors]].copy()
                            u=np.clip((press_streak-.08)/.32,0.,1.)
                            wait_weight=1-u*u*(3-2*u)
                            if wait_weight>0:
                                for obj,rest in zip((guide,*tips),waiting_pose):
                                    targets=wbc.palm_world_position_targets if obj.id==guide.id else wbc.tip_position_targets
                                    goal=(1-wait_weight)*targets.get(obj.name,obj.xpos)+wait_weight*rest
                                    targets[obj.name]=goal
                                    if obj.id!=guide.id: edge_targets[obj.id]=goal
                                if u==0: wbc.palm_world_rotation_targets[guide_name]=waiting_rot.copy()
                    if tactile:
                        for name,p_local in tip_refs.items():
                            wbc.tip_position_targets[name]=d.geom_xpos[pad]+d.geom_xmat[pad].reshape(3,3)@p_local
                            if restore:
                                attached=d.xpos[wrist]+d.xmat[wrist].reshape(3,3)@(center_local+pad_rot_local@p_local)
                                offset=attached-wbc.tip_position_targets[name]
                                wbc.tip_position_targets[name]+=offset*min(1.,.004/max(1.e-8,np.linalg.norm(offset)))
                        target_fk.qpos[q]=target
                        mujoco.mj_kinematics(m,target_fk)
                        R=target_fk.xmat[wrist].reshape(3,3)
                        adr=m.joint("dressing_pad_free").qposadr[0]
                        wbc.qref[adr:adr+3]=target_fk.xpos[wrist]+R@center_local
                        if grip_trial and grip_trial.get("patch_offset_mm") is not None and phase>.55:
                            normal=d.geom_xmat[arm].reshape(3,3)@np.r_[skin_point[:2],0.]
                            normal/=np.linalg.norm(normal)
                            patch=d.geom_xpos[arm]+d.geom_xmat[arm].reshape(3,3)@skin_point
                            margin=.065*np.clip((.95-phase)/.24,0.,1.)
                            padR=d.geom_xmat[pad].reshape(3,3)
                            if grip_trial.get("surface_align"):
                                desired_normal=normal if normal@padR[:,2]>0 else -normal
                                cross=np.cross(padR[:,2],desired_normal)
                                angle=np.arctan2(np.linalg.norm(cross),padR[:,2]@desired_normal)
                                fraction=np.clip((phase-.55)/.25,0.,1.)
                                corr=Rotation.from_rotvec(cross/max(1.e-8,np.linalg.norm(cross))*min(angle,.5)*fraction)
                                wbc.palm_world_rotation_targets[m.body(wrist).name]=corr.as_matrix()@d.xmat[wrist].reshape(3,3)
                                wbc.palm_rotation_weights[1]=80.
                            desired=patch+normal*(margin+m.geom_size[pad,2])-padR[:,0]*grip_trial["patch_offset_mm"]*.001
                            nominal=target_fk.xpos[wrist]+R@center_local
                            blend=np.clip((phase-.55)/.35,0.,1.)
                            center_goal=nominal+blend*(desired-nominal)
                            wrist_goal=center_goal-(d.geom_xpos[pad]-d.xpos[wrist])
                            if grip_trial.get("seat_patch") and phase>.90:
                                points=np.zeros(6)
                                current_gap=mujoco.mj_geomDistance(m,d,arm,pad,.1,points)
                                if current_gap<.006:
                                    axis=d.geom_xmat[arm].reshape(3,3)[:,2]
                                    r=points[:3]-d.geom_xpos[arm]
                                    r-=axis*(r@axis)
                                    if np.linalg.norm(r)>1.e-5:
                                        r/=np.linalg.norm(r)
                                        step_angle=np.arctan2(axis@np.cross(r,normal),r@normal)
                                        turn=Rotation.from_rotvec(axis*np.clip(step_angle,-.20,.20))
                                        axial=np.clip((patch-points[:3])@axis,-.015,.015)
                                        wrist_goal=points[:3]+turn.apply(d.xpos[wrist]-points[:3])+axial*axis
                                        wrist_goal+=m.geom_size[arm,0]*(turn.apply(r)-r)-r*max(0.,min(.004,current_gap+.0002))
                                        wbc.palm_world_rotation_targets[m.body(wrist).name]=turn.as_matrix()@d.xmat[wrist].reshape(3,3)
                                        wbc.palm_rotation_weights[1]=30.
                            if grip_trial.get("pressure_servo") and phase>.95:
                                local_mark,separation,_=skin_in_pad(m,d,skin_point)
                                if np.all(np.abs(local_mark[:2])<=m.geom_size[pad,:2]):
                                    rate=np.clip(.7*(separation-.0003)+.015*(.10-skin_load),-.004,.006)
                                    normal_trim=np.clip(normal_trim+.005*rate,-.003,.012)
                                    if skin_load>.6: normal_trim=max(-.003,normal_trim-.0001)
                                    wrist_goal+=np.sign(local_mark[2])*padR[:,2]*normal_trim
                            if grip_trial.get("seating_feedback") and phase>.98 and parked is None:
                                marker=padR.T@(patch-d.geom_xpos[pad])
                                target=np.array([.001*grip_trial["patch_offset_mm"],0.,np.sign(marker[2])*m.geom_size[pad,2]])
                                error=padR@(marker-target)
                                # Stop pushing further into the arm when contact carries the dressing.
                                if skin_load>.25 and error@normal<0: error-=normal*(error@normal)
                                change=.005*np.clip(error,-.012,.012)
                                if skin_load>.45: change+=.005*min(.012,.012*(skin_load-.45))*normal
                                seating_trim=np.clip(seating_trim+change,-.028,.028)
                                wrist_goal+=seating_trim
                            if grip_trial.get("roll_down") and phase>.98 and skin_load>.015 and parked is None:
                                points=np.zeros(6)
                                gap=mujoco.mj_geomDistance(m,d,arm,pad,.10,points)
                                if gap<.002:
                                    surface=normal*np.sign(normal@padR[:,2])
                                    axis=np.cross(padR[:,2],surface)
                                    ang=np.arctan2(np.linalg.norm(axis),np.clip(padR[:,2]@surface,-1.,1.))
                                    turn=Rotation.from_rotvec(axis/max(np.linalg.norm(axis),1.e-8)*min(.35,ang))
                                    pivot=points[3:]
                                    wrist_goal+=turn.apply(d.xpos[wrist]-pivot)-(d.xpos[wrist]-pivot)
                                    wbc.palm_world_rotation_targets[m.body(wrist).name]=turn.as_matrix()@d.xmat[wrist].reshape(3,3)
                                    wbc.palm_rotation_weights[1]=80.
                            previous=wbc.palm_world_position_targets.get(m.body(wrist).name,target_fk.xpos[wrist])
                            delta=wrist_goal-previous
                            wbc.palm_world_position_targets[m.body(wrist).name]=previous+delta*min(1.,.0012/max(np.linalg.norm(delta),1.e-8))
                            wbc.qref[adr:adr+3]=center_goal
                        mujoco.mju_mat2Quat(wbc.qref[adr+3:adr+7],(R@pad_rot_local).ravel())
                        wbc.dressing_lift_min_n=.12 if min(last_digits)>.05 else None
                        if grip_trial and grip_trial.get("park_on_press") and press and press_streak>=.005 and parked is None:
                            basis=d.geom_xmat[arm].reshape(3,3)
                            parked=(basis.T@(d.xpos[wrist]-d.geom_xpos[arm]),basis.T@d.xmat[wrist].reshape(3,3),d.qpos[q].copy())
                            parked_patch=skin_in_pad(m,d,skin_point)[0].copy()
                            if grip_trial.get("anchor_gain"):
                                upper=press[2][1-press[1]][0]
                                for body in (upper,m.geom_bodyid[pad]):
                                    support_targets[body]=basis.T@(d.xpos[body]-d.geom_xpos[arm])
                            normal_trim=0.
                        if parked is not None:
                            basis=d.geom_xmat[arm].reshape(3,3)
                            outward=basis@np.r_[skin_point[:2],0.]
                            outward/=np.linalg.norm(outward)
                            normal_trim=np.clip(normal_trim+.005*np.clip((skin_load-.2)*.008,-.003,.012),-.002,.009)
                            wbc.qref[q]=parked[2]
                            wbc.qref[adr:adr+7]=d.qpos[adr:adr+7]
                            wbc.palm_world_position_targets[m.body(wrist).name]=d.geom_xpos[arm]+basis@parked[0]+outward*normal_trim
                            if grip_trial.get("marked_press"):
                                local_mark,sep,_=skin_in_pad(m,d,skin_point)
                                offset=d.geom_xmat[pad].reshape(3,3)[:,:2]@(local_mark[:2]-parked_patch[:2])
                                offset-=outward*(outward@offset)
                                normal_error=np.clip(.00025-sep,-.003,.001)
                                parked_adjustment+=.005*np.clip(2.*offset+outward*(2.*normal_error+.006*(skin_load-.30)),-.008,.008)
                                parked_adjustment=np.clip(parked_adjustment,-.020,.020)
                                wbc.palm_world_position_targets[m.body(wrist).name]+=parked_adjustment+np.clip(.5*offset,-.003,.003)
                            if grip_trial.get("patch_follow"):
                                local,_,_=skin_in_pad(m,d,skin_point)
                                pad_basis=d.geom_xmat[pad].reshape(3,3)
                                delta=pad_basis@(local-parked_patch)
                                if skin_load>.45:
                                    delta-=outward*min(0.,delta@outward)
                                    delta+=outward*min(.008,.006*(skin_load-.45))
                                parked_adjustment=np.clip(parked_adjustment+.005*np.clip(delta,-.01,.01),-.018,.018)
                                wbc.palm_world_position_targets[m.body(wrist).name]+=parked_adjustment+np.clip(delta,-.006,.006)
                            wbc.palm_world_rotation_targets[m.body(wrist).name]=basis@parked[1]
                            wbc.dressing_lift_min_n=None
                            wbc.dressing_up_force_goal_n=None
                            for body,pt in support_targets.items():
                                name=m.body(body).name
                                wbc.tip_reference_body_ids[name]=m.geom_bodyid[arm]
                                wbc.tip_position_targets[name]=d.geom_xpos[arm]+basis@pt
                                if grip_trial.get("tracked_pinch") and grip_trial.get("marked_press"):
                                    # Keep the loaded finger targets consistent with the wrist
                                    # correction. The dressing moves tangentially as the arm settles.
                                    wbc.tip_position_targets[name]+=parked_adjustment+np.clip(.5*offset,-.003,.003)
                        if press and grip_trial.get("grip_slip_feedback"):
                            wbc.dressing_lift_min_n=None
                            wbc.dressing_up_force_goal_n=None
                            if grip_trial.get("press_tip_tracking"):
                                start,_,goals=press
                                fraction=np.clip((t-start)/.45,0.,1.)
                                for body,_,p0,p1 in goals:
                                    local=p0+fraction*(p1-p0)
                                    name=m.body(body).name
                                    wbc.tip_position_targets[name]=d.geom_xpos[pad]+d.geom_xmat[pad].reshape(3,3)@local
                    if grip_trial and grip_trial.get("wound_guide") and phase>.95:
                        local,gap,_=skin_in_pad(m,d,skin_point)
                        frame=d.geom_xmat[pad].reshape(3,3)
                        half=m.geom_size[pad]
                        nearest=local.copy()
                        nearest[:2]=np.clip(local[:2],-.8*half[:2],.8*half[:2])
                        nearest[2]=np.copysign(half[2],local[2])
                        toward=np.copysign(1.,local[2])*frame[:,2]
                        error=frame@(local-nearest)
                        rate=1.2*error+toward*.025*(.18-skin_load)
                        wound_trim+=.005*rate*min(1.,.030/max(1.e-8,np.linalg.norm(rate)))
                        wound_trim*=min(1.,.032/max(1.e-8,np.linalg.norm(wound_trim)))
                        wbc.palm_world_position_targets[endpoints[1]]+=wound_trim
                        wbc.palm_position_weights[1]=3000.
                    if plant and grip_trial.get("surface_lock") and parked is not None:
                        # Keep the marked skin under the same patch as the loaded arm rotates and the pad creeps.
                        arm_frame=d.geom_xmat[arm].reshape(3,3)
                        normal=arm_frame@np.r_[skin_point[:2],0.]
                        normal/=np.linalg.norm(normal)
                        wound=d.geom_xpos[arm]+arm_frame@skin_point
                        pad_frame=d.geom_xmat[pad].reshape(3,3)
                        local=pad_frame.T@(wound-d.geom_xpos[pad])
                        lateral=pad_frame[:,:2]@(local[:2]-parked_patch[:2])
                        lateral-=normal*(normal@lateral)
                        clearance=abs(local[2])-m.geom_size[pad,2]
                        inward=np.clip(.8*(clearance-.0002)+.002*(.27-skin_load),-.002,.003)
                        velocity=1.6*lateral-inward*normal
                        surface_adjust+=.005*velocity*min(1.,.012/max(1e-9,np.linalg.norm(velocity)))
                        surface_adjust*=min(1.,.025/max(1e-9,np.linalg.norm(surface_adjust)))
                        wbc.palm_world_position_targets[endpoints[1]]+=surface_adjust
                        pad_normal=pad_frame[:,2]*np.sign(pad_frame[:,2]@normal)
                        axis=np.cross(pad_normal,normal)
                        turn=Rotation.from_rotvec(.5*axis*min(1.,.12/max(1e-8,np.linalg.norm(axis))))
                        wrist_goal=wbc.palm_world_position_targets[endpoints[1]]
                        wbc.palm_world_position_targets[endpoints[1]]=wound+turn.apply(wrist_goal-wound)
                        wbc.palm_world_rotation_targets[endpoints[1]]=turn.as_matrix()@wbc.palm_world_rotation_targets[endpoints[1]]
                    if plant and grip_trial.get("pivot_press") and parked is not None and press:
                        # Turn the dressing wrist about its loaded digit, leaving a lane for B's carrier.
                        frame=d.geom_xmat[arm].reshape(3,3)
                        normal=frame@np.r_[skin_point[:2],0.]
                        normal/=max(1.e-8,np.linalg.norm(normal))
                        fingertip=press[2][1-press[1]][0]
                        position=wbc.palm_world_position_targets[endpoints[1]]
                        if pad_pivot is None and press_streak>=.06:
                            origin=d.xpos[fingertip].copy()
                            options=[]
                            for sign in (1.,-1.):
                                turn=Rotation.from_rotvec(sign*.42*normal)
                                predicted=origin+turn.apply(d.body("g1_a/wuji_right/r_middle_finger_proximal_abd").xpos-origin)
                                options.append((np.linalg.norm(predicted-d.body("g1_b/wuji_left/l_thumb_distal").xpos),sign))
                            pad_pivot=(frame.T@(origin-d.geom_xpos[arm]),max(options)[1])
                        if pad_pivot is not None:
                            advance=.00075 if press_streak>0 and skin_load>.1 else -.00035
                            pad_pivot_angle=np.clip(pad_pivot_angle+advance,0.,.42)
                            turn=Rotation.from_rotvec(pad_pivot[1]*pad_pivot_angle*normal)
                            origin=d.geom_xpos[arm]+frame@pad_pivot[0]
                            wbc.palm_world_position_targets[endpoints[1]]=origin+turn.apply(position-origin)
                            wbc.palm_world_rotation_targets[endpoints[1]]=turn.as_matrix()@frame@parked[1]
                            wbc.tip_reference_body_ids[m.body(fingertip).name]=m.geom_bodyid[arm]
                            wbc.tip_position_targets[m.body(fingertip).name]=origin
                    if plant and grip_trial.get("bedside_wrap"):
                        basis=d.geom_xmat[arm].reshape(3,3)
                        receiver=d.body(endpoints[3])
                        tail=plant.data.flexvert_xpos[-2:].mean(axis=0)
                        if grip_trial.get("lift_tail") and handoff_anchor is None:
                            if tray_lift is None and plant.pinch_streak>=.008 and press_streak>=.08 and plant.opposed and spool_slip<4.7:
                                fingers=[a for a in wbc.hand_indices if m.joint(m.actuator_trnid[a,0]).name.startswith(("g1_b/wuji_right/r_thumb_","g1_b/wuji_right/r_index_finger_"))]
                                if len(fingers)!=8: raise ValueError("Incomplete lifting grasp motor mapping")
                                tray_lift=dict(t=t,origin=[d.body(name).xpos.copy() for name in endpoints[2:4]],
                                              rot=[d.body(name).xmat.reshape(3,3).copy() for name in endpoints[2:4]],
                                              tip_height=float(tail[2]),motors=fingers,
                                              deflection=(d.ctrl[fingers]-d.qpos[wbc.act_qadr[fingers]]).copy(),commands=d.ctrl[fingers].copy(),shelf_load=float(plant.cloth_fixture_n))
                                if grip_trial.get("track_tail_frame"):
                                    names=endpoints[2:4]
                                    tray_lift["origin"]=[wbc.palm_world_position_targets.get(n,d.body(n).xpos).copy() for n in names]
                                    tray_lift["rot"]=[wbc.palm_world_rotation_targets.get(n,d.body(n).xmat.reshape(3,3)).copy() for n in names]
                                    if grip_trial.get("seated_lift"):
                                        tray_lift["origin"]=[d.body(n).xpos.copy() for n in names]
                                        tray_lift["rot"]=[d.body(n).xmat.reshape(3,3).copy() for n in names]
                                    tab_R=plant.data.geom_xmat[plant.tab].reshape(3,3)
                                    if grip_trial.get("carry_patch"):
                                        tray_lift["pad_in_palm"]=(plant.guide_points-guide.xpos)@guide.xmat.reshape(3,3)
                                    tray_lift["material_points"]=(plant.guide_points-plant.data.geom_xpos[plant.tab])@tab_R
                                    tray_lift["material_normals"]=plant.guide_normals@tab_R
                                    tray_lift["tab_origin"]=plant.data.geom_xpos[plant.tab].copy()
                                    tray_lift["tab_frame"]=tab_R.copy()
                                    tray_lift["force_integral"]=np.zeros(2)
                                    tray_lift["extra_normal"]=np.zeros(2)
                                    if grip_trial.get("patch_lift"):
                                        tray_lift["patches"]=[]
                                        for _,g,elem,vertex,pos,norm in plant.digit_patch:
                                            body=plant.data.body(plant.body_names[g])
                                            patch=plant.patch_frame(elem,vertex)
                                            if patch is None:
                                                tray_lift["patches"].append(None)
                                                continue
                                            center,axes=patch
                                            tray_lift["patches"].append((body.name,body.xmat.reshape(3,3).T@(pos-body.xpos),
                                                elem,vertex,axes.T@(pos-center),axes.T@norm))
                                last_lift_contact=t
                                lift_attempts+=1
                                if first_lift is None: first_lift=(t,float(plant.cloth_fixture_n))
                                guide=d.body(endpoints[3])
                                tips=[d.body("g1_b/wuji_right/r_"+digit+"_tip_sensor_frame") for digit in ("thumb","index_finger")]
                                tray_lift["local_tips"]=[guide.xmat.reshape(3,3).T@(tip.xpos-guide.xpos) for tip in tips]
                                if grip_trial.get("lift_reference"):
                                    tray_lift["carry_posture"]=d.qpos[entry_q].copy()
                                tray_lift["preload"]=np.zeros(2)
                                if grip_trial.get("contact_lift"):
                                    tray_lift["normal_local"]=guide.xmat.reshape(3,3).T@plant.guide_normals.T
                                    tray_lift["digit_local"]=[tip.xmat.reshape(3,3).T@(point-tip.xpos) for tip,point in zip(tips,plant.guide_points)]
                            if tray_lift is not None and grip_trial.get("lift_grip"):
                                if plant.guide_hold>0: last_lift_contact=t
                                if t-last_lift_contact>.12:
                                    tray_lift=None
                                    lift_clock=0.
                            if tray_lift is not None:
                                if grip_trial.get("qualify_pinch"):
                                    ready=(plant.guide_pinch and min(plant.guide_load)>.35 and press_streak>0
                                           and plant.opposed and max(handle_slip,spool_slip)<4.7)
                                    stable_time=tray_lift.get("qualified_load_s",0.)+.005 if ready else 0.
                                    tray_lift["qualified_load_s"]=stable_time
                                    if stable_time>=.040: tray_lift["qualified"]=True
                                secured=not grip_trial.get("surface_lift") or (plant.guide_pinch and min(plant.guide_load)>.12)
                                if grip_trial.get("settle_pinch"):
                                    loaded=plant.guide_pinch and min(plant.guide_load)>.12
                                    stable=tray_lift.get("stable_load_s",0.)+.005 if loaded else 0.
                                    tray_lift["stable_load_s"]=stable
                                    secured=secured and stable>=.040
                                lift_margin=1.
                                if grip_trial.get("tension_lift"):
                                    current_slip=max(handle_slip,spool_slip)
                                    slip_rate=(current_slip-tray_lift.get("previous_slip",current_slip))/.005
                                    tray_lift["previous_slip"]=current_slip
                                    predicted=current_slip+.06*max(0.,slip_rate)
                                    lift_margin=np.clip((4.65-predicted)/.85,0.,1.)
                                    secured=secured and plant.guide_pinch
                                if grip_trial.get("seated_lift"):
                                    secured=secured and plant.guide_pinch and min(plant.guide_load)>.08 and plant.support>.5
                                    lift_margin*=np.clip((t-tray_lift["t"])/.12,0.,1.)*np.clip((4.8-max(spool_slip,handle_slip))/.9,0.,1.)
                                if press_streak>0 and plant.guide_hold>0 and plant.opposed and spool_slip<4.8 and secured:
                                    lift_rate=1./.95
                                    if grip_trial.get("load_paced_peel"):
                                        # Advance together only while both measured pinch forces carry the strip.
                                        limiting_load=min(plant.guide_load)
                                        margin=min(np.clip((limiting_load-.10)/.12,0.,1.),np.clip((4.8-spool_slip)/1.5,0.,1.))
                                        lift_rate=3.2*margin
                                    if grip_trial.get("settle_pinch"):
                                        lift_rate*=np.clip((stable-.040)/.10,0.,1.)
                                    lift_clock=min(1.,lift_clock+.005*lift_rate*lift_margin)
                                    peak_lift_clock=max(peak_lift_clock,lift_clock)
                                height=.035*lift_clock**2*(3.-2.*lift_clock)
                                if grip_trial.get("contact_lift"):
                                    height=.035*lift_clock
                                lift_peak=max(lift_peak,float(tail[2]-tray_lift["tip_height"]))
                                for k,name in enumerate(endpoints[2:4]):
                                    wbc.palm_world_position_targets[name]=tray_lift["origin"][k]+np.r_[0.,0.,height]
                                    wbc.palm_world_rotation_targets[name]=tray_lift["rot"][k]
                                if grip_trial.get("peel_pickup"):
                                    # Move both hands away from the resting portion of the strip, peeling it off the tray.
                                    far_end=plant.data.flexvert_xpos[:2].mean(axis=0)
                                    peel=tail-far_end;peel[2]=0.
                                    peel/=max(1.e-8,np.linalg.norm(peel))
                                    for k,name in enumerate(endpoints[2:4]):
                                        wbc.palm_world_position_targets[name]+=height*(.7*peel+np.array([0.,0.,.3 if k==0 else 0.]))
                                if grip_trial.get("follow_pickup"):
                                    receiver=endpoints[3]
                                    rotation=plant.data.geom_xmat[plant.tab].reshape(3,3)@tray_lift["tab_frame"].T
                                    relative=tray_lift["origin"][1]-tray_lift["tab_origin"]
                                    target=plant.data.geom_xpos[plant.tab]+rotation@relative
                                    delta=target-wbc.palm_world_position_targets[receiver]
                                    # Follow lateral slip and upward recoil while keeping the upward transport target.
                                    delta[2]=max(0.,delta[2])
                                    wbc.palm_world_position_targets[receiver]+=.8*delta*min(1.,.025/max(np.linalg.norm(delta),1e-9))
                                if grip_trial.get("center_pinch") and tray_lift.get("patches"):
                                    errors=[]
                                    for grasp in tray_lift["patches"]:
                                        if grasp is None: continue
                                        link_name,contact_local,element,vertex,anchor,_=grasp
                                        patch=plant.patch_frame(element,vertex)
                                        if patch is None: continue
                                        patch_origin,axes=patch
                                        link=plant.data.body(link_name)
                                        errors.append(patch_origin+axes@anchor-link.xpos-link.xmat.reshape(3,3)@contact_local)
                                    if errors:
                                        # Both pads can slip together; preserve their aperture and correct the wrist in 3D.
                                        offset=tray_lift.get("wrist_offset",np.zeros(3))+.12*np.mean(errors,axis=0)
                                        offset*=min(1.,.018/max(np.linalg.norm(offset),1.e-8))
                                        if grip_trial.get("unload_tray"): offset[2]=max(0.,offset[2])
                                        tray_lift["wrist_offset"]=offset
                                        wbc.palm_world_position_targets[endpoints[3]]+=offset
                                if grip_trial.get("unload_tray"):
                                    # Relieve the remaining supported web using the carrying wrist while the
                                    # receiving wrist lifts the terminal. Stop advancing when either grasp slips.
                                    load=plant.cloth_fixture_n+plant.spool_support_n
                                    dz=.005*.012*np.clip(load/.5,0.,1.)*np.clip((4.8-spool_slip)/1.5,0.,1.)
                                    extra=tray_lift.get("unload_height",0.)
                                    if press_streak>0 and plant.guide_pinch and plant.opposed: extra=min(.018,extra+dz)
                                    tray_lift["unload_height"]=extra
                                    wbc.palm_world_position_targets[endpoints[2]][2]+=extra
                                if grip_trial.get("metered_pickup"):
                                    # Hold the carrier at its grasp pose until measured material travel takes up slack.
                                    actual=max(0.,float(tail[2]-tray_lift["tip_height"]))
                                    wbc.palm_world_position_targets[endpoints[2]]=tray_lift["origin"][0]+np.array([0.,0.,min(height,actual)])
                                    if grip_trial.get("peel_force") and grip_trial.get("unload_tray"):
                                        wbc.palm_world_position_targets[endpoints[2]][2]+=tray_lift["unload_height"]
                                    receiver=endpoints[3]
                                    wbc.palm_world_position_targets[receiver][2]=min(wbc.palm_world_position_targets[receiver][2],tray_lift["origin"][1][2]+actual+.004)
                                if grip_trial.get("web_takeup"):
                                    # Lift both wrists together while both measured grasps bear load.
                                    slide=max(spool_slip,handle_slip)
                                    speed=max(0.,(slide-tray_lift.get("takeup_slip",slide))/.005)
                                    tray_lift["takeup_slip"]=slide
                                    bearing=press_streak>0 and plant.support>.5 and plant.guide_pinch and plant.opposed and min(plant.guide_load)>.08
                                    dwell=tray_lift.get("takeup_dwell",0.)+.005 if bearing else 0.
                                    tray_lift["takeup_dwell"]=dwell
                                    if dwell>.06 and plant.cloth_fixture_n>.01:
                                        if "takeup_axis" not in tray_lift:
                                            toward=d.geom_xpos[arm]-tail
                                            toward[2]=0.
                                            axis,dist=plant.tray_exit(toward/max(.001,np.linalg.norm(toward)))
                                            tray_lift["takeup_axis"]=axis if dist>0 else np.zeros(3)
                                        margin=np.clip((4.6-slide-.050*speed)/1.2,0.,1.)
                                        tray_lift["takeup"]=min(.020,tray_lift.get("takeup",0.)+.005*.030*margin)
                                    for name in endpoints[2:4]:
                                        wbc.palm_world_position_targets[name]+=tray_lift.get("takeup",0.)*(np.array([0.,0.,1.])+.55*tray_lift.get("takeup_axis",np.zeros(3)))
                                if grip_trial.get("pivot_peel"):
                                    # Peel the upstream edge of the strip about the opposed grasp.
                                    if "peel_pivot" not in tray_lift:
                                        tray_lift["peel_pivot"]=plant.guide_points.mean(axis=0).copy()
                                        upstream=plant.data.flexvert_xpos[-8:-6].mean(axis=0)-tail
                                        peel_axis=np.cross(upstream,np.array([0.,0.,1.]))
                                        tray_lift["peel_axis"]=peel_axis/max(1.e-8,np.linalg.norm(peel_axis))
                                    margin=np.clip((4.65-max(handle_slip,spool_slip))/1.2,0.,1.)
                                    if plant.guide_pinch and plant.opposed and press_streak>0 and plant.support>.5 and plant.cloth_fixture_n>.01:
                                        angle=tray_lift.get("peel_angle",0.)+.005*.7*margin
                                        tray_lift["peel_angle"]=min(np.deg2rad(22.),angle)
                                    turn=Rotation.from_rotvec(tray_lift.get("peel_angle",0.)*tray_lift["peel_axis"]).as_matrix()
                                    radial=tray_lift["origin"][1]-tray_lift["peel_pivot"]
                                    wbc.palm_world_position_targets[endpoints[3]]+=turn@radial-radial
                                    wbc.palm_world_rotation_targets[endpoints[3]]=turn@tray_lift["rot"][1]
                                if grip_trial.get("extract_eyelet"):
                                    left=plant.data.geom("pickup_eyelet_left").xpos
                                    right=plant.data.geom("pickup_eyelet_right").xpos
                                    ring_center=.5*(left+right)
                                    pin=plant.data.geom("bedside_lead_shelf_eyelet_pin")
                                    if grip_trial.get("guided_pin"):
                                        threaded,clear=plant.pin_engagement()
                                        if "threaded_at_grip" not in tray_lift: tray_lift["threaded_at_grip"]=threaded
                                        if tray_lift["threaded_at_grip"] and clear and plant.guide_pinch:
                                            tray_lift["pin_release_seen"]=True
                                    if "ring_start" not in tray_lift:
                                        tray_lift["ring_start"]=ring_center.copy()
                                        tray_lift["pin_rise"]=0.
                                        tray_lift["pin_clear_blend"]=0.
                                    if not tray_lift.get("ring_above_pin"):
                                        rim_ids=[plant.model.geom("pickup_eyelet_"+part).id for part in ("left","right","front","back")]
                                        bottom=min(plant.data.geom_xpos[g,2]-np.abs(plant.data.geom_xmat[g].reshape(3,3)[2])@plant.model.geom_size[g] for g in rim_ids)
                                        tray_lift["ring_above_pin"]=bottom>pin.xpos[2]+plant.model.geom_size[pin.id,2]+.003
                                    if tray_lift.get("ring_above_pin"):
                                        tray_lift["pin_clear_blend"]=min(1.,tray_lift["pin_clear_blend"]+.005/.25)
                                    if press_streak>0 and plant.support>.5 and plant.opposed and plant.guide_pinch:
                                        margin=np.clip((4.8-max(spool_slip,handle_slip))/.9,0.,1.)
                                        tray_lift["pin_rise"]=min(.025,tray_lift["pin_rise"]+.005*.035*margin)
                                    horizontal=pin.xpos[:2]-ring_center[:2]
                                    horizontal*=min(1.,.002/max(1.e-8,np.linalg.norm(horizontal)))
                                    actual=max(0.,ring_center[2]-tray_lift["ring_start"][2])
                                    rise=min(tray_lift["pin_rise"],actual+.014)
                                    blend=tray_lift["pin_clear_blend"]
                                    if grip_trial.get("unload_pin"):
                                        # Move the reel toward the held terminal to relieve measured bearing
                                        # load on the parking pin before asking the fingers to lift the strip.
                                        if "slack_axis" not in tray_lift:
                                            axis_feed=ring_center-d.xpos[reel_body]
                                            axis_feed[2]=0.
                                            tray_lift["slack_axis"]=axis_feed/max(1.e-8,np.linalg.norm(axis_feed))
                                        bearing_load=plant.fixture_loads.get("bedside_lead_shelf_eyelet_pin",0.)
                                        if plant.guide_pinch and plant.opposed and press_streak>0 and plant.support>.5:
                                            feed_rate=.045*np.clip((bearing_load-.06)/.4,0.,1.)
                                            feed_rate*=np.clip((4.7-max(handle_slip,spool_slip))/.9,0.,1.)
                                            tray_lift["slack_feed"]=min(.028,tray_lift.get("slack_feed",0.)+.005*feed_rate)
                                    for k,name in enumerate(endpoints[2:4]):
                                        axial=tray_lift["origin"][k]+np.r_[k*horizontal,rise]
                                        if k==0 and grip_trial.get("unload_pin"):
                                            axial+=tray_lift.get("slack_feed",0.)*tray_lift["slack_axis"]
                                        wbc.palm_world_position_targets[name]=(1.-blend)*axial+blend*wbc.palm_world_position_targets[name]
                                if grip_trial.get("level_eyelet") and not tray_lift.get("ring_above_pin"):
                                    # Rotate about the eyelet center to avoid loading opposite edges of the hole.
                                    ring_rotation=plant.data.geom("pickup_eyelet_left").xmat.reshape(3,3)
                                    ring_normal=ring_rotation[:,2]
                                    axis_error=np.cross(ring_normal,np.array([0.,0.,1.]))
                                    angle_error=np.arctan2(np.linalg.norm(axis_error),ring_normal[2])
                                    turn_vector=axis_error*min(.25,angle_error)/max(1.e-8,np.linalg.norm(axis_error))
                                    previous=tray_lift.get("level_vector",np.zeros(3))
                                    diff=turn_vector-previous
                                    level=previous+diff*min(1.,.003/max(1.e-8,np.linalg.norm(diff)))
                                    tray_lift["level_vector"]=level
                                    turn=Rotation.from_rotvec(level).as_matrix()
                                    receiver=endpoints[3]
                                    radial=tray_lift["origin"][1]-tray_lift["ring_start"]
                                    wbc.palm_world_position_targets[receiver]+=(turn-np.eye(3))@radial
                                    wbc.palm_world_rotation_targets[receiver]=turn@tray_lift["rot"][1]
                                if grip_trial.get("clear_lead_transfer"):
                                    if grip_trial.get("tension_lift"):
                                        # Move the carrier toward the grasped end to yield under strip tension.
                                        feed=tail-d.xpos[reel_body]
                                        feed/=max(1.e-8,np.linalg.norm(feed))
                                        value=tray_lift.get("feed_relief",0.)
                                        speed=.022*(1.-lift_margin) if plant.opposed else 0.
                                        tray_lift["feed_relief"]=min(.012,value+.005*speed)
                                        wbc.palm_world_position_targets[endpoints[2]]+=tray_lift["feed_relief"]*feed
                                    if "transfer_direction" not in tray_lift and geometrically_clear>=.015:
                                        toward=d.geom_xpos[arm]+d.geom_xmat[arm].reshape(3,3)@skin_point-tail
                                        toward[2]=0.
                                        tray_lift["transfer_direction"]=toward/max(.001,np.linalg.norm(toward))
                                        tray_lift["transfer_travel"]=0.
                                        if grip_trial.get("peel_to_edge"):
                                            axis,distance=plant.tray_exit(tray_lift["transfer_direction"])
                                            tray_lift["exit_axis"]=axis
                                            tray_lift["exit_distance"]=distance
                                            tray_lift["exit_travel"]=0.
                                        if first_clear_transfer is None: first_clear_transfer=t
                                    if "transfer_direction" in tray_lift:
                                        loaded=plant.guide_pinch and plant.opposed and press_streak>0 and max(spool_slip,handle_slip)<4.7
                                        can_translate=True
                                        if grip_trial.get("lift_clear_web"):
                                            # Lift the center span before translating it across the tray lip.
                                            can_translate=plant.cloth_fixture_n<.01
                                            rise=tray_lift.get("span_rise",0.)
                                            if loaded and not can_translate:
                                                rise=min(.032,rise+.005*.018)
                                            tray_lift["span_rise"]=rise
                                            for name in endpoints[2:4]:
                                                wbc.palm_world_position_targets[name][2]+=rise
                                            if grip_trial.get("peel_to_edge"):
                                                if loaded and not can_translate:
                                                    tray_lift["exit_travel"]=min(tray_lift["exit_distance"],tray_lift["exit_travel"]+.005*.02)
                                                offset=tray_lift["exit_travel"]*tray_lift["exit_axis"]
                                                for name in endpoints[2:4]: wbc.palm_world_position_targets[name]+=offset
                                        if loaded and can_translate: tray_lift["transfer_travel"]=min(.04,tray_lift["transfer_travel"]+.005*.025)
                                        transport=tray_lift["transfer_travel"]*(tray_lift["transfer_direction"]+np.array([0.,0.,.45]))
                                        for name in endpoints[2:4]: wbc.palm_world_position_targets[name]+=transport
                                if grip_trial.get("qualify_pinch") and not tray_lift.get("qualified"):
                                    lift_clock=0.
                                    tray_lift["pin_rise"]=0.
                                    tray_lift["takeup"]=0.
                                    tray_lift["slack_feed"]=0.
                                    for palm_no,palm_name in enumerate(endpoints[2:4]):
                                        wbc.palm_world_position_targets[palm_name]=tray_lift["origin"][palm_no].copy()
                                        wbc.palm_world_rotation_targets[palm_name]=tray_lift["rot"][palm_no].copy()
                                for name in list(wbc.tip_position_targets):
                                    if name.startswith("g1_b/wuji_right/"): del wbc.tip_position_targets[name]
                        if grip_trial.get("stationary_carrier") and tray_lift is not None and not tray_lift.get("ring_above_pin") and handoff_anchor is None:
                            # The receiver lifts first. Do not elevate the heavy roll while
                            # the tail is pinned. Retain the measured carrier wrist pose.
                            wbc.palm_world_position_targets[endpoints[2]]=tray_lift["origin"][0].copy()
                            wbc.palm_world_rotation_targets[endpoints[2]]=tray_lift["rot"][0].copy()
                        if handoff_anchor is None and round(four_streak,9)>.080:
                            cross_section=skin_point.copy()
                            cross_section[:2]=0.
                            radial=basis.T@(d.xpos[reel_body]-d.geom_xpos[arm])-cross_section
                            radial[2]=0.
                            radial/=max(1e-8,np.linalg.norm(radial))
                            handoff_anchor=(cross_section,radial)
                            if grip_trial.get("handoff_snapshot"):
                                dest=Path(grip_trial["handoff_snapshot"])
                                mujoco.mj_saveModel(m,str(dest.with_suffix(".mjb")))
                                np.savez_compressed(dest.with_suffix(".npz"),qpos=d.qpos,qvel=d.qvel,axis=basis[:,2],
                                    arm_frame=basis,ring_center=d.geom_xpos[arm]+basis@cross_section,radial=radial,
                                    tail=tail,skin_radius=m.geom_size[arm,0],time_s=t)
                                if grip_trial.get("snapshot_only"):
                                    return dict(scope="Measured handoff snapshot, replay stopped before transport",conditional_grip_initialization=grip_trial,trials=[])
                            handoff_time=t
                            plant.track_delivery_orbit=True
                            for name in endpoints[2:4]:
                                transport_refs[name]=wbc.palm_world_position_targets.get(name,d.body(name).xpos).copy()
                                common_start[name]=transport_refs[name].copy()
                        if handoff_anchor is not None:
                            center,r=handoff_anchor
                            lead_goal=d.geom_xpos[arm]+basis@(center+(m.geom_size[arm,0]+.004)*r)
                            spool_goal=d.geom_xpos[arm]+basis@(center+grip_trial.get("orbit_radius",.10)*(np.cos(wrap_angle)*r+np.sin(wrap_angle)*np.cross([0,0,1],r)))
                            gap_to_lead=float(np.linalg.norm(lead_goal-tail))
                            if first_lead_gap is None: first_lead_gap=gap_to_lead
                            if grip_trial.get("plan_transfer") and paired_path is None:
                                from bedside_transfer_path import plan_transfer
                                options=[]
                                angles=((0.,-5.,5.,-15.,15.,-35.,35.,-65.,65.,100.,-100.,165.) if grip_trial.get("contact_path") else None)
                                for angle in (angles or ((0.,45.,-45.,90.,-90.,135.,-135.,180.) if grip_trial.get("choose_seam") else (0.,))):
                                    direction=Rotation.from_rotvec(np.deg2rad(angle)*np.array([0.,0.,1.])).apply(r)
                                    site=d.geom_xpos[arm]+basis@(center+(m.geom_size[arm,0]+.004)*direction)
                                    carrier_delta=None
                                    if grip_trial.get("split_feed"):
                                        reel_site=d.geom_xpos[arm]+basis@(center+grip_trial.get("orbit_radius",.10)*direction)
                                        carrier_delta=reel_site-d.xpos[reel_body]
                                    if grip_trial.get("contact_path"):
                                        from contact_transfer_path import plan_contact_transfer
                                        reel_site=d.geom_xpos[arm]+basis@(center+grip_trial.get("orbit_radius",.10)*direction)
                                        candidate=plan_contact_transfer(m,d,site-tail,reel_site-d.xpos[reel_body],basis[:,2],.025)
                                        if len(candidate["refs"])==21 and grip_trial.get("audit_path"):
                                            from screen_contact_transfer import audit
                                            checked=audit(m,d,candidate)
                                            if checked["self_contacts_mm"] or any(checked[k]>0 for k in checked if k.endswith("penetration_mm")):
                                                continue
                                            candidate["audited_gap_mm"]=checked["min_pinky_clearance_mm"]
                                    else:
                                        candidate=plan_transfer(m,d,site-tail,basis[:,2],grip_trial.get("pivot_grasp",False),grip_trial.get("guard_pinky",False),carrier_delta)
                                    options.append((len(candidate["refs"]),-np.linalg.norm(site-tail),angle,direction,site,candidate))
                                    if grip_trial.get("contact_path") and len(candidate["refs"])==21: break
                                if not options:
                                    fixed=np.asarray([d.qpos.copy()])
                                    options.append((1,0.,0.,r,lead_goal,dict(qadr=np.arange(m.nq),refs=fixed,shifts=np.zeros((1,2,3)),
                                                   blocked="all routes failed dense clearance check",detour_m=0.,pivot_angle=0.)))
                                _,_,angle,r,lead_goal,paired_path=max(options,key=lambda item:item[:2])
                                paired_path["arm_frame"]=basis.copy()
                                paired_path["arm_center"]=d.geom_xpos[arm].copy()
                                paired_path["seam_angle_deg"]=angle
                                handoff_anchor=(center,r)
                                first_lead_gap=gap_to_lead=float(np.linalg.norm(lead_goal-tail))
                                path_start={name:d.body(name).xpos.copy() for name in endpoints[2:4]}
                            min_lead_gap=gap_to_lead if min_lead_gap is None else min(min_lead_gap,gap_to_lead)
                            if four_streak>0:
                                min_loaded_lead_gap=gap_to_lead if min_loaded_lead_gap is None else min(min_loaded_lead_gap,gap_to_lead)
                            if four_streak>0:
                                if np.linalg.norm(lead_goal-tail)<.01 and np.linalg.norm(spool_goal-d.xpos[reel_body])<.015:
                                    wrap_angle=min(2*np.pi*(1.025 if forearm_reached else 1.),wrap_angle+.005*.8)
                                for name,delta in ((endpoints[3],lead_goal-tail),(endpoints[2],spool_goal-d.xpos[reel_body])):
                                    wbc.palm_world_position_targets[name]=d.body(name).xpos+delta*min(1.,.006/max(1e-8,np.linalg.norm(delta)))
                            if grip_trial.get("paced_transport"):
                                pace=np.clip((.005-.001*spool_slip)/.002,0.,1.) if four_streak>0 else 0.
                                for name,delta in ((endpoints[3],lead_goal-tail),(endpoints[2],spool_goal-d.xpos[reel_body])):
                                    goal=d.body(name).xpos+delta*min(1.,.018/max(1e-8,np.linalg.norm(delta)))
                                    adjust=goal-transport_refs[name]
                                    transport_refs[name]+=adjust*min(1.,pace*.00016/max(1e-8,np.linalg.norm(adjust)))
                                    wbc.palm_world_position_targets[name]=transport_refs[name].copy()
                            if grip_trial.get("transport_together") and not forearm_reached:
                                # Deliver the held strip and dispenser together before drawing out new material.
                                pace=np.clip((5.-spool_slip)/2.,0.,1.) if four_streak>0 else 0.
                                tracking=max(np.linalg.norm(common_start[name]+common_advance-d.body(name).xpos) for name in endpoints[2:4])
                                pace*=np.clip((.045-tracking)/.025,0.,1.)
                                common_advance+=(lead_goal-tail)*min(1.,.00020*pace/max(1e-8,gap_to_lead))
                                for name in endpoints[2:4]:
                                    transport_refs[name]=common_start[name]+common_advance
                                    wbc.palm_world_position_targets[name]=transport_refs[name].copy()
                                forearm_reached=bool(gap_to_lead<.009 and plant.guide_pinch and plant.terminal_skin_n>.01)
                                if forearm_reached: plant.track_wrap=True
                                if paired_path is not None:
                                    refs=paired_path["refs"];shifts=paired_path["shifts"]
                                    if len(refs)>1:
                                        idx=min(int(path_clock),len(refs)-2)
                                        alpha=path_clock-idx
                                        expected=shifts[idx]+alpha*(shifts[idx+1]-shifts[idx])
                                        arm_rotation=basis@paired_path["arm_frame"].T if grip_trial.get("contact_path") else np.eye(3)
                                        def wrist_target(k,name,delta):
                                            goal=path_start[name]+delta
                                            if grip_trial.get("contact_path"):
                                                goal=d.geom_xpos[arm]+arm_rotation@(goal-paired_path["arm_center"])
                                            return goal
                                        lag=max(np.linalg.norm(d.body(name).xpos-wrist_target(k,name,expected[k])) for k,name in enumerate(endpoints[2:4]))
                                        if grip_trial.get("contact_path"):
                                            pace=np.clip((5.-spool_slip)/2.,0.,1.) if four_streak>0 else 0.
                                        allowed=np.clip((.030-lag)/.020,0.,1.)
                                        step_distance=pace*allowed*.00018
                                        if grip_trial.get("contact_clock"):
                                            if plant.guide_pinch: last_opposed=t
                                            grasp=1. if plant.guide_pinch else (.25 if t-last_opposed<.020 and min(plant.guide_load)>.02 else 0.)
                                            active=press_streak>0 and plant.opposed and plant.cross_depth<=0 and plant.min_pinky_gap>.002
                                            cap=.08*allowed*grasp*np.clip((4.8-spool_slip)/1.5,0.,1.) if active else 0.
                                            approach_speed+=np.clip(cap-approach_speed,-.003,.001)
                                            step_distance=.005*approach_speed if active and grasp>0 and spool_slip<4.8 else 0.
                                        arc_step=max(np.linalg.norm(shifts[idx+1]-shifts[idx],axis=1)) if grip_trial.get("contact_clock") else np.linalg.norm(shifts[idx+1]-shifts[idx])
                                        path_clock=min(len(refs)-1.,path_clock+step_distance/max(1e-6,arc_step))
                                        idx=min(int(path_clock),len(refs)-2);alpha=path_clock-idx
                                        shift=shifts[idx]+alpha*(shifts[idx+1]-shifts[idx])
                                        wbc.qref[paired_path["qadr"]]=refs[idx]+alpha*(refs[idx+1]-refs[idx])
                                    else: shift=shifts[0]
                                    if paired_path["pivot_angle"]:
                                        turn=Rotation.from_rotvec(paired_path["turn_axis"]*paired_path["pivot_angle"]*min(1.,path_clock/5.))
                                        wbc.palm_world_rotation_targets[endpoints[3]]=turn.as_matrix()@paired_path["right_frame"]
                                    for k,name in enumerate(endpoints[2:4]):
                                        transport_refs[name]=path_start[name]+shift[k]
                                        if grip_trial.get("contact_path") and len(refs)>1:
                                            transport_refs[name]=wrist_target(k,name,shift[k])
                                            rot0=paired_path["frames"][idx,k]; rot1=paired_path["frames"][idx+1,k]
                                            turn=Rotation.from_rotvec(alpha*Rotation.from_matrix(rot1@rot0.T).as_rotvec())
                                            wbc.palm_world_rotation_targets[name]=arm_rotation@turn.as_matrix()@rot0
                                        wbc.palm_world_position_targets[name]=transport_refs[name].copy()
                    if plant and grip_trial.get("compliant_transport") and release_started is None:
                        # Recover the reel in the carrier's palm frame as the receiving hand loads the tab.
                        carrier=d.body(endpoints[2])
                        displacement=d.xpos[reel_body]-carrier.xpos-carrier.xmat.reshape(3,3)@carrier_local
                        slip_m=np.linalg.norm(displacement)
                        if slip_m>.0015 and plant.opposed:
                            actual=carrier.xpos+displacement*(1.-.0015/slip_m)
                            nominal=wbc.palm_world_position_targets.get(endpoints[2],carrier.xpos)
                            fraction=np.clip((slip_m-.0015)/.0025,0.,1.)
                            wbc.palm_world_position_targets[endpoints[2]]=(1.-fraction)*nominal+fraction*actual
                    if plant and grip_trial.get("precut_finish") and forearm_reached and abs(plant.wrap_rotation)>=2*np.pi and plant.max_material_turns>.95 and not plant.snap_engaged:
                        socket=plant.data.body("snap_socket")
                        head=plant.data.geom("snap_head").xpos
                        frame=socket.xmat.reshape(3,3)
                        relative=frame.T@(head-socket.xpos)
                        if np.linalg.norm(relative[:2])<.002 and .004<relative[2]<.010: closure_contact=True
                        goal=head-frame[:,2]*(.002 if closure_contact else .008)
                        offset=goal-socket.xpos
                        wbc.palm_world_position_targets[endpoints[3]]=d.body(endpoints[3]).xpos+offset*min(1.,.005/max(1e-8,np.linalg.norm(offset)))
                    if plant and (grip_trial.get("support_servo") or (grip_trial.get("support_during_lift") and first_lift is not None)):
                        if grip_trial.get("support_during_lift") and not lift_support_active:
                            wbc.force_control_indices-=set(support_motors)
                            wbc.hand_commands[support_motors]=d.qpos[wbc.act_qadr[support_motors]]*wbc.act_gear[support_motors]
                            wbc.cache.clear()
                            lift_support_active=True
                        wbc.support_normal_distribution=plant.support_loads
                        wbc.support_palm_force_goal_n=4.
                    if plant and grip_trial.get("load_share"):
                        # Balance the observed elbow moment at the actual carrying contact.
                        hinge=m.joint("training_elbow_hinge").id
                        vd=m.jnt_dofadr[hinge]
                        if plant.support>.1:
                            lever=d.xaxis[hinge]@np.cross(plant.support_point-d.xanchor[hinge],plant.support_direction)
                            if abs(lever)>.015:
                                demand=(d.qfrc_bias[vd]-d.qfrc_passive[vd])/lever
                                support_force_goal+=.12*(np.clip(demand,.5,11.5)-support_force_goal)
                        wbc.support_palm_force_goal_n=support_force_goal
                        wbc.support_normal_distribution=plant.support_loads
                    if grip_trial and grip_trial.get("support_follow"):
                        supporting=d.body(endpoints[0])
                        forearm_frame=d.geom_xmat[arm].reshape(3,3)
                        ready=grip_trial.get("support_cradle") or not grip_trial.get("seated_follow") or press_streak>0
                        if support_anchor is None and support_load>1. and ready:
                            support_anchor=forearm_frame.T@(supporting.xpos-d.geom_xpos[arm])
                        if support_anchor is not None:
                            radial=support_anchor.copy()
                            radial[2]=0.
                            radial/=max(1.e-8,np.linalg.norm(radial))
                            goal=grip_trial.get("support_hold_n") or (support_force_goal if grip_trial.get("load_share") else 2.)
                            support_trim=np.clip(support_trim+.005*np.clip(.003*(goal-support_load),-.008,.006),-.004,.008)
                            wbc.palm_world_position_targets[endpoints[0]]=d.geom_xpos[arm]+forearm_frame@(support_anchor-radial*support_trim)
                        if grip_trial.get("support_cradle") and plant and release_started is None:
                            if cradle is None and support_load>1. and plant.support_contact:
                                _,name,point=plant.support_contact
                                body=d.body(name)
                                cradle=(name,forearm_frame.T@(point-d.geom_xpos[arm]),body.xmat.reshape(3,3).T@(point-body.xpos),
                                        forearm_frame.T@supporting.xmat.reshape(3,3),float(np.clip(support_load,2.,5.)))
                            if cradle is not None:
                                name,arm_pt,hand_pt,orientation,preload=cradle
                                unit=arm_pt.copy()
                                unit[2]=0.
                                unit/=max(np.linalg.norm(unit),1e-8)
                                depth=np.clip(.0005*(preload-support_load),-.0015,.0025)
                                goal=d.geom_xpos[arm]+forearm_frame@(arm_pt-depth*unit)
                                wbc.palm_world_rotation_targets[endpoints[0]]=forearm_frame@orientation
                                wbc.tip_reference_body_ids[name]=m.geom_bodyid[arm]
                                wbc.tip_position_targets[name]=goal-d.body(name).xmat.reshape(3,3)@hand_pt
                                wbc.support_palm_force_goal_n=preload
                                wbc.support_normal_distribution=plant.support_loads
                    if grip_trial and grip_trial.get("surface_lock") and plant and parked is not None and release_started is None:
                        frame=d.geom_xmat[arm].reshape(3,3)
                        if loaded_support is None and plant.support_contact and plant.support_contact[0]>.25:
                            _,name,point=plant.support_contact
                            body=d.body(name)
                            loaded_support=(name,frame.T@(point-d.geom_xpos[arm]),body.xmat.reshape(3,3).T@(point-body.xpos))
                        if loaded_support is not None:
                            name,arm_local,hand_local=loaded_support
                            radial=arm_local.copy()
                            radial[2]=0.
                            radial/=max(1e-8,np.linalg.norm(radial))
                            gain=np.clip(.001*((support_force_goal if grip_trial.get("load_share") else 1.6)-support_load),-.001,.0015)
                            contact_goal=d.geom_xpos[arm]+frame@(arm_local-gain*radial)
                            wbc.tip_reference_body_ids[name]=m.geom_bodyid[arm]
                            wbc.tip_position_targets[name]=contact_goal-d.body(name).xmat.reshape(3,3)@hand_local
                    if plant and grip_trial.get("relative_grasp"):
                        # In a moving grasp, constrain finger velocity relative to its own palm.
                        for digit in ("thumb","index_finger"):
                            name="g1_b/wuji_right/r_"+digit+"_tip_sensor_frame"
                            if pinch_local is None:
                                wbc.tip_reference_body_ids.pop(name,None)
                            else:
                                wbc.tip_reference_body_ids[name]=d.body(endpoints[3]).id
                    if grip_trial and grip_trial.get("pinch_handoff") and pinch_local is not None and (tray_lift is None or handoff_anchor is not None):
                        palm=d.body(endpoints[3])
                        closing=pinch_local[1]-pinch_local[0]
                        closing/=max(1.e-8,np.linalg.norm(closing))
                        for k,name in enumerate(("thumb","index_finger")):
                            target=pinch_local[k]+(1-2*k)*pinch_depth[k]*closing
                            wbc.tip_position_targets["g1_b/wuji_right/r_"+name+"_tip_sensor_frame"]=palm.xpos+palm.xmat.reshape(3,3)@target
                    if plant and grip_trial.get("contact_carry") and tray_lift is not None and handoff_anchor is None and release_started is None:
                        carry_wrist=endpoints[3]
                        R=wbc.palm_world_rotation_targets[carry_wrist]
                        # Advance both sensor targets with the lifting palm. Keep the contact chord compressed
                        # only as far as needed for the measured friction load at each finger.
                        local_points=tray_lift["local_tips"]
                        chord=local_points[1]-local_points[0]
                        chord/=max(1.e-8,np.linalg.norm(chord))
                        for n,tip in enumerate(tips):
                            wanted=max(.18,1.3*plant.required_normal[n])
                            depth=np.clip(.004*(wanted-plant.guide_load[n]),-.0004,.0015)
                            desired=wbc.palm_world_position_targets[carry_wrist]+R@(local_points[n]+(1-2*n)*depth*chord)
                            delta=desired-tip.xpos
                            wbc.tip_position_targets[tip.name]=tip.xpos+delta*min(1.,.009/max(1.e-8,np.linalg.norm(delta)))
                    if plant and grip_trial.get("precut_finish") and plant.snap_engaged:
                        if release_started is None:
                            release_started=t
                            retreat_refs={name:d.body(name).xpos.copy() for name in endpoints[:4]}
                        for index,name in enumerate(endpoints[:4]):
                            direction=retreat_refs[name]-d.geom_xpos[arm]
                            phase_release=np.clip((t-release_started-(.3 if index<2 else 0.))/.8,0.,1.)
                            wbc.palm_world_position_targets[name]=retreat_refs[name]+.065*phase_release*direction/max(1e-8,np.linalg.norm(direction))
                        wbc.tip_position_targets.clear()
                        wbc.dressing_lift_min_n=None
                    if plant and grip_trial.get("quiet_offer") and first_lift is None:
                        # Hold the supply hand in world coordinates while the receiving arm approaches the ledge.
                        # Capture these references at lift onset; the existing two-hand lift takes over from here.
                        wbc.palm_world_position_targets[endpoints[2]]=carrier_start.copy()
                        wbc.palm_world_rotation_targets[endpoints[2]]=carrier_start_rotation.copy()
                    if plant and grip_trial.get("phase_balance"):
                        if balance_start is None and press_streak>.08 and plant.guide_hold>0:
                            balance_start=t
                            wbc.balance_com=carrier_balance_task
                        if balance_start is not None:
                            alpha=np.clip((t-balance_start)/.55,0.,1.)
                            wbc.balance_com_weight=8000.*alpha**2*(3.-2.*alpha)
                    balance_active=not grip_trial.get("stationary_carrier") or first_lift is not None
                    if plant and grip_trial.get("ankle_balance") and balance_active:
                        # Restore balance while approaching as well as while bearing the bandage load.
                        peak_speed=float(np.max(abs(d.qvel[roll_dofs])))
                        risk=float(np.clip((peak_speed-.3)/1.5,0.,1.))
                        if grip_trial.get("capture_balance"):
                            capture_margin=None
                            wbc.balance_com=carrier_balance_task
                            contact_xy=np.array([c.pos[:2].copy() for c in d.contact if balance_floor in c.geom and
                                                 any(g in balance_feet for g in c.geom) and c.dist<=0.])
                            if len(contact_xy)>=3:
                                try: footprint=ConvexHull(contact_xy)
                                except QhullError: footprint=None
                                if footprint is not None:
                                    com=d.subtree_com[root_b]
                                    jac=np.zeros((3,m.nv))
                                    mujoco.mj_jacSubtreeCom(m,d,jac,root_b)
                                    capture=com[:2]+np.sqrt(max(.2,com[2]-d.geom_xpos[balance_floor,2])/abs(m.opt.gravity[2]))*(jac[:2]@d.qvel)
                                    normals=footprint.equations[:,:2]
                                    gaps=-(normals@capture+footprint.equations[:,2])
                                    capture_margin=float(min(gaps))
                                    worst=int(np.argmin(gaps))
                                    edge_error=max(0.,.018-capture_margin)
                                    risk=max(risk,min(1.,edge_error/.035))
                                    corrected_home=carrier_balance_task[2]-normals[worst]*min(.035,edge_error)
                                    wbc.balance_com=(root_b,members,corrected_home)
                            if capture_margin is None: risk=1.
                        balance_risk=max(risk,balance_risk*np.exp(-.005/.18))
                        if not grip_trial.get("capture_balance") or wbc.balance_com is None: wbc.balance_com=carrier_balance_task
                        wbc.balance_com_weight=max(400.+5000.*balance_risk,wbc.balance_com_weight if balance_start is not None else 0.)
                        wbc.weights[roll_dofs]=8.+45.*balance_risk
                        wbc.kd[roll_dofs]=16.+22.*balance_risk
                    if plant and grip_trial.get("guide_clearance") and release_started is None:
                        pairs=plant.dispenser_clearance(bool(grip_trial.get("entry_clearance") and handoff_anchor is None))
                        retreat=np.zeros(3)
                        for gap,_,_,_,normal in pairs:
                            retreat+=normal*max(0.,.006-gap-retreat@normal)
                        if pairs:
                            name=endpoints[3]
                            retreat*=min(1.,.01/max(1e-9,np.linalg.norm(retreat)))
                            current=wbc.palm_world_position_targets.get(name,d.body(name).xpos)
                            gap,_,_,_,normal=pairs[0]
                            # A command aimed through the obstacle must start at the current wrist pose.
                            offset=current-d.body(name).xpos
                            current=current-normal*min(0.,offset@normal)
                            wbc.palm_world_position_targets[name]=current+retreat
                            for tip in wbc.tip_position_targets:
                                if tip.startswith("g1_b/wuji_right/"): wbc.tip_position_targets[tip]+=retreat
                    if grip_trial and grip_trial.get("lift_stance") and first_lift is not None:
                        stance_bodies=foot_b+[pelvis_b]
                        if lift_stance_slots is None:
                            lift_stance_slots=[]
                            for bid in stance_bodies:
                                if bid not in wbc.palm_ids:
                                    wbc.palm_ids.append(bid)
                                    wbc.palm_position_weights=np.append(wbc.palm_position_weights,1.)
                                    wbc.palm_rotation_weights=np.append(wbc.palm_rotation_weights,1.)
                                lift_stance_slots.append(wbc.palm_ids.index(bid))
                                name=m.body(bid).name
                                wbc.palm_world_position_targets[name]=d.xpos[bid].copy()
                                wbc.palm_world_rotation_targets[name]=d.xmat[bid].reshape(3,3).copy()
                            wbc.task_dim=6*len(wbc.palm_ids)
                            wbc.cache.clear()
                        blend=np.clip((t-first_lift[0])/.30,0.,1.)
                        wbc.palm_position_weights[lift_stance_slots]=1.+blend*np.array([3200.,3200.,350.])
                        wbc.palm_rotation_weights[lift_stance_slots]=1.+blend*np.array([150.,150.,120.])
                    if grip_trial and grip_trial.get("balance_feed"):
                        # Place the capture point above the stationary feet while the hands transfer load.
                        jac=np.zeros((3,m.nv))
                        mujoco.mj_jacSubtreeCom(m,d,jac,pelvis_b)
                        height=max(.25,d.subtree_com[pelvis_b,2]-d.xpos[foot_b,2].mean())
                        capture=d.subtree_com[pelvis_b,:2]+np.sqrt(height/abs(m.opt.gravity[2]))*(jac[:2]@d.qvel)
                        delta=np.clip(feet_center-capture,-.045,.045)
                        balance_offset+=np.clip(.25*(delta-balance_offset),-.00025,.00025)
                        wbc.palm_world_position_targets["g1_b/pelvis"]=pelvis_start+np.r_[balance_offset,0.]
                    if support_frames:
                        jac=np.zeros((3,m.nv))
                        mujoco.mj_jacSubtreeCom(m,d,jac,support_pelvis)
                        height=max(.25,d.subtree_com[support_pelvis,2]-.5*(support_home[0][2]+support_home[1][2]))
                        capture=d.subtree_com[support_pelvis,:2]+np.sqrt(height/abs(m.opt.gravity[2]))*(jac[:2]@d.qvel)
                        correction=np.clip(support_com_home-capture,-.055,.055)
                        support_balance_offset+=np.clip(.15*(correction-support_balance_offset),-.0005,.0005)
                        for name,pos,rot in zip(support_frames,support_home,support_rot):
                            wbc.palm_world_position_targets[name]=pos+(np.r_[support_balance_offset,0.] if name==support_frames[-1] else 0.)
                            wbc.palm_world_rotation_targets[name]=rot
                    entry_ready=not (grip_trial and grip_trial.get("loaded_entry")) or receiver_enabled
                    if entry is not None and grip_trial.get("refit_entry") and not live_route_ready and tray_lift is None and handoff_anchor is None:
                        entry_ready=False
                        can_plan=grip_trial.get("preplan_grasp") or (press_streak>=.12 and plant.opposed)
                        if t>=route_retry_s and can_plan and plant.clear_receiver_snapshot():
                            from plan_opposed_tab import fit,verify_sampled_routes
                            scene_model=plant.model
                            snapshot={"qpos":plant.data.qpos.copy(),"qvel":plant.data.qvel.copy()}
                            probe=mujoco.MjData(scene_model)
                            probe.qpos[:]=snapshot["qpos"]; probe.qvel[:]=snapshot["qvel"]
                            mujoco.mj_fwdPosition(scene_model,probe)
                            choices=[(entry_plan["axis"],entry_plan["thumb_side"],entry_plan["tangential_offset_m"])]
                            if grip_trial.get("adaptive_face"):
                                # The reinforced tab's broad surfaces are normal to its thinnest axis.
                                face_axis=int(np.argmin(plant.model.geom_size[plant.tab]))
                                projections=[(p.xpos-plant.data.geom_xpos[plant.tab])@plant.data.geom_xmat[plant.tab].reshape(3,3)[:,face_axis] for p in tips]
                                preferred=1 if projections[0]>=projections[1] else -1
                                choices=list(dict.fromkeys([(face_axis,preferred,0.),(face_axis,preferred,-.004),(face_axis,-preferred,.004),*choices]))
                            for candidate_axis,candidate_side,candidate_offset in choices:
                                probe.qpos[:]=snapshot["qpos"]
                                mujoco.mj_fwdPosition(scene_model,probe)
                                fresh=fit(scene_model,probe,snapshot["qpos"],candidate_axis,candidate_side,candidate_offset,True)
                                route=fresh.get("rerouted_approach") or {}
                                if grip_trial.get("adaptive_face") and "sampled_path" not in route and route.get("peak_unwanted_mm")==0 and route.get("peak_tab_penetration_mm",1.)<=.1:
                                    route["sampled_path"]=route["waypoints"]
                                if "sampled_path" in route:
                                    verify_sampled_routes(scene_model,probe,snapshot,{"trials":[fresh]},True)
                                live_route_ready=bool(fresh["accepted_rigid_geometry"] and route.get("path_kind")=="sampled_shortcut" and route["peak_unwanted_mm"]==0 and route["peak_tab_penetration_mm"]<=.1)
                                if live_route_ready: break
                            grip_trial.setdefault("live_route_attempts",[]).append(dict(time_s=t,accepted=live_route_ready))
                            if live_route_ready:
                                if fresh["joints"]!=entry_plan["joints"]: raise ValueError("Receiver route joint mapping changed")
                                planned_rigid_pose=snapshot["qpos"][plant.q].copy()
                                planned_tab_pos=plant.data.geom_xpos[plant.tab].copy()
                                planned_tab_rot=plant.data.geom_xmat[plant.tab].reshape(3,3).copy()
                                entry_plan=fresh
                                entry_path=np.asarray(route["waypoints"])
                                spans=np.max(abs(np.diff(entry_path,axis=0)),axis=1)
                                entry_times=np.r_[0.,np.cumsum(np.maximum(.02,np.maximum(1.5*spans/2.5,np.sqrt(6*spans/12.))))]
                                entry_start=t
                                entry_ready=True
                                grip_trial["entry_selection"].update(sample_s=t,axis=fresh["axis"],side=fresh["thumb_side"],offset_mm=1000*fresh["tangential_offset_m"],reference_duration_s=float(entry_times[-1]),sweep_peak_mm=route["peak_unwanted_mm"])
                            route_retry_s=t+.30
                    if entry is not None and grip_trial.get("preplan_grasp"):
                        if live_route_ready and not early_entry_started and press_streak>=.12 and plant.opposed:
                            early_entry_started=True
                            entry_start=t
                        entry_ready=early_entry_started
                    if entry is not None and t>=entry_start and entry_ready and tray_lift is None and handoff_anchor is None and release_started is None:
                        if entry_origin is None:
                            entry.qpos[:]=d.qpos
                            if grip_trial.get("preplan_grasp"): entry.qpos[:]=planned_rigid_pose
                            if grip_trial.get("entry_snapshot") and not live_route_ready:
                                with np.load(grip_trial["entry_snapshot"]) as saved:
                                    if abs(float(saved["time_s"])-screen["sample_s"])>1.e-8 or saved["qpos"].shape!=(plant.model.nq,):
                                        raise ValueError("Planned route and recorded plant state do not match")
                                    entry.qpos[:]=saved["qpos"][plant.q]
                                    if grip_trial.get("material_entry"):
                                        probe=mujoco.MjData(plant.model)
                                        probe.qpos[:]=saved["qpos"]
                                        mujoco.mj_fwdPosition(plant.model,probe)
                                        screened_tab_pos=probe.geom_xpos[plant.tab].copy()
                                        screened_tab_rot=probe.geom_xmat[plant.tab].reshape(3,3).copy()
                            if grip_trial.get("material_entry") and live_route_ready:
                                screened_tab_pos=planned_tab_pos
                                screened_tab_rot=planned_tab_rot
                            entry_live_start=d.qpos[entry_q].copy()
                            entry_origin=plant.data.geom_xpos[plant.tab].copy()
                            entry_frame=plant.data.geom_xmat[plant.tab].reshape(3,3).copy()
                            offering=d.body(endpoints[2])
                            offer_position=offering.xpos.copy()
                            offer_rotation=offering.xmat.reshape(3,3).copy()
                        if grip_trial.get("steady_offer") and tray_lift is None:
                            wbc.palm_world_position_targets[endpoints[2]]=offer_position.copy()
                            wbc.palm_world_rotation_targets[endpoints[2]]=offer_rotation.copy()
                        step_rate=1.
                        if grip_trial.get("ankle_balance"): step_rate=1.-.85*balance_risk
                        if grip_trial.get("planned_patches") and entry_tracking_goal is not None:
                            wrist_error=np.linalg.norm(d.body(endpoints[3]).xpos-entry_tracking_goal)
                            step_rate=min(step_rate,np.clip((.025-wrist_error)/.018,0.,1.))
                        if grip_trial.get("entry_snapshot"):
                            if entry_tracking_goal is not None:
                                lag=np.linalg.norm(d.body(endpoints[3]).xpos-entry_tracking_goal)
                                step_rate=min(step_rate,np.clip((.035-lag)/.022,0.,1.))
                            step_rate*=np.clip((min(skin_load,last_digits[1-press[1]])-.055)/.06,0.,1.) if press else 0.
                        entry_elapsed+=.005*step_rate
                        elapsed=entry_elapsed if grip_trial.get("loaded_entry") or grip_trial.get("planned_patches") else t-entry_start
                        if grip_trial.get("entry_snapshot"): elapsed=entry_elapsed
                        entry_fraction=np.clip(elapsed/(.45 if grip_trial.get("steady_offer") else 1.6),0.,1.)
                        pos=entry_fraction**2*(3-2*entry_fraction)*(len(entry_path)-1)
                        k=min(int(pos),len(entry_path)-2)
                        entry_ref=entry_path[k]+(pos-k)*(entry_path[k+1]-entry_path[k])
                        if entry_times is not None:
                            at=np.clip(elapsed,0.,entry_times[-1])
                            k=min(np.searchsorted(entry_times,at,side="right")-1,len(entry_times)-2)
                            u=(at-entry_times[k])/(entry_times[k+1]-entry_times[k])
                            entry_ref=entry_path[k]+u*u*(3.-2.*u)*(entry_path[k+1]-entry_path[k])
                            entry_fraction=at/entry_times[-1]
                        if grip_trial.get("loaded_entry"):
                            # Start from the joints actually reached while A took the dressing load.
                            entry_ref=entry_ref+(1-entry_fraction)**3*(entry_live_start-entry_path[0])
                        entry.qpos[entry_q]=entry_ref
                        mujoco.mj_kinematics(m,entry)
                        wrist_name=endpoints[3]
                        correction=plant.data.geom_xpos[plant.tab]-entry_origin
                        correction*=min(1.,.04/max(1e-9,np.linalg.norm(correction)))
                        wbc.palm_world_position_targets[wrist_name]=entry.body(wrist_name).xpos+correction
                        wbc.palm_world_rotation_targets[wrist_name]=entry.body(wrist_name).xmat.reshape(3,3).copy()
                        if grip_trial.get("planned_entry_force"):
                            tab_rot=plant.data.geom_xmat[plant.tab].reshape(3,3)
                            rotvec=Rotation.from_matrix(tab_rot@entry_frame.T).as_rotvec()
                            rot=Rotation.from_rotvec(rotvec*min(1.,.55/max(np.linalg.norm(rotvec),1e-9))).as_matrix()
                            wbc.palm_world_position_targets[wrist_name]+=(rot-np.eye(3))@(entry.body(wrist_name).xpos-entry_origin)
                            wbc.palm_world_rotation_targets[wrist_name]=rot@wbc.palm_world_rotation_targets[wrist_name]
                        if grip_trial.get("entry_snapshot") or (live_route_ready and grip_trial.get("material_entry")):
                            recorded_holder=entry.body(endpoints[2])
                            live_holder=d.body(endpoints[2])
                            align=live_holder.xmat.reshape(3,3)@recorded_holder.xmat.reshape(3,3).T
                            wbc.palm_world_position_targets[wrist_name]=live_holder.xpos+align@(entry.body(wrist_name).xpos-recorded_holder.xpos)
                            wbc.palm_world_rotation_targets[wrist_name]=align@entry.body(wrist_name).xmat.reshape(3,3)
                            if grip_trial.get("material_entry"):
                                predicted=live_holder.xpos+align@(screened_tab_pos-recorded_holder.xpos)
                                target_offset=plant.data.geom_xpos[plant.tab]-predicted
                                delta_offset=target_offset-tab_correction_xyz
                                tab_correction_xyz+=delta_offset*min(1.,.0006/max(1.e-9,np.linalg.norm(delta_offset)))
                                misalignment=plant.data.geom_xmat[plant.tab].reshape(3,3)@(align@screened_tab_rot).T
                                delta_rot=Rotation.from_matrix(misalignment@tab_correction_R.T).as_rotvec()
                                tab_correction_R=Rotation.from_rotvec(delta_rot*min(1.,.008/max(1.e-9,np.linalg.norm(delta_rot)))).as_matrix()@tab_correction_R
                                fraction=np.clip((entry_fraction-.12)/.53,0.,1.)
                                fraction=fraction*fraction*(3.-2.*fraction)
                                turn=Rotation.from_rotvec(fraction*Rotation.from_matrix(tab_correction_R).as_rotvec()).as_matrix()
                                offset=wbc.palm_world_position_targets[wrist_name]-predicted
                                wbc.palm_world_position_targets[wrist_name]=predicted+fraction*tab_correction_xyz+turn@offset
                                wbc.palm_world_rotation_targets[wrist_name]=turn@wbc.palm_world_rotation_targets[wrist_name]
                        wbc.qref[entry_q]=entry_ref
                        for tip in list(wbc.tip_position_targets):
                            if tip.startswith("g1_b/wuji_right/"): del wbc.tip_position_targets[tip]
                        if grip_trial.get("planned_tip_servo") and entry_fraction>.35:
                            grip_rot=plant.data.geom_xmat[plant.tab].reshape(3,3)
                            grip_axis=entry_plan["axis"]
                            max_correction=min(.024,.04*(entry_fraction-.35))
                            surface_errors=[]
                            for finger,(tip,offset) in enumerate(zip(tips,plant.tab_contact_offsets(tips))):
                                side=entry_plan["thumb_side"]*(1-2*finger)
                                face=plant.data.geom_xpos[plant.tab]+side*(grip_rot[:,grip_axis]*
                                    (plant.model.geom_size[plant.tab,grip_axis]+.002*(1-entry_fraction)-entry_depth[finger])
                                    +grip_rot[:,0]*entry_plan["tangential_offset_m"])
                                error=face-tip.xpos-offset
                                if grip_trial.get("planned_patches"):
                                    patch=entry_plan["contacts"][finger]
                                    link=d.body(patch["link"])
                                    point=link.xpos+link.xmat.reshape(3,3)@patch["link_point_m"]
                                    error=face-point
                                surface_errors.append(error)
                                wbc.tip_position_targets[tip.name]=tip.xpos+error*min(1.,max_correction/max(1e-9,np.linalg.norm(error)))
                            # Let the arm carry common in-plane error; the fingers regulate opposing normal loads.
                            normal=grip_rot[:,grip_axis]
                            shared=np.mean(surface_errors,axis=0)
                            tangent=shared-normal*(normal@shared)
                            if entry_fraction>.85:
                                wrist_command=wbc.palm_world_position_targets[wrist_name]
                                tangent_ref=d.body(wrist_name).xpos+tangent-wrist_command
                                tangent_ref-=normal*(normal@tangent_ref)
                                wrist_command+=tangent_ref*min(1.,max_correction/max(1.e-9,np.linalg.norm(tangent_ref)))
                    if entry_ref is not None and (grip_trial.get("planned_patches") or grip_trial.get("entry_snapshot")):
                        entry_tracking_goal=wbc.palm_world_position_targets[endpoints[3]].copy()
                    if plant and grip_trial.get("wrist_compliance") and plant.opposed and release_started is None:
                        name=endpoints[2]
                        base=wbc.palm_world_position_targets.get(name,d.xpos[carrier_wrist]).copy()
                        nominal=wbc.palm_world_rotation_targets.get(name)
                        carrier_reference=(name,base,nominal)
                        wrist_R=d.xmat[carrier_wrist].reshape(3,3)
                        matching_R=d.xmat[reel_body].reshape(3,3)@reel_relative_rotation.T
                        angular=Rotation.from_matrix(matching_R@wrist_R.T).as_rotvec()
                        displacement=d.xpos[reel_body]-(d.xpos[carrier_wrist]+wrist_R@carrier_local)
                        gain=grip_trial["wrist_compliance"]
                        for estimate,measured,limit in ((compliance_offset,displacement,.006),(compliance_angle,angular,.14)):
                            goal=gain*measured*min(1.,limit/max(np.linalg.norm(measured),1.e-9))
                            estimate+=.12*(goal-estimate)
                        wbc.palm_world_position_targets[name]=base+compliance_offset
                        wbc.palm_world_rotation_targets[name]=Rotation.from_rotvec(compliance_angle).as_matrix()@(nominal if nominal is not None else carrier_start_rotation)
                    if plant and grip_trial.get("pressure_interlock") and offer_blend<1.:
                        if offer_start is None and press_streak>=.12 and plant.opposed:
                            offer_start=t
                        u=0. if offer_start is None else np.clip((t-offer_start)/.55,0.,1.)
                        offer_blend=u*u*(3.-2.*u)
                        for name,(position,orientation) in parked_hands.items():
                            goal=wbc.palm_world_position_targets.get(name,position)
                            turn=wbc.palm_world_rotation_targets.get(name,orientation)@orientation.T
                            wbc.palm_world_position_targets[name]=position+offer_blend*(goal-position)
                            wbc.palm_world_rotation_targets[name]=Rotation.from_rotvec(offer_blend*Rotation.from_matrix(turn).as_rotvec()).as_matrix()@orientation
                        for name in list(wbc.tip_position_targets):
                            if name.startswith("g1_b/wuji_right/"):
                                here=d.body(name).xpos
                                wbc.tip_position_targets[name]=here+offer_blend*(wbc.tip_position_targets[name]-here)
                    if plant and grip_trial.get("sweep_wrist") and handoff_anchor is None:
                        avoid=np.zeros(3)
                        for g,h in sweep_pairs:
                            pts=np.zeros(6)
                            gap=mujoco.mj_geomDistance(plant.model,plant.data,g,h,.035,pts)
                            if gap>=.035 or abs(gap)<1.e-9: continue
                            outward=(pts[:3]-pts[3:])/gap
                            avoid+=outward*max(0.,.020-gap-outward@avoid)
                        avoid*=min(1.,.018/max(1.e-9,np.linalg.norm(avoid)))
                        for name in endpoints[2:]:
                            if name in wbc.palm_world_position_targets:
                                wbc.palm_world_position_targets[name]=wbc.palm_world_position_targets[name]+avoid
                        for name in wbc.tip_position_targets:
                            if name.startswith("g1_b/"):
                                wbc.tip_position_targets[name]=wbc.tip_position_targets[name]+avoid
                    if plant and grip_trial.get("protected_entry") and handoff_anchor is None:
                        if grip_trial.get("pivot_receiver") and entry_ref is not None and entry_fraction>.60 and tray_lift is None:
                            tab_basis=plant.data.geom_xmat[plant.tab].reshape(3,3)
                            tab_center=plant.data.geom_xpos[plant.tab]
                            offsets=plant.tab_contact_offsets(tips)
                            patches=np.array([tip.xpos+off for tip,off in zip(tips,offsets)])
                            axis=entry_plan["axis"]
                            side=entry_plan["thumb_side"]
                            faces=np.array([tab_center+tab_basis[:,0]*entry_plan["tangential_offset_m"]+
                                            s*tab_basis[:,axis]*plant.model.geom_size[plant.tab,axis] for s in (side,-side)])
                            errors=np.linalg.norm(patches-faces,axis=1)
                            held=int(np.argmin(errors)); other=1-held
                            if errors[held]<.014 and errors[other]>.004:
                                pivot=patches[held]
                                lever=patches[other]-pivot
                                rotation=np.cross(lever,faces[other]-patches[other])/max(.0001,lever@lever)
                                rotation*=min(1.,.13/max(1.e-8,np.linalg.norm(rotation)))
                                move=Rotation.from_rotvec(rotation).as_matrix()
                                delta_p=faces[held]-pivot
                                delta_p*=min(1.,.004/max(1.e-8,np.linalg.norm(delta_p)))
                                receiver_now=d.body(endpoints[3])
                                wbc.palm_world_position_targets[endpoints[3]]=pivot+move@(receiver_now.xpos-pivot)+delta_p
                                wbc.palm_world_rotation_targets[endpoints[3]]=move@receiver_now.xmat.reshape(3,3)
                        protect_receiver_approach()
                    if plant and grip_trial.get("lift_reference") and tray_lift is not None and handoff_anchor is None:
                        wrist_name=endpoints[3]
                        wbc.qref[entry_q]=tray_lift["carry_posture"]
                        for name in tuple(wbc.tip_position_targets):
                            if name.startswith("g1_b/wuji_right/"):
                                del wbc.tip_position_targets[name]
                        for tip,offset in zip(tips,tray_lift["local_tips"]):
                            wbc.tip_position_targets[tip.name]=wbc.palm_world_position_targets[wrist_name]+wbc.palm_world_rotation_targets[wrist_name]@offset
                    if plant and grip_trial.get("carry_velocity"):
                        wbc.palm_world_linear_velocities.clear()
                        if tray_lift is not None and handoff_anchor is None:
                            for carry_name in endpoints[2:4]:
                                goal=wbc.palm_world_position_targets[carry_name]
                                history=tray_lift.setdefault("wrist_velocity_history",{})
                                prev,velocity=history.get(carry_name,(goal,np.zeros(3)))
                                command=(goal-prev)/.005
                                command*=min(1.,.045/max(np.linalg.norm(command),1.e-8))
                                if not (press_streak>0 and plant.opposed and plant.guide_pinch): command.fill(0.)
                                velocity=velocity+.12*(command-velocity)
                                wbc.palm_world_linear_velocities[carry_name]=velocity
                                history[carry_name]=(goal.copy(),velocity)
                    if plant and grip_trial.get("support_velocity") and support_anchor is not None and release_started is None:
                        # Feed forward the velocity of the supported forearm at the palm.
                        arm_frame=d.geom_xmat[arm].reshape(3,3)
                        wrist_goal=d.geom_xpos[arm]+arm_frame@support_anchor
                        patient_jac=np.zeros((3,m.nv))
                        mujoco.mj_jac(m,d,patient_jac,None,wrist_goal,m.geom_bodyid[arm])
                        if plant.support>.25:
                            support_contact_velocity=arm_frame.T@plant.support_direction
                        if support_contact_velocity is not None:
                            direction=arm_frame@support_contact_velocity
                            preload_error=(grip_trial.get("support_hold_n") or 1.5)-plant.support
                            support_normal_offset=np.clip(support_normal_offset+.005*np.clip(.003*preload_error,-.003,.008),-.002,.005)
                            wbc.palm_world_position_targets[endpoints[0]]+=direction*support_normal_offset
                            velocity=patient_jac@d.qvel+direction*np.clip(.006*preload_error,-.008,.012)
                            wbc.palm_world_linear_velocities[endpoints[0]]=velocity*min(1.,.06/max(1.e-9,np.linalg.norm(velocity)))
                    elif plant and grip_trial.get("support_velocity"):
                        wbc.palm_world_linear_velocities.pop(endpoints[0],None)
                    if plant and grip_trial.get("follow_skin_load") and parked is not None and release_started is None:
                        inward=-(d.geom_xmat[arm].reshape(3,3)@np.r_[skin_point[:2],0.])
                        inward/=max(1.e-9,np.linalg.norm(inward))
                        skin_pos=d.geom_xpos[arm]+d.geom_xmat[arm].reshape(3,3)@skin_point
                        ja=np.zeros((3,m.nv)); jp=np.zeros_like(ja)
                        mujoco.mj_jac(m,d,ja,None,skin_pos,m.geom_bodyid[arm])
                        mujoco.mj_jac(m,d,jp,None,skin_pos,m.geom_bodyid[pad])
                        opening=inward@(ja-jp)@d.qvel
                        error=.30-skin_load
                        pad_preload_offset=np.clip(pad_preload_offset+.005*np.clip(.012*error,-.009,.009),-.002,.003)
                        motion=np.clip(pad_preload_offset+.0015*error+.025*opening,-.0025,.004)
                        wbc.palm_world_position_targets[endpoints[1]]+=motion*inward
                        wbc.skin_normal_goal_n=np.clip(.30+.4*error,.12,.50)
                    if plant and grip_trial.get("palm_contact_servo") and support_anchor is not None and release_started is None:
                        support_name=endpoints[0]
                        hand=d.body(support_name)
                        palm_geoms=range(m.body_geomadr[hand.id],m.body_geomadr[hand.id]+m.body_geomnum[hand.id])
                        nearest=None
                        for g in palm_geoms:
                            if not m.geom_contype[g]: continue
                            pts=np.zeros(6)
                            gap=mujoco.mj_geomDistance(m,d,g,arm,.025,pts)
                            if abs(gap)>1e-9 and gap<.025 and (nearest is None or gap<nearest[0]):
                                nearest=gap,pts
                        if nearest:
                            gap,pts=nearest
                            inward=(pts[3:]-pts[:3])/gap
                            support_n=plant.support_loads.get(support_name,0.)
                            speed=np.clip(7.*gap+.006*(1.-support_n),-.018,.018)
                            palm_seat_trim+=.005*speed*inward
                            palm_seat_trim*=min(1.,.009/max(1.e-9,np.linalg.norm(palm_seat_trim)))
                            base=wbc.palm_world_position_targets.get(support_name,hand.xpos)
                            wbc.palm_world_position_targets[support_name]=base+palm_seat_trim
                        else:
                            palm_seat_trim*=.95
                    if plant and grip_trial.get("shared_support_load"):
                        wbc.support_palm_force_goal_n=grip_trial.get("support_hold_n") or 3.5
                        # Preserve preload on a newly arrived digit as the previous contact unloads.
                        wbc.support_normal_distribution={link:.4+load for link,load in plant.support_loads.items()}
                    if plant and grip_trial.get("servo_feedback") and i>0:
                        wbc.last_applied_servo_reference=d.ctrl[wbc.hand_indices].copy()
                    try: d.ctrl[:],_,_=wbc.solve(d)
                    except (RuntimeError,ValueError,SolverError) as exc:
                        if not (grip_trial or tactile):
                            failure=str(exc)
                            break
                        retries+=1
                        wbc.backend="OSQP"
                        try: d.ctrl[:],_,_=wbc.solve(d)
                        except (RuntimeError,ValueError,SolverError) as retry:
                            if not tactile:
                                failure=f"{exc}; alternate solver: {retry}"
                                break
                            # Pause the transport reference and request a soft load while the grip recovers.
                            wbc.backend="CLARABEL"
                            wbc.dressing_lift_min_n=None
                            wbc.tip_position_weight=500.
                            wbc.qref[q]=d.qpos[q]
                            try: d.ctrl[:],_,_=wbc.solve(d)
                            except (RuntimeError,ValueError,SolverError) as recover:
                                if not grip_trial.get("lp_recovery"):
                                    failure=f"{retry}; recovery: {recover}"
                                    break
                                wbc.backend="TRACKING_LP" if grip_trial.get("tracking_lp") else "FEASIBILITY"
                                try: d.ctrl[:],_,_=wbc.solve(d)
                                except (RuntimeError,ValueError,SolverError) as lp_error:
                                    failure=f"{recover}; constrained LP: {lp_error}"
                                    break
                            regrasp_steps+=1
                            stable_start=0.
                            motion_start=None
                            wbc.tip_position_weight=2500.
                        finally: wbc.backend="CLARABEL"
            else:
                d.ctrl[acts]=np.clip(command,*m.actuator_ctrlrange[acts].T)
            if grip_trial and grip_trial.get("separate_hands"):
                if grip_trial.get("forecast_carrier") and i%max(1,round(.025/dt))==0:
                    wbc.hand_commands[bacts]=reel_policy.update(m,d)
                for group in ((acts,) if grip_trial.get("coupled_carrier") else (acts,bacts)):
                    d.ctrl[group]=np.clip(wbc.hand_commands[group],*m.actuator_ctrlrange[group].T)
                if grip_trial.get("pinch_preload_n"):
                    face=d.geom_xmat[handle].reshape(3,3)[:,0]
                    weight=-m.opt.gravity*m.body_subtreemass[reel_body]
                    for digit in ("thumb","index_finger"):
                        tip=m.body("g1_b/wuji_left/l_"+digit+"_tip_sensor_frame").id
                        indices=[a for a in bacts if "/l_"+digit+"_" in m.joint(m.actuator_trnid[a,0]).name]
                        side=np.sign((d.xpos[tip]-d.geom_xpos[handle])@face)
                        force=.5*weight-side*face*grip_trial["pinch_preload_n"]
                        jac=np.zeros((3,m.nv))
                        mujoco.mj_jacBody(m,d,jac,None,tip)
                        delta=(jac[:,wbc.act_vadr[indices]].T@force)/(m.actuator_gainprm[indices,0]*wbc.act_gear[indices])
                        d.ctrl[indices]=np.clip(d.ctrl[indices]+delta,*m.actuator_ctrlrange[indices].T)
                if grip_trial.get("contact_servo") and plant:
                    pose=d.xmat[carrier_wrist].reshape(3,3)
                    target_R=pose@reel_relative_rotation
                    center=d.xpos[reel_body]
                    delta_center=d.xpos[carrier_wrist]+pose@carrier_local-center
                    R=d.xmat[reel_body].reshape(3,3)
                    face=d.geom_xmat[handle].reshape(3,3)[:,0]
                    for k,digit in enumerate(("thumb","index_finger")):
                        finger=m.body("g1_b/wuji_left/l_"+digit+"_distal").id
                        indices=[a for a in bacts if "/l_"+digit+"_" in m.joint(m.actuator_trnid[a,0]).name]
                        point=plant.handle_points[k] if plant.grip_force[k]>.02 else d.xpos[finger]
                        normal=face*np.sign(face@(d.xpos[finger]-d.geom_xpos[handle]))
                        error=delta_center+(target_R@R.T-np.eye(3))@(point-center)
                        load_error=grip_trial["contact_servo"]-plant.grip_force[k]
                        grip_integral[k]=np.clip(grip_integral[k]+dt*load_error,-.3,.3)
                        force=240.*error-.5*m.opt.gravity*m.body_subtreemass[reel_body]
                        force-=normal*(normal@force+np.clip(.5*load_error+3.*grip_integral[k],-.8,2.4))
                        if grip_trial.get("slip_admittance") and pressure_acquired_s is not None and plant.opposed:
                            # Learn the tangential preload that balances the spool at its original pose.
                            # Each error is measured at the loaded handle patch in the carrier wrist frame.
                            shear=error-normal*(normal@error)
                            slip_offset[k]+=dt*np.clip(2.2*(pose.T@shear),-.006,.006)
                            slip_offset[k]*=min(1.,.0035/max(1.e-9,np.linalg.norm(slip_offset[k])))
                            trim=pose@slip_offset[k]
                            trim-=normal*(normal@trim)
                            force+=420.*trim
                        jac=np.zeros((3,m.nv))
                        mujoco.mj_jac(m,d,jac,None,point,finger)
                        adjustment=(jac[:,wbc.act_vadr[indices]].T@force)/(m.actuator_gainprm[indices,0]*wbc.act_gear[indices])
                        d.ctrl[indices]=np.clip(d.ctrl[indices]+adjustment,*m.actuator_ctrlrange[indices].T)
                if plant and plant.carrier_patches and plant.opposed and release_started is None:
                    # Allocate a force couple over measured contact links. The middle phalanx
                    # and distal phalanx have different Jacobians even on the same finger.
                    patches=plant.carrier_patches
                    positions=np.array([p[1] for p in patches])
                    origin=np.average(positions,axis=0,weights=[p[3] for p in patches])
                    axes=np.array([p[2][1:] for p in patches])
                    margins=np.array([p[4] for p in patches])
                    levers=positions-origin
                    G=np.vstack((axes.reshape(-1,3).T,np.cross(levers[:,None,:],axes).reshape(-1,3).T/.035))
                    target_rotation=d.xmat[carrier_wrist].reshape(3,3)@reel_relative_rotation
                    rotation_error=Rotation.from_matrix(target_rotation@d.xmat[reel_body].reshape(3,3).T).as_rotvec()
                    wrist_vel=np.zeros(6); reel_vel=np.zeros(6)
                    mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_BODY,carrier_wrist,wrist_vel,0)
                    mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_BODY,reel_body,reel_vel,0)
                    gravity_moment=np.cross(d.subtree_com[reel_body]-origin,m.body_subtreemass[reel_body]*m.opt.gravity)
                    moment=grip_trial["patch_wrench_scale"]*(.24*rotation_error+.009*(wrist_vel[:3]-reel_vel[:3])-gravity_moment)
                    if plant.track_feed:
                        feed=plant.feed_torque+np.cross(plant.data.xpos[plant.supply_root]-origin,plant.feed_force)
                        plant.peak_feed_torque=max(plant.peak_feed_torque,float(np.linalg.norm(feed)))
                        moment-=grip_trial["patch_wrench_scale"]*feed
                    capacity=.65*margins.ravel()
                    D=G*capacity
                    load=capacity*(D.T@np.linalg.solve(D@D.T+.018*np.eye(6),np.r_[np.zeros(3),moment/.035]))
                    load*=min(1.,1./max(1.e-8,np.max(abs(load)/np.maximum(capacity,1.e-8))))
                    plant.peak_couple_residual=max(plant.peak_couple_residual,float(np.linalg.norm(moment-.035*(G@load)[3:])))
                    tau=np.zeros(len(bacts))
                    for (link,pt,_,_,_),force in zip(patches,np.einsum("ij,ijk->ik",load.reshape(-1,2),axes)):
                        jac=np.zeros((3,m.nv))
                        mujoco.mj_jac(m,d,jac,None,pt,m.body(link).id)
                        tau+=jac[:,wbc.act_vadr[bacts]].T@force
                    delta=tau/(m.actuator_gainprm[bacts,0]*wbc.act_gear[bacts])
                    d.ctrl[bacts]=np.clip(d.ctrl[bacts]+delta,*m.actuator_ctrlrange[bacts].T)
                if grip_trial.get("support_spindle"):
                    body=m.body("g1_b/wuji_left/l_middle_finger_tip_sensor_frame").id
                    indices=[a for a in bacts if "/l_middle_finger_" in m.joint(m.actuator_trnid[a,0]).name]
                    Rhandle=d.geom_xmat[handle].reshape(3,3)
                    local=Rhandle.T@(d.xpos[body]-d.geom_xpos[handle])
                    size=m.geom_size[handle]
                    face=int(np.argmax(abs(Rhandle[2])))
                    target=np.clip(local,-.85*size,.85*size)
                    target[face]=-np.sign(Rhandle[2,face])*(size[face]+.002)
                    jac=np.zeros((3,m.nv))
                    mujoco.mj_jacBody(m,d,jac,None,body)
                    Jmid=jac[:,wbc.act_vadr[indices]]
                    change=Jmid.T@np.linalg.solve(Jmid@Jmid.T+.0001*np.eye(3),Rhandle@(target-local))
                    joint=m.actuator_trnid[indices,0]
                    cmd=d.qpos[wbc.act_qadr[indices]]+np.clip(change,-.16,.16)
                    d.ctrl[indices]=np.clip(cmd,*m.jnt_range[joint].T)
                if grip_trial.get("grip_slip_feedback"):
                    error=d.xpos[carrier_wrist]+d.xmat[carrier_wrist].reshape(3,3)@carrier_local-d.xpos[reel_body]
                    for digit in ("thumb","index_finger"):
                        body=m.body("g1_b/wuji_left/l_"+digit+"_tip_sensor_frame").id
                        indices=[a for a in bacts if "/l_"+digit+"_" in m.joint(m.actuator_trnid[a,0]).name]
                        if len(indices)!=4: raise ValueError("Expected four spindle-grasp joints per digit")
                        jac=np.zeros((3,m.nv))
                        mujoco.mj_jacBody(m,d,jac,None,body)
                        Jtip=jac[:,wbc.act_vadr[indices]]
                        delta=Jtip.T@np.linalg.solve(Jtip@Jtip.T+.0001*np.eye(3),error)
                        d.ctrl[indices]=np.clip(d.ctrl[indices]+np.clip(delta,-.12,.12),*m.actuator_ctrlrange[indices].T)
                transport_hold=grip_trial.get("attitude_hold") or (grip_trial.get("transport_hold") and first_lift is not None)
                if (grip_trial.get("carrier_wrench") or transport_hold) and plant and plant.opposed:
                    error=d.xpos[carrier_wrist]+d.xmat[carrier_wrist].reshape(3,3)@carrier_local-d.xpos[reel_body]
                    reel_error_velocity+=.12*((error-prior_reel_error)/dt-reel_error_velocity)
                    prior_reel_error=error.copy()
                    mass=m.body_subtreemass[reel_body]
                    wanted=mass*(-m.opt.gravity+np.clip(900*error+32*reel_error_velocity,-8.,8.))
                    center=d.subtree_com[reel_body]
                    arms=plant.handle_points-center
                    span=arms[0]-arms[1]
                    moment=-np.cross(arms.mean(axis=0),wanted)
                    if transport_hold:
                        rot_goal=d.xmat[carrier_wrist].reshape(3,3)@reel_relative_rotation
                        rot_error=Rotation.from_matrix(rot_goal@d.xmat[reel_body].reshape(3,3).T).as_rotvec()
                        palm_vel=np.zeros(6); reel_vel=np.zeros(6)
                        mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_BODY,carrier_wrist,palm_vel,0)
                        mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_BODY,reel_body,reel_vel,0)
                        moment+=np.clip(.38*rot_error+.012*(palm_vel[:3]-reel_vel[:3]),-.04,.04)
                    correction=np.cross(moment,span)/max(1.e-6,span@span)
                    for k,digit in enumerate(("thumb","index_finger")):
                        force=.5*wanted+(1-2*k)*correction
                        normal=plant.handle_normals[k]
                        force-=normal*(normal@force)
                        force*=min(1.,.6*plant.grip_force[k]/max(1.e-8,np.linalg.norm(force)))
                        if transport_hold:
                            load_goal=np.clip(2.+450*np.linalg.norm(error),2.,4.5)
                            force-=normal*np.clip(load_goal-plant.grip_force[k],0.,1.5)
                        finger=m.body("g1_b/wuji_left/l_"+digit+"_distal").id
                        indices=[a for a in bacts if "/l_"+digit+"_" in m.joint(m.actuator_trnid[a,0]).name]
                        jac=np.zeros((3,m.nv))
                        mujoco.mj_jac(m,d,jac,None,plant.handle_points[k],finger)
                        adjust=jac[:,wbc.act_vadr[indices]].T@force/(m.actuator_gainprm[indices,0]*wbc.act_gear[indices])
                        d.ctrl[indices]=np.clip(d.ctrl[indices]+adjust,*m.actuator_ctrlrange[indices].T)
                if press:
                    press_start,lower,goals=press
                    blend=np.clip((t-press_start)/.45,0.,1.)
                    coordinated=grip_trial.get("load_handover")
                    if coordinated and skin_load>.04 and last_digits[1-lower]>.05:
                        withdraw_progress=min(1.,withdraw_progress+dt/1.2)
                    pad_basis=d.geom_xmat[pad].reshape(3,3)
                    for k,(body,slots,local_start,local_end) in enumerate(goals):
                        progress=withdraw_progress if coordinated and k==lower else blend
                        target_local=local_start+progress*(local_end-local_start)
                        target_world=d.geom_xpos[pad]+pad_basis@target_local
                        jac=np.zeros((3,m.nv))
                        mujoco.mj_jacBody(m,d,jac,None,body)
                        Jdigit=jac[:,fv[slots]]
                        dq=Jdigit.T@np.linalg.solve(Jdigit@Jdigit.T+1.e-5*np.eye(3),target_world-d.xpos[body])
                        cmd=d.qpos[fq[slots]]+np.clip(dq,-.25,.25)
                        indices=np.asarray(acts)[slots]
                        if coordinated:
                            if k!=lower:
                                sign=np.sign(local_start[2])
                                load=np.clip(.24-skin_load,-.25,.30)
                                cmd+=Jdigit.T@(-sign*pad_basis[:,2]*load)/m.actuator_gainprm[indices,0]
                            handoff=np.clip((t-press_start)/.8,0.,1.)
                            cmd=(1-handoff)*wbc.hand_commands[indices]+handoff*cmd
                            cmd=np.clip(cmd,*m.jnt_range[np.asarray(fj)[slots]].T)
                        d.ctrl[indices]=np.clip(cmd,*m.actuator_ctrlrange[indices].T)
                    if grip_trial.get("retain_press"):
                        if press_commands is None and press_streak>=.01:
                            press_commands=d.ctrl[acts].copy()
                        if press_commands is not None:
                            d.ctrl[acts]=press_commands
                            fingertip,slots,local,_=goals[1-lower]
                            indices=np.asarray(acts)[slots]
                            jac=np.zeros((3,m.nv))
                            mujoco.mj_jacBody(m,d,jac,None,fingertip)
                            correction=jac[:,fv[slots]].T@(-np.sign(local[2])*pad_basis[:,2]*np.clip(.20-skin_load,-.8,.2))
                            d.ctrl[indices]=np.clip(d.ctrl[indices]+correction/m.actuator_gainprm[indices,0],*m.actuator_ctrlrange[indices].T)
                            if fingertip in support_targets:
                                target=d.geom_xpos[arm]+d.geom_xmat[arm].reshape(3,3)@support_targets[fingertip]
                                if grip_trial.get("pin_approach") and grip_trial.get("marked_press") and parked is not None:
                                    target+=parked_adjustment
                                J=jac[:,fv[slots]]
                                error=target-d.xpos[fingertip]
                                step=J.T@np.linalg.solve(J@J.T+.00003*np.eye(3),error)
                                cmd=d.ctrl[indices]+np.clip(grip_trial["anchor_gain"]*step,-.18,.18)
                                d.ctrl[indices]=np.clip(cmd,*m.actuator_ctrlrange[indices].T)
                    if grip_trial.get("pad_force_follow") or grip_trial.get("protected_entry"):
                        fingertip,slots,start,_=goals[1-lower]
                        ready=not grip_trial.get("seated_follow") or press_streak>0
                        if pressing_tip_local is None and ready and skin_load>.05 and last_digits[1-lower]>.05:
                            pressing_tip_local=pad_basis.T@(d.xpos[fingertip]-d.geom_xpos[pad])
                        if pressing_tip_local is not None:
                            pressing_depth=np.clip(pressing_depth+dt*np.clip(.035*(.22-last_digits[1-lower]),-.012,.007),-.003,.008)
                            local=pressing_tip_local.copy()
                            local[2]-=np.sign(start[2])*pressing_depth
                            error=d.geom_xpos[pad]+pad_basis@local-d.xpos[fingertip]
                            if grip_trial.get("protected_entry"):
                                normal=-np.sign(start[2])*pad_basis[:,2]
                                jd=np.zeros((3,m.nv)); js=np.zeros_like(jd)
                                mujoco.mj_jacBody(m,d,jd,None,fingertip)
                                mujoco.mj_jac(m,d,js,None,d.xpos[fingertip],m.geom_bodyid[pad])
                                closing=normal@(jd-js)@d.qvel
                                error+=normal*np.clip(.004*(.25-min(skin_load,last_digits[1-lower]))-.025*closing,-.001,.002)
                            jac=np.zeros((3,m.nv))
                            mujoco.mj_jacBody(m,d,jac,None,fingertip)
                            J=jac[:,fv[slots]]
                            dq=J.T@np.linalg.solve(J@J.T+.00002*np.eye(3),error)
                            indices=np.asarray(acts)[slots]
                            cmd=d.qpos[fq[slots]]+np.clip(dq,-.20,.20)
                            d.ctrl[indices]=np.clip(cmd,*m.actuator_ctrlrange[indices].T)
            if receiving_frame is not None:
                tips=[d.body("g1_b/wuji_right/r_"+digit+"_tip_sensor_frame") for digit in ("thumb","index_finger")]
                line=tips[1].xpos-tips[0].xpos
                line/=max(1.e-8,np.linalg.norm(line))
                tail=plant.data.flexvert_xpos[-4:-2].mean(axis=0)
                if plant.tab is not None: tail=plant.data.geom_xpos[plant.tab].copy()
                for tip,side,digit in zip(tips,(-1.,1.),("thumb","index_finger")):
                    group=[a for a in range(m.nu) if m.joint(m.actuator_trnid[a,0]).name.startswith("g1_b/wuji_right/r_"+digit+"_")]
                    jac=np.zeros((3,m.nv))
                    mujoco.mj_jacBody(m,d,jac,None,tip.id)
                    J=jac[:,wbc.act_vadr[group]]
                    step=J.T@np.linalg.solve(J@J.T+.00005*np.eye(3),tail+.001*side*line-tip.xpos)
                    cmd=d.qpos[wbc.act_qadr[group]]+np.clip(step,-.12,.12)
                    d.ctrl[group]=np.clip(cmd,*m.actuator_ctrlrange[group].T)
            if plant and grip_trial.get("tail_force_follow"):
                tip_names=("thumb","index_finger")
                guide=d.body("g1_b/wuji_right/r_wrist")
                frame=guide.xmat.reshape(3,3)
                tips=[d.body("g1_b/wuji_right/r_"+name+"_tip_sensor_frame") for name in tip_names]
                if pinch_local is None and plant.guide_pinch and t>=reopen_until and (park_offsets is None or receiver_enabled):
                    pinch_local=np.array([frame.T@(tip.xpos-guide.xpos) for tip in tips])
                if pinch_local is not None:
                    line=pinch_local[1]-pinch_local[0]
                    line/=max(1.e-8,np.linalg.norm(line))
                    pinch_depth=np.clip(pinch_depth+dt*np.clip(.015*(.25-plant.guide_load),-.009,.006),-.002,.005)
                    for k,(tip,name) in enumerate(zip(tips,tip_names)):
                        group=[a for a in range(m.nu) if m.joint(m.actuator_trnid[a,0]).name.startswith("g1_b/wuji_right/r_"+name+"_")]
                        jac=np.zeros((3,m.nv))
                        mujoco.mj_jacBody(m,d,jac,None,tip.id)
                        J=jac[:,wbc.act_vadr[group]]
                        goal=guide.xpos+frame@(pinch_local[k]+(1-2*k)*pinch_depth[k]*line)
                        dq=J.T@np.linalg.solve(J@J.T+.00001*np.eye(3),goal-tip.xpos)
                        cmd=d.qpos[wbc.act_qadr[group]]+np.clip(dq,-.18,.18)
                        d.ctrl[group]=np.clip(cmd,*m.actuator_ctrlrange[group].T)
            if edge_targets and not (grip_trial.get("pinch_handoff") and pinch_local is not None):
                for body,goal in edge_targets.items():
                    prefix=m.body(body).name.removesuffix("tip_sensor_frame")
                    group=[a for a in range(m.nu) if m.joint(m.actuator_trnid[a,0]).name.startswith(prefix)]
                    jac=np.zeros((3,m.nv))
                    mujoco.mj_jacBody(m,d,jac,None,body)
                    J=jac[:,wbc.act_vadr[group]]
                    step=J.T@np.linalg.solve(J@J.T+.00003*np.eye(3),goal-d.xpos[body])
                    d.ctrl[group]=np.clip(d.qpos[wbc.act_qadr[group]]+np.clip(step,-.12,.12),*m.actuator_ctrlrange[group].T)
            if plant and grip_trial.get("tripod") and release_started is None:
                middle=d.body("g1_b/wuji_left/l_middle_finger_tip_sensor_frame")
                group=[a for a in bacts if "/l_middle_finger_" in m.joint(m.actuator_trnid[a,0]).name]
                third=grip_trial["stage_result"]["third_contact"]
                target=np.array(third["tip_local"])
                tripod_depth=np.clip(tripod_depth+dt*np.clip(.018*(.65-plant.middle_force),-.02,.012),-.003,.014)
                target[0]+=third["gap_m"]+tripod_depth
                goal=d.geom_xpos[handle]+d.geom_xmat[handle].reshape(3,3)@target
                J=np.zeros((3,m.nv))
                mujoco.mj_jacBody(m,d,J,None,middle.id)
                J=J[:,wbc.act_vadr[group]]
                change=J.T@np.linalg.solve(J@J.T+.00002*np.eye(3),goal-middle.xpos)
                d.ctrl[group]=np.clip(d.qpos[wbc.act_qadr[group]]+np.clip(change,-.14,.14),*m.actuator_ctrlrange[group].T)
            if plant and grip_trial.get("audit_path") and paired_path is not None and path_clock>0 and not forearm_reached:
                # These two unused fingers are position-served by the flat carrier driver.
                for a in bacts:
                    if m.joint(m.actuator_trnid[a,0]).name.startswith(("g1_b/wuji_left/l_pinky_","g1_b/wuji_left/l_ring_finger_")):
                        d.ctrl[a]=np.clip(wbc.qref[wbc.act_qadr[a]],*m.actuator_ctrlrange[a])
            if plant and grip_trial.get("finger_reflex") and release_started is None:
                normals=[]
                corrections=[]
                for geom in pinky_surface:
                    points=np.zeros(6)
                    gap=mujoco.mj_geomDistance(m,d,geom,arm,.04,points)
                    if gap>=.04 or abs(gap)<1e-9: continue
                    direction=(points[3:]-points[:3])/gap
                    ja=np.zeros((3,m.nv)); jb=np.zeros_like(ja)
                    mujoco.mj_jac(m,d,ja,None,points[:3],m.geom_bodyid[geom])
                    mujoco.mj_jac(m,d,jb,None,points[3:],m.geom_bodyid[arm])
                    row=direction@(jb-ja)
                    predicted=gap+.08*min(0.,row@d.qvel)
                    if predicted<.020:
                        normals.append(row[wbc.act_vadr[pinky_act]])
                        corrections.append(.020-predicted)
                if normals:
                    J=np.asarray(normals)
                    dq=np.linalg.solve(J.T@J+.00005*np.eye(len(pinky_act)),J.T@corrections)
                    target=d.qpos[wbc.act_qadr[pinky_act]]+np.clip(dq,-.20,.20)
                    d.ctrl[pinky_act]=np.clip(target,*m.actuator_ctrlrange[pinky_act].T)
            if tray_lift is not None and handoff_anchor is None and release_started is None:
                motors=tray_lift["motors"]
                if grip_trial.get("lift_grip"):
                    guide=d.body(endpoints[3])
                    closure_axis=None
                    if grip_trial.get("opposed_axis") and all(tray_lift.get("patches",())) and tray_lift.get("patches"):
                        pad_points=[]
                        for link_name,local,*_ in tray_lift["patches"]:
                            link=d.body(link_name)
                            pad_points.append(link.xpos+link.xmat.reshape(3,3)@local)
                        span=pad_points[1]-pad_points[0]
                        if np.linalg.norm(span)>.001:
                            closure_axis=span/np.linalg.norm(span)
                    local_tips=tray_lift["local_tips"]
                    line=local_tips[1]-local_tips[0]
                    line=line/max(1e-8,np.linalg.norm(line))
                    for k,digit in enumerate(("thumb","index_finger")):
                        group=[a for a in motors if "/r_"+digit+"_" in m.joint(m.actuator_trnid[a,0]).name]
                        tip=d.body("g1_b/wuji_right/r_"+digit+"_tip_sensor_frame")
                        depth=tray_lift["preload"]
                        depth[k]=np.clip(depth[k]+dt*np.clip(.035*(.45-plant.guide_load[k]),-.005,.012),-.001,.0025)
                        target=guide.xpos+guide.xmat.reshape(3,3)@(local_tips[k]+(1-2*k)*depth[k]*line)
                        jac=np.zeros((3,m.nv))
                        mujoco.mj_jacBody(m,d,jac,None,tip.id)
                        J=jac[:,wbc.act_vadr[group]]
                        step=J.T@np.linalg.solve(J@J.T+.000025*np.eye(3),target-tip.xpos)
                        cmd=d.qpos[wbc.act_qadr[group]]+np.clip(step,-.15,.15)
                        if grip_trial.get("retain_preload"):
                            # Retain the position-servo deflection that generated the measured pinch.
                            slots=[motors.index(a) for a in group]
                            cmd+=tray_lift["deflection"][slots]
                        if grip_trial.get("contact_lift"):
                            slots=[motors.index(a) for a in group]
                            inward=guide.xmat.reshape(3,3)@tray_lift["normal_local"][:,k]
                            row=inward@J
                            cmd=tray_lift["commands"][slots]+depth[k]*row/(row@row+.000025)
                            if grip_trial.get("surface_lift"):
                                point=tip.xpos+tip.xmat.reshape(3,3)@tray_lift["digit_local"][k]
                                mujoco.mj_jac(m,d,jac,None,point,tip.id)
                                row=inward@jac[:,wbc.act_vadr[group]]
                                advance=np.clip(.005*(.45-plant.guide_load[k]),-.001,.002)
                                addition=(advance+depth[k])*row/(row@row+.000018)
                                cmd=d.qpos[wbc.act_qadr[group]]+tray_lift["deflection"][slots]+np.clip(addition,-.16,.16)
                        if grip_trial.get("track_tail_frame"):
                            tab_R=plant.data.geom_xmat[plant.tab].reshape(3,3)
                            normal=tab_R@tray_lift["material_normals"][k]
                            point=tip.xpos+tip.xmat.reshape(3,3)@tray_lift["digit_local"][k]
                            target=plant.data.geom_xpos[plant.tab]+tab_R@tray_lift["material_points"][k]
                            point_body=tip.id
                            if grip_trial.get("patch_lift") and tray_lift["patches"][k] is not None:
                                name,local,elem,vertex,anchor,norm=tray_lift["patches"][k]
                                patch=plant.patch_frame(elem,vertex)
                                if patch is not None:
                                    center,axes=patch
                                    body=d.body(name)
                                    point_body=body.id
                                    point=body.xpos+body.xmat.reshape(3,3)@local
                                    target=center+axes@anchor
                                    normal=axes@norm
                            if grip_trial.get("reseat_tail") and plant.guide_load[k]<.16 and plant.guide_load[1-k]>.16:
                                # Align the unloaded pad to the live opposite pad in the plane of the fabric.
                                opposite=plant.guide_points[1-k]
                                lateral=opposite-target
                                lateral-=normal*(normal@lateral)
                                target=target+lateral*min(1.,.004/max(1.e-8,np.linalg.norm(lateral)))
                            mujoco.mj_jac(m,d,jac,None,point,point_body)
                            J=jac[:,wbc.act_vadr[group]]
                            if closure_axis is not None:
                                # Use one measured compression axis so flex deformation cannot turn both pushes the same way.
                                normal=closure_axis*(1 if k==0 else -1)
                            err=target-point+normal*(depth[k]+np.clip(.003*(.45-plant.guide_load[k]),-.001,.001))
                            if grip_trial.get("transport_pads") and plant.guide_pinch and plant.opposed and press_streak>0 and plant.support>.5:
                                # Transport the grasp patch tangentially with the wrist reference while preserving
                                # the live normal-force loop. Following the live strip alone absorbs wrist travel.
                                wrist_travel=wbc.palm_world_position_targets[endpoints[3]]-tray_lift["origin"][1]
                                if grip_trial.get("pivot_peel"):
                                    wrist_rotation=wbc.palm_world_rotation_targets[endpoints[3]]
                                    lever=tray_lift["rot"][1].T@(tray_lift["tab_origin"]-tray_lift["origin"][1])
                                    wrist_travel+=(wrist_rotation-tray_lift["rot"][1])@lever
                                tab_travel=plant.data.geom_xpos[plant.tab]-tray_lift["tab_origin"]
                                traction=(wrist_travel-tab_travel)
                                traction-=normal*(normal@traction)
                                safe_margin=np.clip((4.7-max(handle_slip,spool_slip))/1.,0.,1.)
                                err+=traction*min(1.,.003/max(1.e-8,np.linalg.norm(traction)))*safe_margin
                            dq=J.T@np.linalg.solve(J@J.T+.000025*np.eye(3),err)
                            cmd=d.qpos[wbc.act_qadr[group]]+tray_lift["deflection"][slots]+np.clip(dq,-.12,.12)
                            if grip_trial.get("pinch_force_n"):
                                force_goal=grip_trial["pinch_force_n"]
                                if grip_trial.get("friction_pinch"):
                                    # Increase preload while tangential contact uses up the measured friction margin.
                                    extra=tray_lift["extra_normal"]
                                    demand=max(0.,1.6*plant.required_normal[k]-.65*plant.guide_load[k])
                                    tau=.015 if demand>extra[k] else .18
                                    extra[k]+=(1.-np.exp(-dt/tau))*(min(.9,demand)-extra[k])
                                    force_goal+=extra[k]
                                error_n=force_goal-plant.guide_load[k]
                                integral=tray_lift["force_integral"]
                                integral[k]=np.clip(integral[k]+dt*error_n,-.05,.18)
                                drive=np.clip(force_goal+.55*error_n+3*integral[k],0.,1.8)
                                # Convert J-transpose contact torque into the installed position servo's reference.
                                torque=J.T@(normal*drive)
                                if grip_trial.get("peel_force") and plant.guide_pinch and press_streak>0 and max(spool_slip,handle_slip)<4.7:
                                    up=np.array([0.,0.,1.])
                                    tangent=up-normal*(normal@up)
                                    rise=plant.data.flexvert_xpos[-2:,2].mean()-tray_lift["tip_height"]
                                    # Share the measured shelf load, bounded by the weaker contact's traction.
                                    demand=.5*plant.cloth_fixture_n+25.*max(0.,.035*lift_clock-rise)
                                    load=min(demand,.5*min(plant.guide_load),.4)
                                    torque+=J.T@(load*tangent)
                                gain=m.actuator_gainprm[group,0]
                                cmd=d.qpos[wbc.act_qadr[group]]+np.clip(dq,-.12,.12)+torque/gain
                        if grip_trial.get("hold_aperture") and tray_lift["patches"][k] is not None:
                            # Carry the captured finger posture with the palm. Regulate only
                            # normal closure; tangential tracking of the stationary fabric
                            # otherwise allows the wrist to rise while the pads remain behind.
                            inward=guide.xmat.reshape(3,3)@tray_lift["normal_local"][:,k]
                            if grip_trial.get("face_grip"):
                                patch_name,local,*_=tray_lift["patches"][k]
                                link=d.body(patch_name)
                                point=link.xpos+link.xmat.reshape(3,3)@local
                                mujoco.mj_jac(m,d,jac,None,point,link.id)
                                J=jac[:,wbc.act_vadr[group]]
                                axis=plant.data.geom_xmat[plant.tab].reshape(3,3)[:,2]
                                inward=axis*np.sign(inward@axis)
                            closure=inward@J
                            squeeze=tray_lift.setdefault("squeeze",np.zeros(2))
                            force_error=grip_trial["pinch_force_n"]-plant.guide_load[k]
                            squeeze[k]=np.clip(squeeze[k]+dt*np.clip(.009*force_error,-.005,.008),-.0007,.0045)
                            normal_step=squeeze[k]*closure/(closure@closure+.00002)
                            cmd=tray_lift["commands"][slots]+np.clip(normal_step,-.18,.18)
                            if grip_trial.get("qualify_pinch"):
                                # Regulate pad force relative to the actual measured finger posture:
                                # preserve the retained shape tangentially, and close only normally.
                                q_now=d.qpos[wbc.act_qadr[group]]
                                tracking=cmd-q_now
                                axis=closure/max(np.linalg.norm(closure),1.e-8)
                                tangential_step=tracking-axis*(axis@tracking)
                                drive_n=np.clip(grip_trial["pinch_force_n"]+.8*force_error,0.,1.8)
                                feedforward=closure*drive_n/(m.actuator_gainprm[group,0]*wbc.act_gear[group])
                                cmd=q_now+tangential_step+feedforward+np.clip(normal_step,-.12,.12)
                        if grip_trial.get("carry_patch") and tray_lift["patches"][k] is not None:
                            basis=guide.xmat.reshape(3,3)
                            wanted=guide.xpos+basis@tray_lift["pad_in_palm"][k]
                            material=plant.data.geom_xpos[plant.tab]+plant.data.geom_xmat[plant.tab].reshape(3,3)@tray_lift["material_points"][k]
                            # Correct relative motion at the fabric, limiting the commanded
                            # shear to a fraction of the weaker measured normal load.
                            drift=wanted-material
                            drift-=inward*(inward@drift)
                            previous=tray_lift.setdefault("shear_error",[None,None])
                            rate=np.zeros(3) if previous[k] is None else (drift-previous[k])/dt
                            previous[k]=drift.copy()
                            shear=145.*drift+.6*rate
                            if grip_trial.get("unload_terminal") and plant.guide_pinch:
                                chord=plant.guide_points[0]-plant.guide_points[1]
                                lever=plant.guide_points.mean(axis=0)-plant.data.geom_xpos[plant.tab]
                                moment=plant.terminal_moment-np.cross(lever,plant.terminal_force)
                                couple=np.cross(moment,chord)/max(.000025,chord@chord)
                                transfer=.5*plant.terminal_force+(1.-2.*k)*couple
                                shear+=transfer-inward*(inward@transfer)
                                extra=np.clip(1.35*np.linalg.norm(shear)-plant.guide_load[k],0.,1.)
                                cmd+=closure*extra/(m.actuator_gainprm[group,0]*wbc.act_gear[group])
                            else:
                                shear+=np.array([0.,0.,.23])-inward*(.23*inward[2])
                            shear*=min(1.,.8*min(plant.guide_load)/max(1.e-8,np.linalg.norm(shear)))
                            cmd+=J.T@shear/(m.actuator_gainprm[group,0]*wbc.act_gear[group])
                        if grip_trial.get("share_pin_load") and plant.guide_pinch and plant.opposed and press_streak>0:
                            # The digit pair takes over the measured vertical reaction at
                            # the fixture. Only real servo torques are applied to the fingers.
                            initial_z=tray_lift.setdefault("pickup_reaction_z",max(0.,float(plant.fixture_resultant[2])))
                            load_z=max(initial_z,float(plant.fixture_resultant[2]),0.)
                            tangent=np.array([0.,0.,1.])-inward*inward[2]
                            requested=.5*load_z+12.*max(0.,tray_lift.get("pin_rise",0.)-
                                (plant.data.geom_xpos[plant.tab,2]-tray_lift["tab_origin"][2]))
                            requested=min(requested,.65*min(plant.guide_load),.65)
                            margin=np.clip((4.8-max(handle_slip,spool_slip))/.8,0.,1.)
                            cmd+=J.T@(requested*margin*tangent)/(m.actuator_gainprm[group,0]*wbc.act_gear[group])
                        d.ctrl[group]=np.clip(cmd,*m.actuator_ctrlrange[group].T)
                elif plant.guide_hold>0:
                    d.ctrl[motors]=np.clip(tray_lift["commands"],*m.actuator_ctrlrange[motors].T)
            if straddle_goals is not None and tray_lift is None and handoff_anchor is None:
                for (group,_),(g,point,target) in zip(straddle_fingers,straddle_goals):
                    jac=np.zeros((3,m.nv))
                    mujoco.mj_jac(m,d,jac,None,point,m.geom_bodyid[g])
                    J=jac[:,wbc.act_vadr[group]]
                    step=J.T@np.linalg.solve(J@J.T+.000035*np.eye(3),target-point)
                    cmd=d.qpos[wbc.act_qadr[group]]+np.clip(step,-.12,.12)
                    d.ctrl[group]=np.clip(cmd,*m.actuator_ctrlrange[group].T)
            if pinch_pairs and release_started is None:
                motors=pinch_motors
                # Estimate commanded travel over the next servo interval; enforce a separating velocity at small gaps.
                q0=d.qpos[wbc.act_qadr[motors]]
                travel=np.clip(d.ctrl[motors]-q0,-.12,.12)
                corrected=travel.copy()
                points=np.zeros(6)
                close=[]
                if grip_trial.get("guide_clearance"):
                    for gap,name,obstacle,points,normal in plant.dispenser_clearance(bool(grip_trial.get("entry_clearance") and handoff_anchor is None)):
                        if gap>.004: continue
                        ja=np.zeros((3,m.nv)); jb=np.zeros_like(ja)
                        obstacle_id=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,obstacle)
                        mujoco.mj_jac(m,d,ja,None,points[:3],m.body(name).id)
                        obstacle_velocity=0.
                        if obstacle_id>=0:
                            mujoco.mj_jac(m,d,jb,None,points[3:],obstacle_id)
                        else:
                            pos_jac=np.zeros((3,plant.model.nv))
                            mujoco.mj_jac(plant.model,plant.data,pos_jac,None,points[3:],plant.model.body(obstacle).id)
                            obstacle_velocity=normal@(pos_jac@plant.data.qvel)
                        gradient=normal@(ja-jb)
                        row=gradient[wbc.act_vadr[motors]]
                        if row@row>1.e-9:
                            close.append((row,.001-gap-.008*(gradient@d.qvel-row@d.qvel[wbc.act_vadr[motors]]-obstacle_velocity)))
                for a,b in pinch_pairs:
                    gap=mujoco.mj_geomDistance(m,d,a,b,.004,points)
                    if gap>=.004 or abs(gap)<1.e-9: continue
                    ja=np.zeros((3,m.nv)); jb=np.zeros_like(ja)
                    mujoco.mj_jac(m,d,ja,None,points[:3],m.geom_bodyid[a])
                    mujoco.mj_jac(m,d,jb,None,points[3:],m.geom_bodyid[b])
                    gradient=((points[:3]-points[3:])/gap)@(ja-jb)
                    row=gradient[wbc.act_vadr[motors]]
                    other_speed=gradient@d.qvel-row@d.qvel[wbc.act_vadr[motors]]
                    close.append((row,.001-gap-.008*other_speed))
                for _ in range(2):
                    for row,minimum in close:
                        correction=max(0.,minimum-row@corrected)
                        corrected+=row*(correction/max(1.e-8,row@row))
                if close:
                    cmd=q0+np.clip(corrected,-.14,.14)
                    d.ctrl[motors]=np.clip(cmd,*m.actuator_ctrlrange[motors].T)
            if support_digits and plant and release_started is None:
                if i%max(1,round(.005/dt))==0: support_ctrl_base=d.ctrl.copy()
                if grip_trial.get("underside_support") and press_streak>=.04:
                    support_patch_tracking=True
                for prefix,g,motors in support_digits:
                    bridge=grip_trial.get("bridge_support") and ("pinky_" in prefix or "ring_finger_" in prefix)
                    live=bridge or (grip_trial.get("live_support_patches") and (support_patch_tracking or first_lift is not None))
                    if live:
                        g=min(support_surfaces[prefix],key=lambda h:mujoco.mj_geomDistance(m,d,h,arm,.04,None))
                    points=np.zeros(6)
                    gap=mujoco.mj_geomDistance(m,d,g,arm,.04,points)
                    if gap>=.04 or abs(gap)<1e-8: continue
                    inward=(points[3:]-points[:3])/gap
                    load=sum(n for name,n in plant.support_loads.items() if name.startswith(prefix))
                    force=np.clip(.75*(1.-load)+180*max(0.,gap),-.7,2.5)
                    jac=np.zeros((3,m.nv))
                    mujoco.mj_jac(m,d,jac,None,points[:3],m.geom_bodyid[g])
                    if live:
                        arm_jac=np.zeros_like(jac)
                        mujoco.mj_jac(m,d,arm_jac,None,points[3:],m.geom_bodyid[arm])
                        opening_speed=inward@(arm_jac-jac)@d.qvel
                        force=np.clip(force+8.*max(0.,opening_speed),-.7,2.5)
                    offset=jac[:,wbc.act_vadr[motors]].T@(force*inward)
                    cmd=support_ctrl_base[motors]+offset/(m.actuator_gainprm[motors,0]*wbc.act_gear[motors])
                    if bridge and gap<.010:
                        grad=inward@jac[:,wbc.act_vadr[motors]]
                        # Overlap the incoming and outgoing support contacts before either unloads.
                        target_load=.65 if "pinky_" in prefix else 1.
                        lead=np.clip(.055*opening_speed,-.0005,.0015)
                        depth=np.clip(.0006*(target_load-load),-.0008,.0008)
                        required=np.clip(gap+lead+depth,-.001,.004)
                        qfinger=d.qpos[wbc.act_qadr[motors]]
                        command_step=cmd-qfinger
                        correction=max(0.,required-grad@command_step)*grad/(grad@grad+.000004)
                        cmd+=np.clip(correction,-.16,.16)
                    if grip_trial.get("backup_finger") and ("ring_finger" in prefix or "middle_finger" in prefix):
                        depth=backup_pressure.get(prefix,0.)
                        depth=float(np.clip(depth+dt*np.clip(.003*(.65-load),-.008,.004),0.,.0025))
                        backup_pressure[prefix]=depth
                        gradient=inward@jac[:,wbc.act_vadr[motors]]
                        motion=np.clip(gap+depth,-.002,.004)
                        step=gradient*motion/(gradient@gradient+.00004)
                        target=d.qpos[wbc.act_qadr[motors]]+np.clip(step,-.10,.10)
                        cmd=target+np.clip(cmd-support_ctrl_base[motors],-.06,.06)
                    d.ctrl[motors]=np.clip(cmd,*m.actuator_ctrlrange[motors].T)
                if grip_trial.get("support_continuity") and plant.support_contact and plant.guide_hold>0 and plant.support>.5:
                    _,anchored_link,contact_world=plant.support_contact
                    if anchored_link not in support_grasp_anchors:
                        active=next((ids for pref,_,ids in support_digits if anchored_link.startswith(pref)),None)
                        if active is not None:
                            link=d.body(anchored_link)
                            palm_frame=d.geom_xmat[arm].reshape(3,3)
                            support_grasp_anchors[anchored_link]=(active,link.xmat.reshape(3,3).T@(contact_world-link.xpos),
                                palm_frame.T@(contact_world-d.geom_xpos[arm]),d.ctrl[active].copy(),d.qpos[wbc.act_qadr[active]].copy())
                if grip_trial.get("support_continuity"):
                    used_motors=set()
                    for anchored_link,(active,local_link,local_arm,preload,anchor_q) in sorted(support_grasp_anchors.items(),key=lambda pair:-plant.support_loads.get(pair[0],0.)):
                        if int(active[0]) in used_motors: continue
                        used_motors.add(int(active[0]))
                        link=d.body(anchored_link)
                        contact_world=link.xpos+link.xmat.reshape(3,3)@local_link
                        palm_frame=d.geom_xmat[arm].reshape(3,3)
                        target_world=d.geom_xpos[arm]+palm_frame@local_arm
                        jd=np.zeros((3,m.nv)); ja=np.zeros_like(jd)
                        mujoco.mj_jac(m,d,jd,None,contact_world,link.id)
                        mujoco.mj_jac(m,d,ja,None,target_world,m.geom_bodyid[arm])
                        tracking=target_world-contact_world+.018*(ja-jd)@d.qvel
                        J=jd[:,wbc.act_vadr[active]]
                        step=J.T@np.linalg.solve(J@J.T+.000025*np.eye(3),tracking)
                        local_cmd=d.qpos[wbc.act_qadr[active]]+np.clip(step,-.10,.10)+(preload-anchor_q)
                        d.ctrl[active]=np.clip(local_cmd,*m.actuator_ctrlrange[active].T)
            if release_started is not None:
                for a in wbc.hand_indices:
                    joint=m.actuator_trnid[a,0]
                    delay=.3 if m.joint(joint).name.startswith("g1_a/") else 0.
                    opening=np.clip((t-release_started-delay)/.35,0.,1.)
                    d.ctrl[a]=np.clip((1-opening)*d.ctrl[a],*m.actuator_ctrlrange[a])
            if entry_ref is not None and entry_ready and tray_lift is None and handoff_anchor is None and release_started is None and not plant.guide_pinch:
                d.ctrl[entry_motors]=np.clip(entry.qpos[wbc.act_qadr[entry_motors]],*m.actuator_ctrlrange[entry_motors].T)
            if entry_ref is not None and entry_ready and grip_trial.get("planned_entry_force") and entry_fraction>.65 and tray_lift is None and handoff_anchor is None and release_started is None:
                tab_rot=plant.data.geom_xmat[plant.tab].reshape(3,3)
                tab_pos=plant.data.geom_xpos[plant.tab]
                axis=entry_plan["axis"]
                offsets=plant.tab_contact_offsets(tips)
                for n,(tip,motors,offset) in enumerate(zip(tips,entry_digit_motors,offsets)):
                    sign=entry_plan["thumb_side"]*(1-2*n)
                    entry_depth[n]=np.clip(entry_depth[n]+dt*np.clip(.006*(.22-plant.guide_load[n]),-.004,.003),0.,.0018)
                    target=tab_pos+sign*(tab_rot[:,axis]*(plant.model.geom_size[plant.tab,axis]-entry_depth[n])+tab_rot[:,0]*entry_plan["tangential_offset_m"])
                    point=tip.xpos+offset
                    link_id=tip.id
                    if grip_trial.get("planned_patches"):
                        patch=entry_plan["contacts"][n]
                        link=d.body(patch["link"])
                        point=link.xpos+link.xmat.reshape(3,3)@patch["link_point_m"]
                        link_id=link.id
                        target=tab_pos+tab_rot@(.001*np.array(patch["tab_point_mm"]))-sign*entry_depth[n]*tab_rot[:,axis]
                    if n==1 and grip_trial.get("outside_tab"):
                        # Move around a finite edge before closing onto the opposite face.
                        local_point=tab_rot.T@(point-tab_pos)
                        size=plant.model.geom_size[plant.tab]
                        if sign*local_point[axis]<size[axis]-.001 and not plant.guide_pinch:
                            index_around_edge=True
                        if index_around_edge:
                            tangent=0
                            if index_edge_sign is None:
                                index_edge_sign=1. if local_point[tangent]>=0. else -1.
                            local_goal=tab_rot.T@(target-tab_pos)
                            local_goal[tangent]=index_edge_sign*(size[tangent]+.006)
                            if index_edge_sign*local_point[tangent]<size[tangent]+.003:
                                local_goal[axis]=local_point[axis]
                            else:
                                local_goal[axis]=sign*(size[axis]+.004)
                                if sign*local_point[axis]>=size[axis]+.002:
                                    index_around_edge=False
                            if index_around_edge:
                                target=tab_pos+tab_rot@local_goal
                    jac=np.zeros((3,m.nv))
                    mujoco.mj_jac(m,d,jac,None,point,link_id)
                    J=jac[:,wbc.act_vadr[motors]]
                    dq=J.T@np.linalg.solve(J@J.T+.000035*np.eye(3),target-point)
                    cmd=d.qpos[wbc.act_qadr[motors]]+np.clip(dq,-.11,.11)
                    d.ctrl[motors]=np.clip(cmd,*m.actuator_ctrlrange[motors].T)
            if plant and grip_trial.get("index_edge") and entry_ref is None and press_streak>.08 and handoff_anchor is None and tray_lift is None and release_started is None:
                basis=plant.data.geom_xmat[plant.tab].reshape(3,3)
                origin=plant.data.geom_xpos[plant.tab]
                offsets=plant.tab_contact_offsets(tips)
                thumb,index=[basis.T@(tip.xpos+offset-origin) for tip,offset in zip(tips,offsets)]
                if edge_started is None and thumb[1]<-.005 and index[1]>.007 and np.linalg.norm(index)<.032:
                    edge_started=t
                if edge_started is not None and not plant.guide_pinch:
                    half=plant.model.geom_size[plant.tab,1]
                    if index[1]>half and abs(index[2])<.0025 and abs(index[0])<.007: edge_seated=True
                    goal=np.array([0.,half+(-.001 if edge_seated else .001*grip_trial["index_edge"]),0.])
                    jac=np.zeros((3,m.nv))
                    mujoco.mj_jac(m,d,jac,None,tips[1].xpos+offsets[1],tips[1].id)
                    J=jac[:,wbc.act_vadr[index_motors]]
                    dq=J.T@np.linalg.solve(J@J.T+.000025*np.eye(3),basis@(goal-index))
                    cmd=d.qpos[wbc.act_qadr[index_motors]]+np.clip(dq,-.14,.14)
                    d.ctrl[index_motors]=np.clip(cmd,*m.actuator_ctrlrange[index_motors].T)
            if plant and grip_trial.get("guide_end_entry") and first_lift is None:
                lip=plant.model.geom("lead_guide_lip_-1").id
                axial=-plant.data.geom_xmat[lip].reshape(3,3)[:,2]
                nearest=.009
                for geom in plant.receiver_surfaces[1]:
                    witness=np.zeros(6)
                    gap=mujoco.mj_geomDistance(plant.model,plant.data,geom,lip,.009,witness)
                    if gap<nearest:
                        nearest=gap
                        link=plant.body_names[geom]
                        surface=witness[:3].copy()
                if nearest<.007 and press_streak<.20:
                    along=axial@(surface-plant.data.geom_xpos[lip])
                    # Approach around the exposed end cap, leaving room for the pad before closing.
                    rest=plant.model.geom_size[lip].sum()+.0015
                    advance=np.clip(rest-along,0.,.009)*np.clip((.007-nearest)/.004,0.,1.)
                    if advance>0:
                        digit_jac=np.zeros((3,m.nv))
                        mujoco.mj_jac(m,d,digit_jac,None,surface,m.body(link).id)
                        row=axial@digit_jac[:,wbc.act_vadr[index_motors]]
                        current=d.qpos[wbc.act_qadr[index_motors]]
                        planned=d.ctrl[index_motors]-current
                        remaining=advance-row@planned
                        if remaining>0:
                            adjustment=row*remaining/(row@row+.000015)
                            d.ctrl[index_motors]=np.clip(d.ctrl[index_motors]+np.clip(adjustment,-.14,.14),*m.actuator_ctrlrange[index_motors].T)
            if plant and grip_trial.get("capture_pinch") and press_streak>.08 and tray_lift is None and handoff_anchor is None and release_started is None:
                if plant.guide_pinch:
                    capture_seen=t
                    if not captured:
                        for digit,patch in zip(("thumb","index_finger"),plant.digit_patch):
                            if patch is None: break
                            _,g,element,vertex,pt,normal=patch
                            material=plant.patch_frame(element,vertex)
                            if material is None: break
                            center,axes=material
                            body=d.body(plant.body_names[g])
                            prefix="g1_b/wuji_right/r_"+digit+"_"
                            motors=[a for a in wbc.hand_indices if m.joint(m.actuator_trnid[a,0]).name.startswith(prefix)]
                            captured.append((body.id,body.xmat.reshape(3,3).T@(pt-body.xpos),motors,
                                             element,vertex,axes.T@(pt-center),axes.T@normal))
                        if len(captured)!=2: captured.clear()
                if t-capture_seen>.025: captured.clear()
                for k,(body,local,motors,elem,vertex,offset,normal) in enumerate(captured):
                    material=plant.patch_frame(elem,vertex)
                    if material is None: continue
                    center,axes=material
                    point=d.xpos[body]+d.xmat[body].reshape(3,3)@local
                    jac=np.zeros((3,m.nv))
                    mujoco.mj_jac(m,d,jac,None,point,body)
                    J=jac[:,wbc.act_vadr[motors]]
                    compression=np.clip(.0014*(.45-plant.guide_load[k]),-.0008,.0008)
                    error=center+axes@(offset+compression*normal)-point
                    dq=J.T@np.linalg.solve(J@J.T+.00002*np.eye(3),error)
                    digit_qpos=d.qpos[wbc.act_qadr[motors]]
                    d.ctrl[motors]=np.clip(digit_qpos+np.clip(dq,-.14,.14),*m.actuator_ctrlrange[motors].T)
            if plant and grip_trial.get("park_index") and press_streak<.15 and t<1.:
                for a in index_motors:
                    joint=m.joint(m.actuator_trnid[a,0]).name
                    if joint.endswith("_mcp_abd"): d.ctrl[a]=max(d.ctrl[a],-.20)
                    if joint.endswith("_mcp_flex"): d.ctrl[a]=min(d.ctrl[a],1.22)
            if plant and grip_trial.get("early_index_guard") and not receiver_enabled:
                correction=np.zeros(len(index_motors))
                for gap,name,obstacle,points,normal in plant.dispenser_clearance():
                    if "r_index_finger_" not in name or not obstacle.startswith("lead_guide_"): continue
                    jp=np.zeros((3,m.nv))
                    mujoco.mj_jac(m,d,jp,None,points[:3],m.body(name).id)
                    J=normal@jp[:,wbc.act_vadr[index_motors]]
                    correction+=J*max(0.,.004-gap-J@correction)/(J@J+.00001)
                if np.any(correction):
                    cmd=d.qpos[wbc.act_qadr[index_motors]]+np.clip(correction,-.16,.16)
                    d.ctrl[index_motors]=np.clip(cmd,*m.actuator_ctrlrange[index_motors].T)
            if plant and grip_trial.get("predictive_lip_guard"):
                # Guard in the moving jaw frame. The spool and the receiving finger can both close the gap.
                for gap,link_name,obstacle,witness,separation_axis in plant.dispenser_clearance():
                    if not obstacle.startswith("lead_guide_") or not ("r_index_finger_" in link_name or "r_thumb_" in link_name):
                        continue
                    finger_prefix="r_index_finger_" if "r_index_finger_" in link_name else "r_thumb_"
                    guard_motors=[a for a in wbc.hand_indices if m.joint(m.actuator_trnid[a,0]).name.startswith("g1_b/wuji_right/"+finger_prefix)]
                    jtip=np.zeros((3,m.nv))
                    mjaw=np.zeros((3,plant.model.nv))
                    mujoco.mj_jac(m,d,jtip,None,witness[:3],m.body(link_name).id)
                    mujoco.mj_jac(plant.model,plant.data,mjaw,None,witness[3:],plant.model.body(obstacle).id)
                    closing=max(0.,separation_axis@(mjaw@plant.data.qvel-jtip@d.qvel))
                    row=separation_axis@jtip[:,wbc.act_vadr[guard_motors]]
                    finger_joints=d.qpos[wbc.act_qadr[guard_motors]]
                    finger_delta=d.ctrl[guard_motors]-finger_joints
                    deficit=.0015+min(.006,.035*closing)-gap-row@finger_delta
                    if deficit>0.:
                        finger_delta+=row*deficit/(row@row+1.e-6)
                        d.ctrl[guard_motors]=np.clip(finger_joints+np.clip(finger_delta,-.25,.25),*m.actuator_ctrlrange[guard_motors].T)
            if plant and grip_trial.get("drum_guard") and handoff_anchor is None:
                for gap,name,obstacle,witness,normal in plant.dispenser_clearance(drum=True):
                    if gap>=.004 or not obstacle.startswith(("lead_guide_","bandage_spool","payout_drum")): continue
                    # Joint suffixes differ across phalanges. Select the full digit chain.
                    digit=next((k for k in ("thumb","index_finger","middle_finger","ring_finger","pinky") if "/r_"+k+"_" in name),None)
                    if digit is None: continue
                    motors=[a for a in wbc.hand_indices if m.joint(m.actuator_trnid[a,0]).name.startswith("g1_b/wuji_right/r_"+digit+"_")]
                    jac=np.zeros((3,m.nv))
                    mujoco.mj_jac(m,d,jac,None,witness[:3],m.body(name).id)
                    row=normal@jac[:,wbc.act_vadr[motors]]
                    q0=d.qpos[wbc.act_qadr[motors]]
                    delta=d.ctrl[motors]-q0
                    delta+=row*max(0.,.004-gap-row@delta)/(row@row+.00001)
                    d.ctrl[motors]=np.clip(q0+np.clip(delta,-.18,.18),*m.actuator_ctrlrange[motors].T)
            if plant and grip_trial.get("wait_outside") and waiting_pose is not None and press_streak<.40 and t<1.0:
                d.ctrl[index_motors]=(1-wait_weight)*d.ctrl[index_motors]+wait_weight*waiting_joints
            if plant and grip_trial.get("guard_press_finger") and tray_lift is not None:
                pinky_qpos=d.qpos[wbc.act_qadr[pinky_act]]
                delta=d.ctrl[pinky_act]-pinky_qpos
                correction_needed=False
                for g in pinky_surface:
                    for h in press_middle:
                        pts=np.zeros(6)
                        gap=mujoco.mj_geomDistance(m,d,g,h,.014,pts)
                        if gap>=.014 or abs(gap)<1.e-9: continue
                        direction=(pts[3:]-pts[:3])/gap
                        ja=np.zeros((3,m.nv)); jb=np.zeros_like(ja)
                        mujoco.mj_jac(m,d,ja,None,pts[:3],m.geom_bodyid[g])
                        mujoco.mj_jac(m,d,jb,None,pts[3:],m.geom_bodyid[h])
                        vel=direction@(jb-ja)
                        row=vel[wbc.act_vadr[pinky_act]]
                        deficit=.004-gap-.05*min(0.,vel@d.qvel)-row@delta
                        if deficit>0.:
                            delta+=row*deficit/(row@row+.000004)
                            correction_needed=True
                if correction_needed:
                    d.ctrl[pinky_act]=np.clip(pinky_qpos+np.clip(delta,-.22,.22),*m.actuator_ctrlrange[pinky_act].T)
            if plant and grip_trial.get("pressure_interlock") and offer_blend<1.:
                d.ctrl[receive_motors]=parked_fingers+offer_blend*(d.ctrl[receive_motors]-parked_fingers)
            if plant and handoff_anchor is None:
                active_pairs=brake_pairs+spare_pairs if first_lift is not None and spare_pairs else brake_pairs
                for motors,pairs in active_pairs:
                    qthumb=d.qpos[wbc.act_qadr[motors]]
                    step=d.ctrl[motors]-qthumb
                    limits=[]
                    if spare_pairs and first_lift is not None and any(motors is group for group,_ in spare_pairs):
                        # Prune separated bounding spheres before narrow-phase distances.
                        pair_ids=np.asarray(pairs)
                        a,b=pair_ids.T
                        spans=plant.data.geom_xpos[a]-plant.data.geom_xpos[b]
                        radii=plant.model.geom_rbound[a]+plant.model.geom_rbound[b]+.015
                        pairs=pair_ids[np.einsum("ij,ij->i",spans,spans)<radii*radii]
                    for g,fixed_lip in pairs:
                        witness=np.zeros(6)
                        gap=mujoco.mj_geomDistance(plant.model,plant.data,g,fixed_lip,.035,witness)
                        if gap>=.035 or abs(gap)<1.e-9: continue
                        outward=(witness[:3]-witness[3:])/gap
                        jf=np.zeros((3,plant.model.nv)); jl=np.zeros_like(jf)
                        mujoco.mj_jac(plant.model,plant.data,jf,None,witness[:3],plant.model.geom_bodyid[g])
                        mujoco.mj_jac(plant.model,plant.data,jl,None,witness[3:],plant.model.geom_bodyid[fixed_lip])
                        velocity=outward@(jf-jl)
                        grad=velocity[plant.v[wbc.act_vadr[motors]]]
                        gap_rate=velocity@plant.data.qvel
                        if motors is yielding_middle and (gap>.012 or gap+.035*min(0.,gap_rate)>.0035): continue
                        # Account for the already-moving finger as well as the incoming guide.
                        required=.006-gap+.075*max(0.,-gap_rate)
                        if motors is pinch_clearance_motors or (g,fixed_lip) in pin_pairs:
                            required=.0015-gap+.025*max(0.,-gap_rate)
                            if required<=0 and grad@step>=required: continue
                        limits.append((grad,required))
                    if not limits: continue
                    corrected=step.copy()
                    for _ in range(3):
                        for grad,required in limits:
                            corrected+=grad*max(0.,required-grad@corrected)/(grad@grad+.000002)
                    if np.any(corrected!=step):
                        d.ctrl[motors]=np.clip(d.ctrl[motors]+np.clip(corrected-step,-.24,.24),*m.actuator_ctrlrange[motors].T)
            if plant and free_middle_motors:
                # Brake the unused middle finger before its speed exhausts the WBC joint-limit margin.
                middle_velocity=d.qvel[wbc.act_vadr[free_middle_motors]]
                middle_active=np.abs(middle_velocity)>2.
                if middle_active.any():
                    middle_motors=np.asarray(free_middle_motors)[middle_active]
                    middle_speed=middle_velocity[middle_active]
                    middle_q=d.qpos[wbc.act_qadr[middle_motors]]
                    middle_braking=middle_q-np.sign(middle_speed)*np.minimum(.16,.025*(abs(middle_speed)-2.))
                    middle_refs=d.ctrl[middle_motors]
                    d.ctrl[middle_motors]=np.clip(np.where(middle_speed>0,np.minimum(middle_refs,middle_braking),np.maximum(middle_refs,middle_braking)),*m.actuator_ctrlrange[middle_motors].T)
            if plant and grip_trial.get("sampled_hands"):
                if i%servo_ticks==0: applied_hand_command=d.ctrl[wbc.hand_indices].copy()
                else: d.ctrl[wbc.hand_indices]=applied_hand_command
            if plant is None: mujoco.mj_step(m,d)
            else: plant.step(m,d)
            if plant and (grip_trial.get("bearing_pin") or grip_trial.get("inspect_pin")):
                threaded,clear=plant.pin_engagement()
                if grip_trial.get("trace_unthread"):
                    tip_in_hole,hole_bounds,straddled=plant.pin_tip_in_eyelet()
                    supported_grasp=(tray_lift is not None and plant.guide_pinch and plant.opposed and
                                     plant.support>.1 and press_streak>0 and max(spool_slip,handle_slip)<=5.)
                    if "initial_centerline_threaded" not in pin_audit:
                        pin_audit["initial_centerline_threaded"]=straddled
                    if supported_grasp and "centerline_at_first_grip" not in pin_audit:
                        pin_audit["centerline_at_first_grip"]=straddled
                    if not supported_grasp:
                        crossing_linked=False
                        crossing_seen=False
                    elif crossing_previous is not None and crossing_linked and crossing_previous[2]>=0.>tip_in_hole[2]:
                        blend=crossing_previous[2]/(crossing_previous[2]-tip_in_hole[2])
                        cut=(1.-blend)*crossing_previous[:2]+blend*tip_in_hole[:2]
                        crossing_seen=bool(np.all(np.abs(cut)<hole_bounds))
                        if crossing_seen: pin_audit.setdefault("tip_crossed_inside_under_grasp_s",t)
                    if supported_grasp:
                        if straddled: crossing_seen=False
                        crossing_linked=straddled
                        if crossing_seen and clear: pin_audit.setdefault("verified_top_exit_s",t)
                    crossing_previous=tip_in_hole.copy()
                if pin_audit["initial_threaded"] is None: pin_audit["initial_threaded"]=threaded
                if not threaded and pin_audit["first_unthreaded_s"] is None: pin_audit["first_unthreaded_s"]=t
                if tray_lift is not None and plant.guide_pinch and plant.opposed and press_streak>0:
                    if pin_audit["first_grip_s"] is None:
                        pin_audit.update(first_grip_s=t,threaded_at_grip=threaded)
                        if grip_trial.get("inspect_pin"): pin_audit["grasp_sweep"]=plant.pin_sweep()
                    if threaded: continuous_pin_grasp=True
                    if continuous_pin_grasp and clear and pin_audit["lifted_clear_under_grasp_s"] is None:
                        pin_audit["lifted_clear_under_grasp_s"]=t
                else: continuous_pin_grasp=False
            if plant and grip_trial.get("contact_lift"):
                for shelf in plant.shelves:
                    half=plant.model.geom_size[shelf]
                    local=(plant.data.flexvert_xpos-plant.data.geom_xpos[shelf])@plant.data.geom_xmat[shelf].reshape(3,3)
                    inside=np.all(abs(local[:,:2])<half[:2]-.001,axis=1)
                    top_gap=local[:,2]-half[2]-plant.model.flex_radius[0]
                    from_above=inside & ((top_gap>=0) | web_tray_tracking.get(shelf,False))
                    web_tray_tracking[shelf]=from_above
                    if from_above.any():
                        intrusion=float(-top_gap[from_above].min())
                        web_tray_depth=max(web_tray_depth,intrusion)
                        if intrusion>2*(half[2]+plant.model.flex_radius[0]): web_crossed_tray=True
                for contact in plant.data.contact:
                    if min(contact.geom)<0 or contact.dist>=0: continue
                    names=[plant.body_names[g] for g in contact.geom]
                    if any(n.startswith("lead_guide_") for n in names) and any(n.startswith("g1_b/wuji_right/r_index_finger_") for n in names):
                        lip_depth=max(lip_depth,-contact.dist)
                    if any(n.startswith("g1_b/wuji_right/r_thumb_") for n in names) and any(g in plant.shelves for g in contact.geom):
                        thumb_tray_depth=max(thumb_tray_depth,-contact.dist)
                        if any((plant.model.geom(int(g)).name or "").startswith("bedside_lead_shelf_rail") for g in contact.geom):
                            thumb_rail_depth=max(thumb_rail_depth,-contact.dist)
                unsupported_tail=unsupported_tail+dt if (plant.guide_pinch and plant.tail_shelf_n<.01 and
                    tray_lift is not None and plant.data.flexvert_xpos[-2:,2].mean()-tray_lift["tip_height"]>.005) else 0.
                longest_unsupported_tail=max(longest_unsupported_tail,unsupported_tail)
                if first_lift is not None and 0<=t-first_lift[0]<(1.0 if grip_trial.get("reseat_tail") or grip_trial.get("center_pinch") else .15) and i%2==0:
                    grasp_samples.append(dict(t=t,digit_n=plant.guide_load.tolist(),opposed=plant.guide_pinch,
                        tail_on_tray_n=plant.tail_shelf_n,cloth_on_fixture_n=plant.cloth_fixture_n,
                        friction_normal_demand_n=plant.required_normal.tolist(),
                        fixture_loads_n=dict(plant.fixture_loads),supported_material_n=dict(plant.supported_material),
                        tail_xyz=plant.data.flexvert_xpos[-2:].mean(axis=0).tolist(),lift_fraction=lift_clock))
                    if grip_trial.get("level_eyelet") and tray_lift is not None and "ring_start" in tray_lift:
                        pin=plant.data.geom("bedside_lead_shelf_eyelet_pin")
                        ring=.5*(plant.data.geom("pickup_eyelet_left").xpos+plant.data.geom("pickup_eyelet_right").xpos)
                        grasp_samples[-1].update(ring_from_pin_mm=(1000*(ring-pin.xpos)).tolist(),
                            ring_rise_mm=1000*float(ring[2]-tray_lift["ring_start"][2]),
                            receiver_rise_mm=1000*float(d.body(endpoints[3]).xpos[2]-tray_lift["origin"][1][2]),
                            receiver_target_rise_mm=1000*float(wbc.palm_world_position_targets[endpoints[3]][2]-tray_lift["origin"][1][2]),
                            ring_above_pin=bool(tray_lift.get("ring_above_pin")),
                            pin_engaged_at_grip=tray_lift.get("threaded_at_grip"),
                            pin_release_seen=tray_lift.get("pin_release_seen",False))
            expected=d.xpos[wrist]+d.xmat[wrist].reshape(3,3)@center_local
            slip=1000*np.linalg.norm(d.geom_xpos[pad]-expected)
            surface_gap=1000*mujoco.mj_geomDistance(m,d,pad,arm,1.,None)
            min_gap=min(min_gap,surface_gap)
            max_slip=max(max_slip,slip)
            pad_load=skin_load=0.
            support_load=0.
            reel_external_n=0.
            reel_digits=np.zeros(2)
            reel_normals=np.zeros((2,3))
            digit_load=np.zeros(2)
            dressing_normals=np.zeros((2,3))
            dressing_external_n=0.
            for ci,c in enumerate(d.contact):
                if grip_trial and min(c.geom)>=0:
                    b1,b2=m.geom_bodyid[c.geom]
                    if (b1 in reel_bodies)!=(b2 in reel_bodies):
                        other=b2 if b1 in reel_bodies else b1
                        if not m.body(other).name.startswith("g1_b/wuji_left/"):
                            wrench=np.zeros(6)
                            mujoco.mj_contactForce(m,d,ci,wrench)
                            reel_external_n+=wrench[0]
                if grip_trial and (arm in c.geom or handle in c.geom):
                    contact_force=np.zeros(6)
                    mujoco.mj_contactForce(m,d,ci,contact_force)
                    for g in c.geom:
                        body=m.body(m.geom_bodyid[g]).name
                        if arm in c.geom and body.startswith("g1_a/wuji_left/"): support_load+=contact_force[0]
                        if arm in c.geom and body.startswith("g1_a/wuji_right/"):
                            worst_forearm_finger_mm=max(worst_forearm_finger_mm,-1000*c.dist)
                        if handle in c.geom:
                            for k,digit in enumerate(digit_names[:2]):
                                if body.startswith("g1_b/wuji_left/l_"+digit+"_"):
                                    reel_digits[k]+=contact_force[0]
                                    reel_normals[k]+=contact_force[0]*c.frame[:3]*(1 if c.geom1==handle else -1)
                if not ({pad,tab}&set(c.geom)): continue
                wrench=np.zeros(6)
                mujoco.mj_contactForce(m,d,ci,wrench)
                if hand_geoms.intersection(c.geom): pad_load+=max(0.,wrench[0])
                else: dressing_external_n+=max(0.,wrench[0])
                for g in c.geom:
                    if g not in hand_geoms: continue
                    name=m.body(m.geom_bodyid[g]).name
                    for j,digit in enumerate(digit_names[:2]):
                        if "/r_"+digit+"_" in name:
                            digit_load[j]+=max(0.,wrench[0])
                            dressing_normals[j]+=wrench[0]*c.frame[:3]*(1 if c.geom1 in (pad,tab) else -1)
                if pad in c.geom and arm in c.geom: skin_load+=max(0.,wrench[0])
            if plant is not None:
                skin_load=plant.skin
                digit_load[:]=plant.hand_force
                reel_digits[:]=plant.grip_force
                support_load=plant.support
                reel_external_n=plant.external
            to_wound,wound_separation,last_on_wound=skin_in_pad(m,d,skin_point)
            if grip_trial and grip_trial.get("transfer_press"):
                transfer_gap=.001 if grip_trial.get("verified_transfer") else .018
                loaded_skin_time=loaded_skin_time+dt if phase>.90 and skin_load>.03 and wound_separation<transfer_gap and support_load>.1 else 0.
                if press is None and loaded_skin_time>=.08:
                    basis=d.geom_xmat[pad].reshape(3,3)
                    bodies=[m.body("g1_a/wuji_right/r_"+digit+"_tip_sensor_frame").id for digit in digit_names[:2]]
                    starts=[basis.T@(d.xpos[b]-d.geom_xpos[pad]) for b in bodies]
                    skin_sign=1 if to_wound[2]>0 else -1
                    lower=int(np.argmax([skin_sign*p[2] for p in starts]))
                    goals=[]
                    for k,(b,p) in enumerate(zip(bodies,starts)):
                        slots=np.array([s for s,j in enumerate(fj) if "/r_"+digit_names[k]+"_" in m.joint(j).name])
                        target=p.copy()
                        if k==lower:
                            side=int(np.argmin(m.geom_size[pad,:2]-np.abs(p[:2])))
                            target[side]=(1 if p[side]>=0 else -1)*(m.geom_size[pad,side]+.012)
                        else:
                            target[:2]+=np.clip(to_wound[:2]-p[:2],-.012,.012)
                            target[2]+=.002*skin_sign
                        goals.append((b,slots,p,target))
                    press=(t,lower,goals)
                if press:
                    pressed=last_on_wound and skin_load>.05 and digit_load[1-press[1]]>.05 and support_load>.1 and abs(surface_gap)<1.
                    press_streak=press_streak+dt if pressed else 0.
                    longest_press=max(longest_press,press_streak)
            loaded=(phase==1 and last_on_wound and slip<5. and abs(surface_gap)<1. and pad_load>.05 and skin_load>.01)
            if grip_trial: loaded=loaded and support_load>.1
            wound_contact=(grip_trial is not None and last_on_wound and abs(surface_gap)<1. and skin_load>.01
                           and min(digit_load)>.05 and support_load>.1)
            wound_hold=wound_hold+dt if wound_contact else 0.
            longest_wound_hold=max(longest_wound_hold,wound_hold)
            spool_slip=1000*np.linalg.norm(d.xpos[reel_body]-d.xpos[carrier_wrist]-d.xmat[carrier_wrist].reshape(3,3)@carrier_local)
            handle_slip=1000*np.linalg.norm(d.geom_xpos[handle]-d.xpos[carrier_wrist]-d.xmat[carrier_wrist].reshape(3,3)@handle_in_palm)
            if plant and grip_trial.get("contact_lift"):
                measured_gap=plant.tail_tray_gap() if tray_lift is not None and plant.shelves and plant.guide_pinch else None
                geometrically_clear=geometrically_clear+dt if (measured_gap is not None and measured_gap>=.005 and plant.tail_shelf_n<.01 and press_streak>0 and plant.opposed and max(spool_slip,handle_slip)<=5.) else 0.
                longest_geometrically_clear=max(longest_geometrically_clear,geometrically_clear)
                lifted=(tray_lift is not None and plant.data.flexvert_xpos[-2:,2].mean()-tray_lift["tip_height"]>=.005)
                simultaneous_clear=simultaneous_clear+dt if geometrically_clear>0 and lifted else 0.
                longest_simultaneous_clear=max(longest_simultaneous_clear,simultaneous_clear)
            if first_lift is not None and handoff_anchor is None:
                lift_slip_peak=max(lift_slip_peak,spool_slip)
                lift_handle_peak=max(lift_handle_peak,handle_slip)
            handle_peak=max(handle_peak,handle_slip)
            if grip_trial and grip_trial.get("record_grasp") and i==round(6./dt):
                palm_basis=d.xmat[carrier_wrist].reshape(3,3)
                measured_grasp=dict(t_s=t,local_center_m=(palm_basis.T@(d.xpos[reel_body]-d.xpos[carrier_wrist])).tolist(),
                                    local_rotation=(palm_basis.T@d.xmat[reel_body].reshape(3,3)).tolist(),
                                    fingers_rad={m.joint(j).name:float(d.qpos[m.jnt_qposadr[j]]) for j in m.actuator_trnid[bacts,0]},
                                    external_load_n=reel_external_n,slip_mm=spool_slip)
            if press is None or t<=press[0]: peak_prepress=max(peak_prepress,spool_slip)
            opposed=bool(min(reel_digits)>.05 and reel_normals[0]@reel_normals[1]<-.5*np.prod(np.linalg.norm(reel_normals,axis=1)))
            if plant is not None: opposed=plant.opposed
            opposed_pad=bool(min(digit_load)>.05 and dressing_normals[0]@dressing_normals[1]<-.5*np.prod(np.linalg.norm(dressing_normals,axis=1)))
            if spool_slip>=peak_spool_slip:
                rel=d.xmat[carrier_wrist].reshape(3,3).T
                handle_delta=rel@(d.geom_xpos[handle]-d.xpos[carrier_wrist])-handle_in_palm
                rotation=rel@d.xmat[reel_body].reshape(3,3)@reel_relative_rotation.T
                worst_slip_components=dict(time_s=t,center_mm=spool_slip,handle_center_mm=1000*np.linalg.norm(handle_delta),
                                           angle_deg=np.rad2deg(Rotation.from_matrix(rotation).magnitude()))
            peak_spool_slip=max(peak_spool_slip,spool_slip)
            support_on_roll=plant.spool_support_n if plant and grip_trial.get("assembly_load") else reel_external_n
            combined_streak=combined_streak+dt if press and press_streak>0 and opposed and support_on_roll<.01 and spool_slip<=5. else 0.
            longest_combined=max(longest_combined,combined_streak)
            if plant and grip_trial.get("pinch_snapshot") and not pinch_snapshot_saved:
                sample_time=grip_trial.get("pregrasp_snapshot_s")
                trigger=t>=sample_time if sample_time is not None else plant.guide_hold>=.01 and not plant.guide_pinch and press_streak>.08
                if trigger and grip_trial.get("clear_snapshot"):
                    trigger=plant.clear_receiver_snapshot()
                if trigger:
                    dest=Path(grip_trial["pinch_snapshot"])
                    mujoco.mj_saveModel(plant.model,str(dest.with_suffix(".mjb")))
                    np.savez_compressed(dest.with_suffix(".npz"),qpos=plant.data.qpos.copy(),qvel=plant.data.qvel.copy(),time_s=t,
                                        contact_points=plant.guide_points.copy(),contact_load_n=plant.guide_load.copy(),
                                        contact_normals=plant.guide_normals.copy(),spool_slip_mm=spool_slip)
                    pinch_snapshot_saved=True
            if plant and plant.guide_hold>0:
                reception_time+=dt
                if press_streak>0: press_overlap+=dt
                reception_peak=max(reception_peak,spool_slip)
                handle_reception_peak=max(handle_reception_peak,handle_slip)
                guide_clear=not grip_trial.get("receiver_clearance") or plant.guide_core_overlap<=0
                undocked=not grip_trial.get("docked_pickup") or (plant.rest_force<.005 and d.xpos[reel_body,2]-initial[reel+2]>=.008)
                eyelet_free=(crossing_seen and clear and pin_audit.get("initial_centerline_threaded",False)) if grip_trial.get("trace_unthread") else (not grip_trial.get("bearing_pin") or pin_audit["lifted_clear_under_grasp_s"] is not None)
                tray_clear=not grip_trial.get("trace_unthread") or simultaneous_clear>0
                four_streak=four_streak+dt if tray_clear and eyelet_free and undocked and combined_streak>0 and handle_slip<=5. and plant.guide_pinch and plant.cross_depth<=0 and guide_clear and plant.tail_shelf_n<.01 and (not grip_trial.get("assembly_load") or plant.cloth_fixture_n<.01) else 0.
                longest_four=max(longest_four,four_streak)
            else: four_streak=0.
            if release_started is None:
                if press_streak>0 and pressure_acquired_s is None: pressure_acquired_s=t
                if pressure_acquired_s is not None and press_streak<=0:
                    pressure_gap_after_first_press_s+=dt
                    faults=dict(off_wound=not last_on_wound,skin_unloaded=skin_load<=.05,
                                pressing_digit_unloaded=digit_load[1-press[1]]<=.05,support_unloaded=support_load<=.1,
                                pad_gap=abs(surface_gap)>=1.)
                    for name,flag in faults.items(): press_fault_steps[name]+=int(flag)
                    if first_press_loss is None:
                        first_press_loss=dict(t=t,causes=[name for name,flag in faults.items() if flag],
                                             skin_n=float(skin_load),pressing_digit_n=float(digit_load[1-press[1]]),
                                             support_n=float(support_load),wound_gap_mm=float(1000*wound_separation))
                peak_loaded_spool_slip=max(peak_loaded_spool_slip,spool_slip)
                if reception_time>0 and press_streak<=0: pressure_gap_after_pickup_s+=dt
            both_hold=both_hold+dt if opposed_pad and dressing_external_n<.01 and slip<5. and support_load>.1 and opposed and spool_slip<5. and reel_external_n<.01 else 0.
            longest_both_hold=max(longest_both_hold,both_hold)
            if settle:
                Ra=d.xmat[wrist].reshape(3,3)
                Rb=d.xmat[carrier_wrist].reshape(3,3)
                local=np.array([Ra.T@(d.geom_xpos[pad]-d.xpos[wrist]),Rb.T@(d.xpos[reel_body]-d.xpos[carrier_wrist])])
                orient=np.array([Ra.T@d.geom_xmat[pad].reshape(3,3),Rb.T@d.xmat[reel_body].reshape(3,3)])
                carrying=opposed_pad and opposed and support_load>.1 and dressing_external_n<.01 and reel_external_n<.01
                if carrying: history.append((local.copy(),orient.copy()))
                else: history.clear()
                if captured is None and t>=1.65 and len(history)==history.maxlen and d.qpos[reel+2]-initial[reel+2]>.01:
                    delta=max(np.linalg.norm(p-local,axis=1).max() for p,_ in history)
                    angles=np.array([o for _,o in history])@orient.transpose(0,2,1)
                    rotation=np.arccos(np.clip((np.trace(angles,axis1=-2,axis2=-1)-1)/2,-1,1)).max()
                    if delta<.001 and rotation<np.deg2rad(3):
                        captured=(t,local.copy(),orient.copy(),d.xpos[reel_body].copy())
                        motion_start=t
                if captured is not None:
                    error=np.linalg.norm(local-captured[1],axis=1)
                    angles=orient@captured[2].transpose(0,2,1)
                    rotation=np.arccos(np.clip((np.trace(angles,axis1=-2,axis2=-1)-1)/2,-1,1)).max()
                    settled_streak=settled_streak+dt if carrying and max(error)<.005 and rotation<np.deg2rad(15) else 0.
                    longest_settled=max(longest_settled,settled_streak)
                    carrier_motion=max(carrier_motion,np.linalg.norm(d.xpos[reel_body]-captured[3]))
            held=held+dt if loaded else 0.
            longest=max(longest,held)
            if use_wbc and motion_start is None and not settle:
                stable_start=stable_start+dt if min(digit_load)>.05 and slip<5. else 0.
                if stable_start>=.10-1.e-8: motion_start=t
            last_digits=digit_load
            if i%(10 if grip_trial else 100)==0: traces.append(dict(t=t,phase=phase,pad_slip_mm=slip,forearm_gap_mm=surface_gap,hand_n=pad_load,skin_n=skin_load,
                                                                    spool_displacement_mm=(1000*np.linalg.norm(d.qpos[reel:reel+3]-initial[reel:reel+3]) if reel is not None else None),
                                                                    supporting_hand_n=support_load,carrier_digit_n=reel_digits.tolist(),
                                                                    covers_wound=last_on_wound,wound_in_pad_mm=(1000*to_wound).tolist(),
                                                                    marked_skin_to_pad_mm=1000*wound_separation,
                                                                    carrier_opposed=opposed,spool_slip_mm=spool_slip,reel_external_n=reel_external_n,
                                                                    dressing_opposed=opposed_pad,dressing_external_n=dressing_external_n,
                                                                    reel_height_change_mm=(1000*(d.qpos[reel+2]-initial[reel+2]) if reel is not None else None),
                                                                    thumb_n=digit_load[0],index_n=digit_load[1]))
            if plant and i%10==0 and entry_ref is not None:
                if grip_trial.get("ankle_balance"):
                    traces[-1].update(b_ankle_roll_rad_s=d.qvel[roll_dofs].tolist(),capture_margin_m=capture_margin)
                offsets=plant.tab_contact_offsets(tips)
                grip_rot=plant.data.geom_xmat[plant.tab].reshape(3,3)
                traces[-1]["receiving_surface_in_tab_mm"]=[(1000*grip_rot.T@(tip.xpos+offset-plant.data.geom_xpos[plant.tab])).tolist() for tip,offset in zip(tips,offsets)]
                traces[-1]["receiving_digit_load_n"]=plant.guide_load.tolist()
            if plant and i%10==0 and grip_trial.get("contact_path"):
                traces[-1].update(opposed_receiving=plant.guide_pinch,receiving_load_n=plant.guide_load.tolist(),
                                  spool_material_n=plant.spool_material_n,spool_support_n=plant.spool_support_n,
                                  cloth_fixture_n=plant.cloth_fixture_n,pressure_streak_s=press_streak,path_clock=path_clock,
                                  four_hand_streak_s=four_streak)
            if plant and i%10==0 and grip_trial.get("surface_pinch"):
                traces[-1].update(receiving_load_n=plant.guide_load.tolist(),opposed_receiving=plant.guide_pinch,
                                  receiving_edge_points_m=[p.tolist() if f>.001 else None for p,f in zip(plant.guide_points,plant.guide_load)],
                                  receiving_normal_dot=float(plant.guide_normals[0]@plant.guide_normals[1]),
                                  terminal_shelf_n=plant.tail_shelf_n,carrier_contact_centers_m=plant.handle_points.tolist(),
                                  carrier_contact_normals=plant.handle_normals.tolist(),pressure_streak_s=press_streak)
            if plant and grip_trial.get("strict_screen") and first_limit_violation is None:
                breaches=[]
                if plant.min_pinky_gap<0: breaches.append("pinky_forearm")
                if plant.cross_depth>0: breaches.append("robot_robot")
                if peak_loaded_spool_slip>5.: breaches.append("spool_slip")
                if pressure_gap_after_pickup_s>0 or pressure_gap_after_first_press_s>0: breaches.append("pressure_interrupted")
                if breaches:
                    first_limit_violation=dict(time_s=t,breaches=breaches,spool_slip_mm=spool_slip,
                        skin_n=skin_load,support_n=support_load,on_wound=last_on_wound,opposed_tail=plant.guide_pinch,
                        pressure_streak_s=press_streak,minimum_pinky_gap_mm=1000*plant.min_pinky_gap)
            if first_limit_violation is not None and t>=first_limit_violation["time_s"]+.2: break
            if slip>40 or any(d.warning.number) or (plant and any(plant.data.warning.number)): break
            if grip_trial and grip_trial.get("save_precontact") and phase>=.98 and skin_load<.01 and .003<wound_separation<.012 and min(digit_load)>.05:
                selected=[m.joint(j).name for j in range(m.njnt) if m.joint(j).name.startswith("g1_a/") or m.joint(j).name in ("dressing_pad_free","training_elbow_hinge")]
                saved=dict(joints={n:[d.joint(n).qpos.tolist(),d.joint(n).qvel.tolist()] for n in selected},phase=phase,normal_trim=normal_trim,time_s=t,
                           gap_mm=1000*wound_separation,skin_force_n=skin_load)
                saved["controller"]=dict(center_local=center_local.tolist(),pad_rot_local=pad_rot_local.tolist(),
                        tip_refs={n:x.tolist() for n,x in tip_refs.items()},skin_point=skin_point.tolist(),
                        qref={n:wbc.qref[m.jnt_qposadr[m.joint(n).id]:m.jnt_qposadr[m.joint(n).id]+d.joint(n).qpos.size].tolist() for n in selected},
                        fk={n:target_fk.joint(n).qpos.tolist() for n in selected},
                        world_pos={n:x.tolist() for n,x in wbc.palm_world_position_targets.items() if n.startswith("g1_a/")},
                        world_rot={n:x.tolist() for n,x in wbc.palm_world_rotation_targets.items() if n.startswith("g1_a/")})
                Path(grip_trial["save_precontact"]).write_text(json.dumps(saved,indent=2))
                break
            if grip_trial and grip_trial.get("screen_prepress") and press is None and spool_slip>5.: break
        failure_state=None
        if failure and grip_trial:
            bounded=[j for j in range(m.njnt) if m.jnt_limited[j] and m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE]
            margins={m.joint(j).name:min(d.joint(m.joint(j).name).qpos[0]-m.jnt_range[j,0],
                         m.jnt_range[j,1]-d.joint(m.joint(j).name).qpos[0]) for j in bounded}
            limits=wbc.last_numeric
            contradictions=np.flatnonzero(limits["acc_lo"]>limits["acc_hi"])
            failure_state=dict(closest_joint_limits_rad=sorted(margins.items(),key=lambda p:p[1])[:5],
                              worst_contact_bodies=([m.body(m.geom_bodyid[g]).name for g in min(d.contact,key=lambda c:c.dist).geom] if d.ncon else []),
                              worst_contact_geoms=([m.geom(g).name for g in min(d.contact,key=lambda c:c.dist).geom] if d.ncon else []),
                              acceleration_bounds_conflict=[m.joint(m.dof_jntid[k]).name for k in contradictions],
                              pelvis_up_z=[float(d.body(agent+"/pelvis").xmat.reshape(3,3)[2,2]) for agent in ("g1_a","g1_b")],
                              worst_contact_mm=min((1000*c.dist for c in d.contact),default=None),
                              forearm_hinge_rad=float(d.joint("training_elbow_hinge").qpos[0]))
        trials.append(dict(mode=mode,pinch_mm=pinch_mm,end_s=t,last_phase=phase,min_forearm_gap_mm=min_gap,
                           longest_loaded_wound_coverage_s=longest_wound_hold,
                           longest_both_objects_held_with_support_s=longest_both_hold,
                           worst_operating_hand_forearm_penetration_mm=worst_forearm_finger_mm,
                           press_started_s=press[0] if press else None,longest_measured_press_s=longest_press,
                           maximum_prepress_spool_slip_mm=peak_prepress,
                           approach_started_s=feed_start[0] if feed_start else None,approach_displacement_m=feed_distance,
                           bedside_handoff_gate_opened=handoff_anchor is not None,
                           bedside_handoff_s=handoff_time,minimum_lead_placement_gap_m=min_lead_gap,
                           initial_lead_placement_gap_m=first_lead_gap,terminal_delivered_to_forearm=forearm_reached,
                           minimum_loaded_lead_gap_m=min_loaded_lead_gap,
                           closure_press_armed=closure_contact,release_started_s=release_started,
                           worst_slip_components=worst_slip_components,first_limit_violation=first_limit_violation,pressure_gap_after_pickup_s=pressure_gap_after_pickup_s,
                           pressure_acquired_s=pressure_acquired_s,pressure_gap_after_first_press_s=pressure_gap_after_first_press_s,
                           pinch_repair_started_s=repair_started,pinch_repair_stage=repair_stage,
                           first_press_loss=first_press_loss,pressure_fault_duration_s={k:v*dt for k,v in press_fault_steps.items()},
                           tray_lift_started_s=None if first_lift is None else first_lift[0],tray_lift_clock=lift_clock,tray_lift_attempts=lift_attempts,
                           measured_tail_lift_mm=1000*lift_peak,initial_lift_fixture_n=None if first_lift is None else first_lift[1],
                           peak_spool_slip_before_withdrawal_mm=peak_loaded_spool_slip,
                           transfer_path=(dict(reachable_fraction=(len(paired_path["refs"])-1)/20,executed_reference_fraction=path_clock/20,
                                               audited_pinky_clearance_mm=paired_path.get("audited_gap_mm"),pivot_angle_rad=paired_path["pivot_angle"],blocked=paired_path["blocked"],detour_m=paired_path["detour_m"],
                                               seam_angle_deg=paired_path["seam_angle_deg"]) if paired_path is not None else None),
                           commanded_wrap_angle_rad=wrap_angle,
                           pin_audit=pin_audit if grip_trial and (grip_trial.get("bearing_pin") or grip_trial.get("inspect_pin")) else None,
                           pregrasp_reference_fraction=float(entry_fraction) if entry is not None else None,
                           index_actuator_count=len(index_motors) if grip_trial and grip_trial.get("index_edge") else None,
                           index_edge_started_s=edge_started,index_edge_seated=edge_seated,
                           maximum_lift_reference_fraction=peak_lift_clock,loaded_tail_clear_s=longest_unsupported_tail,
                           opposed_geometric_clear_s=longest_geometrically_clear,index_guide_penetration_mm=1000*lip_depth,
                           lift_contact_samples=grasp_samples,
                           flexible_plant=plant.report() if plant else None,
                           maximum_episode_spool_slip_mm=peak_spool_slip,longest_press_while_holding_reel_s=longest_combined,
                           measured_grasp=measured_grasp,
                           longest_four_hand_contact_s=longest_four,peak_slip_during_reception_mm=reception_peak if plant and plant.guide_longest else None,
                           peak_handle_slip_during_reception_mm=handle_reception_peak if reception_time else None,
                           web_crossed_tray=web_crossed_tray if plant and grip_trial.get("contact_lift") else None,
                           web_tray_top_penetration_mm=1000*web_tray_depth if plant and grip_trial.get("contact_lift") else None,
                           thumb_tray_penetration_mm=1000*thumb_tray_depth if plant and grip_trial.get("contact_lift") else None,
                           longest_loaded_lift_with_clearance_s=longest_simultaneous_clear,clear_lead_transfer_started_s=first_clear_transfer,maximum_episode_handle_slip_mm=handle_peak,
                           peak_lift_spool_slip_mm=lift_slip_peak if first_lift else None,peak_lift_handle_slip_mm=lift_handle_peak if first_lift else None,thumb_rail_penetration_mm=1000*thumb_rail_depth if plant and grip_trial.get("contact_lift") else None,
                           loaded_reception_s=reception_time,loaded_reception_with_pressure_s=press_overlap,
                           post_settle_started_s=captured[0] if captured else None,
                           longest_unsupported_post_settle_hold_s=longest_settled,post_settle_carrier_travel_mm=1000*carrier_motion,
                           failure_state=failure_state,
                           motion_start_s=motion_start,solver_failure=failure,solver_retries=retries,regrasp_steps=regrasp_steps,
                           wound_projected_inside_pad_at_end=last_on_wound,
                           max_slip_mm=max_slip,longest_supported_placement_s=longest,passed=bool(longest>=.5 and not any(d.warning.number)),
                           warnings=d.warning.number.tolist(),samples=traces))
    return dict(scope=("Flexible payout roll with free tail; rigid-model WBC. Skin, support and digit loads are measured on the flexible plant." if grip_trial and grip_trial.get("loaded_roll") else "Joint inverse-dynamics WBC with dynamic bodies. Cloth omitted during dressing delivery." if use_wbc else
                      "Free dressing and elbow; position-controlled finger actuators. The other robot joints and reel are prescribed and the cloth is absent for this delivery-only test."),
                wbc_period_s=(.005 if tactile else .02) if use_wbc else None,tactile_feedback=tactile,
                lift_height_m=best["height_m"],lateral_offset_m=best["lateral_m"],initial=plan["initial"],trials=trials,
                conditional_grip_initialization=grip_trial)
