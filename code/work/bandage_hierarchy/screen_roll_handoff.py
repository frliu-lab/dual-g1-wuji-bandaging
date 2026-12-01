"""Find two-pad receiving poses on the occupied spindle before measured tracking loss."""
import copy
import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def screen(model,seed,names,tracks,positions,relative,wrist,opposite=False,bimanual=False,base_yaw=0.,late=False,sensor_pads=False,tripod=False,gravity_azimuth=False):
    d=copy.copy(seed)
    joints=[j for j in range(model.njnt) if model.joint(j).name.startswith(("g1_b/right_","g1_b/wuji_right/r_thumb_","g1_b/wuji_right/r_index_finger_"))]
    if bimanual:
        joints.extend(j for j in range(model.njnt) if model.joint(j).name.startswith(("g1_b/waist_","g1_b/left_shoulder","g1_b/left_wrist","g1_b/left_elbow")))
    if sensor_pads:
        joints.extend(j for j in range(model.njnt) if model.joint(j).name.startswith(("g1_b/wuji_right/r_middle","g1_b/wuji_right/r_ring","g1_b/wuji_right/r_pinky")))
    q,v=model.jnt_qposadr[joints],model.jnt_dofadr[joints]
    gq=np.array([model.joint(n).qposadr[0] for n in names])
    pads=["g1_b/wuji_right/r_thumb","g1_b/wuji_right/r_index_finger"]
    if tripod:
        pads.append("g1_b/wuji_right/r_middle_finger")
    sites=[model.site(p+"_tip").id for p in pads]
    surface="_tip_sensor_frame" if sensor_pads else "_distal"
    distal=[[g for g in range(model.ngeom) if model.geom_contype[g] and model.body(model.geom_bodyid[g]).name==p+surface] for p in pads]
    handle=model.geom("receiving_handle_prototype" if opposite else "bandage_handle_prototype").id
    old_margins=model.geom_margin.copy()
    model.geom_margin[:]=np.maximum(old_margins,.003)
    receiver={b for b in range(model.nbody) if model.body(b).name.startswith(("g1_b/right_","g1_b/wuji_right/"))}
    movable=({b for b in range(model.nbody) if model.body(b).name.startswith("g1_b/")} if bimanual else receiver)
    def point_jac(pos,b):
        J=np.zeros((3,model.nv))
        if b in movable: mujoco.mj_jac(model,d,J,None,pos,b)
        return J[:,v]
    reports=[]
    for phase in ((.40,.50,.60,.68) if late else (.12,.20,.28)):
        ix=round(phase*(len(tracks)-1))
        d.qpos[:]=seed.qpos
        d.qpos[gq]=tracks[ix]
        mujoco.mj_kinematics(model,d)
        orient=d.body(wrist).xmat.reshape(3,3)@relative.T
        carry_position=d.body(wrist).xpos.copy()
        carry_rotation=d.body(wrist).xmat.reshape(3,3).copy()
        if base_yaw:
            base=d.joint("g1_b/floating_base").qpos
            towards=positions[ix][:2]-base[:2]
            towards/=np.linalg.norm(towards)
            base[:2]+=.08*towards
            turn=Rotation.from_euler("z",base_yaw,degrees=True)
            base[3:]=np.roll((turn*Rotation.from_quat(np.roll(base[3:],-1))).as_quat(),1)
        quat=np.zeros(4)
        mujoco.mju_mat2Quat(quat,orient.ravel())
        d.joint("bandage_spool_free").qpos[:]=np.r_[positions[ix],quat]
        reference=d.qpos[q].copy()
        candidates=[]
        axial_points=(.032,.050,.065,.080,.097) if sensor_pads else (.032,.097)
        for z in [(-p if opposite else p) for p in axial_points]:
            if gravity_azimuth:
                gravity=orient.T@model.opt.gravity
                aligned=np.rad2deg(np.arctan2(gravity[1],gravity[0]))
                angles=[(aligned+a)%360 for a in (-12,0,12,168,180,192)]
            else:
                angles=range(0,360,60)
            for az in angles:
                a=np.deg2rad(az)
                normal=orient@np.array([np.cos(a),np.sin(a),0.])
                center=positions[ix]+z*orient[:,2]
                targets=np.array([center+.012*normal,center-.012*normal])
                if tripod:
                    third_z=np.clip(z-np.sign(z)*.025,-.099,-.031) if opposite else np.clip(z-.025,.031,.099)
                    third=positions[ix]+third_z*orient[:,2]-.012*normal
                    targets=np.vstack((targets,third))
                def residual(x):
                    d.qpos[q]=x
                    mujoco.mj_kinematics(model,d)
                    values=np.r_[(d.site_xpos[sites]-targets).ravel(),.0008*(x-reference)]
                    if bimanual:
                        values=np.r_[values,3*(d.body(wrist).xpos-carry_position),
                                     .18*Rotation.from_matrix(d.body(wrist).xmat.reshape(3,3)@carry_rotation.T).as_rotvec()]
                    return values
                def jac(x):
                    d.qpos[q]=x
                    mujoco.mj_kinematics(model,d)
                    mujoco.mj_comPos(model,d)
                    blocks=[]
                    for site in sites:
                        J=np.zeros((3,model.nv))
                        mujoco.mj_jacSite(model,d,J,None,site)
                        blocks.append(J[:,v])
                    blocks.append(.0008*np.eye(len(q)))
                    if bimanual:
                        jp,jr=np.zeros((3,model.nv)),np.zeros((3,model.nv))
                        mujoco.mj_jacBody(model,d,jp,jr,model.body(wrist).id)
                        blocks.extend((3*jp[:,v],.18*jr[:,v]))
                    return np.vstack(blocks)
                lo,hi=model.jnt_range[joints].T
                fit=least_squares(residual,np.clip(reference,lo,hi),jac=jac,bounds=(lo,hi),max_nfev=70)
                d.qpos[q]=fit.x
                best_pose=fit.x.copy()
                best_score=np.inf
                for _ in range(36):
                    mujoco.mj_kinematics(model,d)
                    mujoco.mj_comPos(model,d)
                    mujoco.mj_collision(model,d)
                    blocks=[.004*np.eye(len(v))]
                    goals=[.004*(reference-d.qpos[q])]
                    collision_cost=0.
                    carry_error=0.
                    if bimanual:
                        jp,jr=np.zeros((3,model.nv)),np.zeros((3,model.nv))
                        mujoco.mj_jacBody(model,d,jp,jr,model.body(wrist).id)
                        pe=carry_position-d.body(wrist).xpos
                        ae=Rotation.from_matrix(carry_rotation@d.body(wrist).xmat.reshape(3,3).T).as_rotvec()
                        blocks.extend((3*jp[:,v],.18*jr[:,v]))
                        goals.extend((3*pe,.18*ae))
                        carry_error=3*np.linalg.norm(pe)+.18*np.linalg.norm(ae)
                    for c in d.contact:
                        if min(c.geom)<0 or c.dist>.002: continue
                        b0,b1=model.geom_bodyid[c.geom]
                        if b0 not in receiver and b1 not in receiver: continue
                        if handle in c.geom and any(g in group for g in c.geom for group in distal): continue
                        J=c.frame[:3]@(point_jac(c.pos,b1)-point_jac(c.pos,b0))
                        blocks.append(3.*J[None,:])
                        goals.append([3.*(.002-c.dist)])
                        collision_cost=max(collision_cost,.002-c.dist)
                    errors=[]
                    for digit,group in enumerate(distal):
                        choices=[]
                        for geom in group:
                            pts=np.zeros(6)
                            dist=mujoco.mj_geomDistance(model,d,handle,geom,.20,pts)
                            choices.append((dist,geom,pts))
                        dist,g,pts=min(choices,key=lambda it:it[0])
                        J=point_jac(pts[3:],model.geom_bodyid[g])
                        delta=targets[digit]-pts[3:]
                        blocks.append(J)
                        goals.append(delta)
                        errors.append(np.linalg.norm(delta))
                    score=3*collision_cost+max(errors)+carry_error
                    if score<best_score:
                        best_score,best_pose=score,d.qpos[q].copy()
                    dq=np.linalg.lstsq(np.vstack(blocks),np.concatenate(goals),rcond=None)[0]
                    d.qpos[q]=np.clip(d.qpos[q]+np.clip(.5*dq,-.065,.065),lo,hi)
                d.qpos[q]=best_pose
                mujoco.mj_forward(model,d)
                if tripod or gravity_azimuth:
                    # Seat each tactile surface by its signed distance while holding both wrists.
                    columns=[i for i,j in enumerate(joints) if model.joint(j).name.startswith("g1_b/wuji_right/")]
                    for _ in range(16):
                        rows=[]
                        gaps_now=[]
                        for group in distal:
                            pts=np.zeros(6)
                            g=group[0]
                            gap=mujoco.mj_geomDistance(model,d,handle,g,.1,pts)
                            if abs(gap)<1.e-10: break
                            rows.append((pts[3:]-pts[:3])@point_jac(pts[3:],model.geom_bodyid[g])[:,columns]/gap)
                            gaps_now.append(gap)
                        if len(rows)!=len(distal) or max(map(abs,gaps_now))>.005: break
                        if max(map(abs,gaps_now))<.00015: break
                        A=np.array(rows)
                        delta=-A.T@np.linalg.solve(A@A.T+1.e-6*np.eye(len(A)),gaps_now)
                        d.qpos[q[columns]]=np.clip(d.qpos[q[columns]]+np.clip(.65*delta,-.035,.035),lo[columns],hi[columns])
                        mujoco.mj_forward(model,d)
                    best_pose=d.qpos[q].copy()
                gaps=[]
                normals=[]
                for group in distal:
                    choices=[]
                    for geom in group:
                        pts=np.zeros(6)
                        distance=mujoco.mj_geomDistance(model,d,handle,geom,.20,pts)
                        direction=(pts[3:]-pts[:3])/distance if abs(distance)>1.e-9 else np.zeros(3)
                        choices.append((distance,direction))
                    distance,direction=min(choices,key=lambda pair:pair[0])
                    gaps.append(1000*distance)
                    normals.append(direction)
                worst=0.
                pair=[]
                for c in d.contact:
                    if min(c.geom)<0 or c.dist>=-worst: continue
                    bodies=[model.body(model.geom_bodyid[g]).name for g in c.geom]
                    if not any(n.startswith(("g1_b/right_","g1_b/wuji_right/")) for n in bodies): continue
                    if handle in c.geom and any(g in group for g in c.geom for group in distal): continue
                    worst=-c.dist
                    pair=bodies
                cosine=float(normals[0]@normals[1])
                pe_mm=1000*np.linalg.norm(d.body(wrist).xpos-carry_position)
                ae_deg=np.rad2deg(Rotation.from_matrix(carry_rotation@d.body(wrist).xmat.reshape(3,3).T).magnitude())
                passed=max(gaps)<=.5 and min(gaps)>=-1 and cosine<-.5 and worst<.001 and pe_mm<1. and ae_deg<2.
                candidates.append(dict(z_mm=1000*z,azimuth_deg=az,distal_gaps_mm=gaps,normal_dot=cosine,
                                 unintended_penetration_mm=1000*worst,worst_pair=pair,static_candidate=bool(passed),
                                 tip_target_error_mm=(1000*np.linalg.norm(d.site_xpos[sites]-targets,axis=1)).tolist(),
                                 carrying_wrist_error_mm=pe_mm,carrying_wrist_angle_deg=ae_deg,receiving_q_rad=best_pose.tolist()))
                if passed and sensor_pads:
                    from probe_receiving_grasp import approach,probe
                    model.geom_margin[:]=old_margins
                    mujoco.mj_forward(model,d)
                    candidates[-1]["isolated_receiving_hand_gravity_trials"]=probe(model,d,handle,distal)
                    candidates[-1]["local_finger_approach"]=approach(model,d,handle,distal)
                    path_peak=0.
                    carry_drift=0.
                    path_pair=[]
                    for fraction in np.linspace(0.,1.,65):
                        d.qpos[q]=reference+fraction*(best_pose-reference)
                        mujoco.mj_forward(model,d)
                        carry_drift=max(carry_drift,np.linalg.norm(d.body(wrist).xpos-carry_position))
                        for c in d.contact:
                            if min(c.geom)<0 or -c.dist<=path_peak: continue
                            bodies=model.geom_bodyid[c.geom]
                            if not any(b in receiver for b in bodies): continue
                            if handle in c.geom and any(g in group for g in c.geom for group in distal): continue
                            path_peak=-c.dist
                            path_pair=[model.body(b).name for b in bodies]
                    candidates[-1]["straight_joint_approach"]=dict(samples=65,unintended_penetration_mm=1000*path_peak,
                        worst_pair=path_pair,carrying_wrist_drift_mm=1000*carry_drift)
                    model.geom_margin[:]=np.maximum(old_margins,.003)
        reports.append(dict(path_fraction=phase,candidates=candidates))
    model.geom_margin[:]=old_margins
    return dict(scope="Static receiving poses on the replayed occupied handle. Approach motion, load transfer and continued hold are untested.",
                opposite_handle_prototype=opposite,joint_waist_and_arms=bimanual,contact_surface=surface,base_yaw_deg=base_yaw,
                base_forward_offset_mm=80 if base_yaw else 0,joints=[model.joint(j).name for j in joints],samples=reports)
