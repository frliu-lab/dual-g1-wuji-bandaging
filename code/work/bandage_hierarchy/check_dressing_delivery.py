"""Release the dressing to gravity and drive a screened A-arm delivery trajectory."""
import copy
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


def configure_flat_grip(model,data,bank):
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


def run(root,source,seed,plan,checkpoint_errors=None,use_wbc=False,tactile=False,grip_trial=None):
    scene=copy.deepcopy(root)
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
    m=mujoco.MjModel.from_xml_string(ET.tostring(scene,encoding="unicode"))
    d=mujoco.MjData(m)
    for j in range(m.njnt):
        name=m.joint(j).name
        other=mujoco.mj_name2id(source,mujoco.mjtObj.mjOBJ_JOINT,name)
        if other>=0:
            d.joint(name).qpos[:]=seed.joint(name).qpos
            d.joint(name).qvel[:]=seed.joint(name).qvel
    if grip_trial:
        apply_grip(d,grip_trial)
    initial=d.qpos.copy()
    initial_vel=d.qvel.copy()
    mujoco.mj_forward(m,d)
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
    skin_point=upper_skin_point(m,d)
    handle=m.geom("bandage_handle_prototype").id
    reel_index=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,"bandage_spool_free")
    reel=m.jnt_qposadr[reel_index] if reel_index>=0 else None
    carrier_wrist=m.body("g1_b/wuji_left/l_wrist").id
    reel_body=m.body("bandage_spool").id
    reel_bodies={reel_body,m.body("payout_drum").id}
    carrier_local=d.xmat[carrier_wrist].reshape(3,3).T@(d.xpos[reel_body]-d.xpos[carrier_wrist])
    carrier_start=d.xpos[carrier_wrist].copy()
    wrist=m.body("g1_a/wuji_right/r_wrist").id
    center_local=d.xmat[wrist].reshape(3,3).T@(d.geom_xpos[pad]-d.xpos[wrist])
    acts=[a for a in range(m.nu) if m.actuator(a).name.startswith("g1_a/wuji_right/")]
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
            return any(model.body(model.geom_bodyid[g]).name.startswith(("g1_a/","g1_b/")) for g in contact.geom if g>=0)
        endpoints=["g1_a/wuji_left/l_wrist","g1_a/wuji_right/r_wrist","g1_b/wuji_left/l_wrist","g1_b/wuji_right/r_wrist"]
        stance=grip_trial.get("stance_weight") if grip_trial else None
        feet=[f"g1_{agent}/{side}_ankle_roll_link" for agent in ("a","b") for side in ("left","right")] if stance else []
        wbc=JointWBC(m,initial,palm_names=endpoints+feet,contact_filter=robot_contact)
        if stance:
            wbc.palm_position_weights[4:]=10*stance
            wbc.palm_rotation_weights[4:]=stance
            for j in range(m.njnt):
                if any(part in m.joint(j).name for part in ("_ankle_","_knee_","_hip_")):
                    wbc.weights[m.jnt_dofadr[j]]=stance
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
            if grip_trial.get("flat_carrier"):
                bacts=[a for a in range(m.nu) if m.actuator(a).name.startswith("g1_b/wuji_left/")]
                wbc.force_control_indices-=set(bacts)
                wbc.hand_commands[bacts]=grip_trial["flat_carrier"]["command"]
                if grip_trial.get("separate_hands"):
                    wbc.hand_position_mode=False
                    wbc.force_control_indices=set(wbc.hand_indices)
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
        last_on_wound=False
        stable_start=0.
        motion_start=None
        transport_clock=0.
        last_digits=np.zeros(2)
        slip=0.
        restore=bool(grip_trial and grip_trial.get("restore_frame"))
        failure=None
        retries=0
        regrasp_steps=0
        traces=[]
        for i in range(round(6.4/dt)):
            t=i*dt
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
                    if grip_trial and len(wbc.cache)>8:
                        del wbc.cache[next(iter(wbc.cache))]
                    wbc.qref[q]=target
                    wbc.qref[fq]=command
                    if grip_trial:
                        blend=1. if grip_trial.get("blend_torque") else min(1.,t/.15)
                        wbc.hand_commands[acts]=(1-blend)*initial[fq]+blend*np.asarray(grip_trial["fitted_reference"])
                        flat=grip_trial.get("flat_carrier") or {}
                        if grip_trial.get("raise_carrier_mm"):
                            lift=np.clip((t-.15)/1.25,0.,1.)
                            shift=.001*grip_trial["raise_carrier_mm"]*lift*lift*(3.-2.*lift)
                            wbc.palm_world_position_targets[m.body(carrier_wrist).name]=carrier_start+np.r_[0.,0.,shift]
                        if flat.get("ramp_s"):
                            ramp=min(1.,t/flat["ramp_s"])
                            wbc.hand_commands[bacts]=(1-ramp)*initial[wbc.act_qadr[bacts]]+ramp*np.array(flat["command"])
                    mujoco.mj_forward(m,d)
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
                            previous=wbc.palm_world_position_targets.get(m.body(wrist).name,target_fk.xpos[wrist])
                            delta=wrist_goal-previous
                            wbc.palm_world_position_targets[m.body(wrist).name]=previous+delta*min(1.,.0012/max(np.linalg.norm(delta),1.e-8))
                            wbc.qref[adr:adr+3]=center_goal
                        mujoco.mju_mat2Quat(wbc.qref[adr+3:adr+7],(R@pad_rot_local).ravel())
                        wbc.dressing_lift_min_n=.12 if min(last_digits)>.05 else None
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
                                failure=f"{retry}; recovery: {recover}"
                                break
                            regrasp_steps+=1
                            stable_start=0.
                            motion_start=None
                            wbc.tip_position_weight=2500.
                        finally: wbc.backend="CLARABEL"
            else:
                d.ctrl[acts]=np.clip(command,*m.actuator_ctrlrange[acts].T)
            if grip_trial and grip_trial.get("separate_hands"):
                for group in (acts,bacts):
                    d.ctrl[group]=np.clip(wbc.hand_commands[group],*m.actuator_ctrlrange[group].T)
            mujoco.mj_step(m,d)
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
            to_wound,wound_separation,last_on_wound=skin_in_pad(m,d,skin_point)
            loaded=(phase==1 and last_on_wound and slip<5. and abs(surface_gap)<1. and pad_load>.05 and skin_load>.01)
            if grip_trial: loaded=loaded and support_load>.1
            wound_contact=(grip_trial is not None and last_on_wound and abs(surface_gap)<1. and skin_load>.01
                           and min(digit_load)>.05 and support_load>.1)
            wound_hold=wound_hold+dt if wound_contact else 0.
            longest_wound_hold=max(longest_wound_hold,wound_hold)
            spool_slip=1000*np.linalg.norm(d.xpos[reel_body]-d.xpos[carrier_wrist]-d.xmat[carrier_wrist].reshape(3,3)@carrier_local)
            opposed=bool(min(reel_digits)>.05 and reel_normals[0]@reel_normals[1]<-.5*np.prod(np.linalg.norm(reel_normals,axis=1)))
            opposed_pad=bool(min(digit_load)>.05 and dressing_normals[0]@dressing_normals[1]<-.5*np.prod(np.linalg.norm(dressing_normals,axis=1)))
            both_hold=both_hold+dt if opposed_pad and dressing_external_n<.01 and slip<5. and support_load>.1 and opposed and spool_slip<5. and reel_external_n<.01 else 0.
            longest_both_hold=max(longest_both_hold,both_hold)
            held=held+dt if loaded else 0.
            longest=max(longest,held)
            if use_wbc and motion_start is None:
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
            if slip>40 or any(d.warning.number): break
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
                           failure_state=failure_state,
                           motion_start_s=motion_start,solver_failure=failure,solver_retries=retries,regrasp_steps=regrasp_steps,
                           wound_projected_inside_pad_at_end=last_on_wound,
                           max_slip_mm=max_slip,longest_supported_placement_s=longest,passed=bool(longest>=.5 and not any(d.warning.number)),
                           warnings=d.warning.number.tolist(),samples=traces))
    return dict(scope=("Joint inverse-dynamics WBC with dynamic bodies. Cloth omitted during dressing delivery." if use_wbc else
                      "Free dressing and elbow; position-controlled finger actuators. The other robot joints and reel are prescribed and the cloth is absent for this delivery-only test."),
                wbc_period_s=(.005 if tactile else .02) if use_wbc else None,tactile_feedback=tactile,
                lift_height_m=best["height_m"],lateral_offset_m=best["lateral_m"],initial=plan["initial"],trials=trials,
                conditional_grip_initialization=grip_trial)
