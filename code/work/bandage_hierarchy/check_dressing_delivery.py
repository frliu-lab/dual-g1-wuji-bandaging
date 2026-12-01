"""Release the dressing to gravity and drive a screened A-arm delivery trajectory."""
import copy
import json
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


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


def run(root,source,seed,plan,checkpoint_errors=None,use_wbc=False,tactile=False):
    scene=copy.deepcopy(root)
    world=scene.find("worldbody")
    for flex in list(world.findall("flexcomp")): world.remove(flex)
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
    tab=m.geom("dressing_pull_tab").id
    arm=m.geom("manikin_forearm").id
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
        def robot_contact(model,contact):
            return any(model.body(model.geom_bodyid[g]).name.startswith(("g1_a/","g1_b/")) for g in contact.geom if g>=0)
        wbc=JointWBC(m,initial,palm_names=("g1_a/wuji_left/l_wrist","g1_a/wuji_right/r_wrist",
                    "g1_b/wuji_left/l_wrist","g1_b/wuji_right/r_wrist"),contact_filter=robot_contact)
        wbc.dressing_contact_normal_goal_n=.7
        wbc.dressing_lift_min_n=.12
        wbc.support_palm_force_goal_n=11.5
        wbc.forearm_contact_force_limit_n=12.
        wbc.forearm_finger_force_limit_n=2.
        wbc.b_spool_contact_force_cap_n=1.5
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
        max_slip=0.
        last_on_wound=False
        stable_start=0.
        motion_start=None
        transport_clock=0.
        last_digits=np.zeros(2)
        failure=None
        retries=0
        regrasp_steps=0
        traces=[]
        for i in range(round(6.4/dt)):
            t=i*dt
            phase=np.clip((t-.4)/5.,0.,1.) if not use_wbc else (0. if motion_start is None else min(1.,(t-motion_start)/5.))
            if tactile:
                if motion_start is not None and min(last_digits)>.05: transport_clock+=dt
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
                    wbc.qref[q]=target
                    wbc.qref[fq]=command
                    mujoco.mj_forward(m,d)
                    if tactile:
                        for name,p_local in tip_refs.items():
                            wbc.tip_position_targets[name]=d.geom_xpos[pad]+d.geom_xmat[pad].reshape(3,3)@p_local
                        target_fk.qpos[q]=target
                        mujoco.mj_kinematics(m,target_fk)
                        R=target_fk.xmat[wrist].reshape(3,3)
                        adr=m.joint("dressing_pad_free").qposadr[0]
                        wbc.qref[adr:adr+3]=target_fk.xpos[wrist]+R@center_local
                        mujoco.mju_mat2Quat(wbc.qref[adr+3:adr+7],(R@pad_rot_local).ravel())
                        wbc.dressing_lift_min_n=.12 if min(last_digits)>.05 else None
                    try: d.ctrl[:],_,_=wbc.solve(d)
                    except (RuntimeError,ValueError) as exc:
                        if not tactile:
                            failure=str(exc)
                            break
                        retries+=1
                        wbc.backend="OSQP"
                        try: d.ctrl[:],_,_=wbc.solve(d)
                        except (RuntimeError,ValueError) as retry:
                            # Pause the transport reference and request a soft load while the grip recovers.
                            wbc.backend="CLARABEL"
                            wbc.dressing_lift_min_n=None
                            wbc.tip_position_weight=500.
                            wbc.qref[q]=d.qpos[q]
                            try: d.ctrl[:],_,_=wbc.solve(d)
                            except (RuntimeError,ValueError) as recover:
                                failure=f"{retry}; recovery: {recover}"
                                break
                            regrasp_steps+=1
                            stable_start=0.
                            motion_start=None
                            wbc.tip_position_weight=2500.
                        finally: wbc.backend="CLARABEL"
            else:
                d.ctrl[acts]=np.clip(command,*m.actuator_ctrlrange[acts].T)
            mujoco.mj_step(m,d)
            expected=d.xpos[wrist]+d.xmat[wrist].reshape(3,3)@center_local
            slip=1000*np.linalg.norm(d.geom_xpos[pad]-expected)
            surface_gap=1000*mujoco.mj_geomDistance(m,d,pad,arm,1.,None)
            min_gap=min(min_gap,surface_gap)
            max_slip=max(max_slip,slip)
            pad_load=skin_load=0.
            digit_load=np.zeros(2)
            for ci,c in enumerate(d.contact):
                if not ({pad,tab}&set(c.geom)): continue
                wrench=np.zeros(6)
                mujoco.mj_contactForce(m,d,ci,wrench)
                if hand_geoms.intersection(c.geom): pad_load+=max(0.,wrench[0])
                for g in c.geom:
                    if g not in hand_geoms: continue
                    name=m.body(m.geom_bodyid[g]).name
                    for j,digit in enumerate(digit_names[:2]):
                        if "/r_"+digit+"_" in name: digit_load[j]+=max(0.,wrench[0])
                if pad in c.geom and arm in c.geom: skin_load+=max(0.,wrench[0])
            to_wound=d.geom_xmat[pad].reshape(3,3).T@(d.geom("wound_target_visual").xpos-d.geom_xpos[pad])
            last_on_wound=bool(np.all(np.abs(to_wound[:2])<=m.geom_size[pad,:2]))
            loaded=(phase==1 and last_on_wound and slip<5. and abs(surface_gap)<1. and pad_load>.05 and skin_load>.01)
            held=held+dt if loaded else 0.
            longest=max(longest,held)
            if use_wbc and motion_start is None:
                stable_start=stable_start+dt if min(digit_load)>.05 and slip<5. else 0.
                if stable_start>=.10-1.e-8: motion_start=t
            last_digits=digit_load
            if i%100==0: traces.append(dict(t=t,phase=phase,pad_slip_mm=slip,forearm_gap_mm=surface_gap,hand_n=pad_load,skin_n=skin_load))
            if slip>40 or any(d.warning.number): break
        trials.append(dict(mode=mode,pinch_mm=pinch_mm,end_s=t,last_phase=phase,min_forearm_gap_mm=min_gap,
                           motion_start_s=motion_start,solver_failure=failure,solver_retries=retries,regrasp_steps=regrasp_steps,
                           wound_projected_inside_pad_at_end=last_on_wound,
                           max_slip_mm=max_slip,longest_supported_placement_s=longest,passed=bool(longest>=.5 and not any(d.warning.number)),
                           warnings=d.warning.number.tolist(),samples=traces))
    return dict(scope=("Joint inverse-dynamics WBC with dynamic bodies. Cloth omitted during dressing delivery." if use_wbc else
                      "Free dressing and elbow; position-controlled finger actuators. The other robot joints and reel are prescribed and the cloth is absent for this delivery-only test."),
                wbc_period_s=(.005 if tactile else .02) if use_wbc else None,tactile_feedback=tactile,
                lift_height_m=best["height_m"],lateral_offset_m=best["lateral_m"],initial=plan["initial"],trials=trials)
