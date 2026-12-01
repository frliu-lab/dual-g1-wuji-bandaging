"""Drive the measured dual-G1 joint trajectory with a free cloth in the same MuJoCo scene."""
import argparse
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares, linprog

from build_spool_payout import OUT, SOURCE, TARGET, build, split_strip


def numbers(values):
    return " ".join(map(str, values))


def initial_grasp_wrench(model, state, correction=None):
    """Point-contact friction-pyramid screen for gravity on the loaded rigid spool."""
    spool_ids=[model.body(n).id for n in ("bandage_spool","payout_drum")]
    masses=model.body_mass[spool_ids]
    center=np.average(state.xipos[spool_ids],axis=0,weights=masses)
    target=np.r_[-masses.sum()*model.opt.gravity,np.zeros(3)]
    if correction is not None:
        target+=np.r_[correction[:3],correction[3:]/.04]
    cols,digits=[],[]
    jac_cols=[]
    for c in state.contact:
        if min(c.geom)<0 or c.dist>.0001:
            continue
        bodies=model.geom_bodyid[c.geom]
        if not any(b in spool_ids for b in bodies):
            continue
        finger=next((model.body(b).name for b in bodies if model.body(b).name.startswith("g1_b/wuji_left/")),"")
        if not finger:
            continue
        digit=finger.split("/l_")[-1].split("_")[0]
        if correction is not None:
            jac=np.zeros((3,model.nv))
            finger_body=bodies[0] if bodies[1] in spool_ids else bodies[1]
            mujoco.mj_jac(model,state,jac,None,c.pos,finger_body)
        sign=1 if bodies[1] in spool_ids else -1
        frame=sign*c.frame.reshape(3,3)
        for angle in np.arange(8)*np.pi/4:
            force=frame[0]+c.friction[0]*np.cos(angle)*frame[1]+c.friction[1]*np.sin(angle)*frame[2]
            cols.append(np.r_[force,np.cross(c.pos-center,force)/.04])
            digits.append(digit)
            if correction is not None:
                jac_cols.append(jac.T@force)
    if not cols:
        if correction is not None:
            return np.zeros(model.nv)
        return dict(contact_digits=[],residual_n=float(np.linalg.norm(target)))
    matrix=np.array(cols).T
    bounds=np.concatenate((np.c_[matrix,-np.ones(6)],np.c_[-matrix,-np.ones(6)],
                           [np.r_[np.equal(digits,d),0.] for d in sorted(set(digits))]))
    goals=np.r_[target,-target,np.full(len(set(digits)),4.)]
    if correction is not None:
        for digit in sorted(set(digits)):
            bounds=np.vstack((bounds,np.r_[-np.equal(digits,digit).astype(float),0.]))
            goals=np.r_[goals,-.7]
        objective=np.r_[np.full(len(cols),.0003),1.]
        result=linprog(objective,A_ub=bounds,b_ub=goals,bounds=(0,None),method="highs")
        return np.asarray(jac_cols).T@result.x[:-1] if result.success else np.zeros(model.nv)
    result=linprog(np.r_[np.zeros(len(cols)),1.],A_ub=bounds,b_ub=goals,bounds=(0,None),method="highs")
    return dict(contact_digits=sorted(set(digits)),residual_n=float(result.fun) if result.success else None,
                normal_cap_per_digit_n=4.,rigid_weight_n=float(np.linalg.norm(target)),torque_scale_m=.04)


def copy_robot_pose(source, destination, pose):
    state = mujoco.MjData(destination)
    for joint in range(source.njnt):
        name = source.joint(joint).name
        if not name.startswith(("g1_a/", "g1_b/")) and name != "training_elbow_hinge" and not (
                args.support_feedback and name=="dressing_pad_free"):
            continue
        size = 7 if source.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE else 1
        start = source.jnt_qposadr[joint]
        end = destination.joint(name).qposadr[0]
        state.qpos[end:end+size] = pose[start:start+size]
    return state


parser = argparse.ArgumentParser()
parser.add_argument("trajectory", type=Path)
parser.add_argument("--clasp-row", type=int, default=85)
parser.add_argument("--guide-tab",action="store_true",help="Track the moving seam with the right arm and articulated index")
parser.add_argument("--arm-anchor",action="store_true",help="Model the initial hold relative to the dynamic forearm")
parser.add_argument("--follow-forearm",action="store_true",help="Correct the carrying wrist using the moving forearm frame")
parser.add_argument("--protected-guide",action="store_true",help="Keep the guiding palm and free digits outside the arm and roll during seam tracking")
parser.add_argument("--support-feedback",action="store_true",help="Restore the dressing seed pose and use A's supporting palm to counter forearm displacement")
parser.add_argument("--steer-roll",action="store_true",help="Correct axial drift of the material with collision-aware carrying-arm IK")
parser.add_argument("--contact-grasp",action="store_true",help="Let only physical contacts carry the free spool")
parser.add_argument("--precut",action="store_true",help="Separate the finished length from the roll at the perforation")
parser.add_argument("--registered",action="store_true",help="Reconstruct the exact displaced orbit layout and verify initial grasp registration")
parser.add_argument("--loaded-grip-n",type=float,default=0.,help="Drive physical thumb/index actuators toward the handle with a normal-force reference")
parser.add_argument("--test-hold",action="store_true",help="Screen a 0.8 s stationary free-spool hold before a full replay")
parser.add_argument("--power-grasp",action="store_true",help="Fit the three remaining digits to the handle and actuate all five digits")
parser.add_argument("--shouldered-handle",action="store_true",help="Test a spool with 3 mm retaining lips on the two ends of its handle")
parser.add_argument("--isolate-handle",action="store_true",help="Remove fabric forces to isolate the cause of grasp loss in the stationary test")
parser.add_argument("--pickup-grip",action="store_true",help="Use the finger posture and local handle transform from the prior 20 mm simulated pickup")
parser.add_argument("--regrip-deg",type=float,default=0.,help="Screen a carrying-wrist approach rotated about the handle axis")
parser.add_argument("--transverse-grasp",type=int,choices=(-1,1),help="Test a five-digit handle grasp across the palm in a stationary screen")
parser.add_argument("--wrench-grip",action="store_true",help="Allocate gravity and pose-correction wrench to the active Wuji contacts")
parser.add_argument("--preload",action="store_true",help="Support the free spool during the first 250 ms of finger closure")
parser.add_argument("--enclose",action="store_true",help="Seat the shaft near the palm and curl the fingers onto distinct sides")
parser.add_argument("--brace-handle",action="store_true",help="Use the B-right index to support the underside of the shaft during the two-hand load-transfer screen")
parser.add_argument("--centered-yoke",action="store_true",help="Test a separate prototype with the handle spanning both sides above the drum")
parser.add_argument("--fit-yoke-arm",action="store_true",help="Move the carrying wrist to keep the yoke drum centred on the planned orbit")
args = parser.parse_args()
if args.protected_guide and not args.guide_tab:
    parser.error("Protected guide requires guide-tab")
if args.steer_roll and args.follow_forearm:
    parser.error("Choose one carrying-arm tracking mode")
if (args.test_hold or args.loaded_grip_n) and not args.contact_grasp:
    parser.error("A grasp-load test requires a free spool")
if args.power_grasp and not args.loaded_grip_n:
    parser.error("Power grasp requires a finger load reference")
if args.isolate_handle and not args.test_hold:
    parser.error("The unloaded handle diagnostic is only available in the stationary test")
if args.pickup_grip and not args.contact_grasp:
    parser.error("Transferred grasp must be verified on a free spool")
if args.regrip_deg and not args.test_hold:
    parser.error("Regrip poses must pass the stationary screen before orbit planning")
if args.transverse_grasp and not (args.test_hold and args.power_grasp):
    parser.error("Transverse fitting requires a five-digit stationary grasp test")
if args.wrench_grip and not args.loaded_grip_n:
    parser.error("Wrench allocation requires actuated fingers")
if args.preload and not args.loaded_grip_n:
    parser.error("Preloading requires actuated fingers")
if args.enclose and not args.transverse_grasp:
    parser.error("Finger enclosure requires a transverse grasp")
if args.brace_handle and not args.test_hold:
    parser.error("Bimanual support must pass the stationary transfer first")
if args.centered_yoke and not args.test_hold:
    parser.error("The yoke prototype requires a stationary grasp test before orbit planning")
if args.fit_yoke_arm and not args.centered_yoke:
    parser.error("Yoke arm registration requires the centered yoke")
record = json.loads(args.trajectory.read_text())
frames = record["interpolation_samples"]
model = mujoco.MjModel.from_xml_path(str(TARGET))
source = mujoco.MjModel.from_xml_path(str(SOURCE))
seed = np.load(OUT/"joint_b_pinchtab_rrt_path.npz")["qpos"][-1]
state = copy_robot_pose(source, model, seed)
support = np.load(OUT/"joint_a_left_near_elbow_support_palm_only_candidate.npz")
for item in support["joint_names"]:
    name = str(item)
    state.joint(name).qpos[:] = support["qpos"][source.joint(name).qposadr[0]]
state.joint("bandage_spool_free").qpos[:] = seed[source.joint("bandage_spool_free").qposadr[0]:][:7]
mujoco.mj_forward(model,state)
wrist = "g1_b/wuji_left/l_wrist"
relative = state.body("bandage_spool").xmat.reshape(3,3).T @ state.body(wrist).xmat.reshape(3,3)
center = state.geom("manikin_forearm").xpos.copy()
axis = state.body("training_forearm_dynamic").xmat.reshape(3,3) @ np.array([.34,-.17,-.04])
axis /= np.linalg.norm(axis)
base = state.joint("g1_b/floating_base").qpos
layout_center=center
if args.registered:
    match=re.search(r"_axial(-?[0-9.]+)(?=_|\.json)",args.trajectory.name)
    layout_center=np.asarray(record.get("orbit_center_world_m",center+(float(match[1])*.001 if match else 0.)*axis))
direction = layout_center[:2]-base[:2]
direction /= np.linalg.norm(direction)
layout = record["samples"][0]
if layout["base_yaw_deg"]:
    turn=Rotation.from_euler("z",layout["base_yaw_deg"],degrees=True)
    base[3:]=np.roll((turn*Rotation.from_quat(np.roll(base[3:],-1))).as_quat(),1)
base[:2] += layout["base_shift_m"]*direction + layout["base_lateral_m"]*np.array([-direction[1],direction[0]])
names = record["guard_joints"]
if not set(record["joint_names"]) <= set(names):
    raise ValueError("The input must include both arms and waist")
tracks = np.array([frame["guard_q_rad"] for frame in frames])
for name, value in zip(names, tracks[0], strict=True):
    state.joint(name).qpos[:] = value
mujoco.mj_forward(model,state)
rotation = state.body(wrist).xmat.reshape(3,3) @ relative.T
spool_pos = np.array(frames[0]["position_m"])
grasp_offset=np.asarray(record["initial_spool_to_wrist_offset_m"])
registration_error=np.linalg.norm(state.body(wrist).xpos-rotation@grasp_offset-spool_pos)
if args.registered and registration_error>1.e-5:
    raise ValueError(f"Reconstructed wrist/grasp differs from recorded spool by {1000*registration_error:.3f} mm")
if args.pickup_grip:
    pickup_model=mujoco.MjModel.from_xml_path(str(OUT/"joint_spool_grasp_static_z0p78_axisx_root0p55_rooty0p1_rootyawm30p0_spoolz0p702_handle_variant.xml"))
    pickup=mujoco.MjData(pickup_model)
    pickup.qpos[:]=np.load(OUT/"joint_handle_pickup_20mm_joint_pass_qpos.npz")["qpos"][-1]
    mujoco.mj_forward(pickup_model,pickup)
    spool_rot=pickup.body("bandage_spool").xmat.reshape(3,3)
    relative=spool_rot.T@pickup.body(wrist).xmat.reshape(3,3)
    grasp_offset=spool_rot.T@(pickup.body(wrist).xpos-pickup.body("bandage_spool").xpos)
    for j in range(pickup_model.njnt):
        n=pickup_model.joint(j).name
        if n.startswith("g1_b/wuji_left/"):
            state.joint(n).qpos[:]=pickup.joint(n).qpos
    rotation=state.body(wrist).xmat.reshape(3,3)@relative.T
    spool_pos=state.body(wrist).xpos-rotation@grasp_offset
regrip_error=None
if args.transverse_grasp:
    wrist_rot=state.body(wrist).xmat.reshape(3,3)
    shaft=wrist_rot@np.array([args.transverse_grasp,0.,-.18*args.transverse_grasp])
    shaft/=np.linalg.norm(shaft)
    x=rotation[:,0]-shaft*(shaft@rotation[:,0])
    x/=np.linalg.norm(x)
    rotation=np.column_stack((x,np.cross(shaft,x),shaft))
    center_in_palm=np.array([-.003,-.024,-.084]) if args.enclose else np.array([-.003,-.034,-.083])
    spool_pos=state.body(wrist).xpos+wrist_rot@center_in_palm-.065*shaft
    relative=rotation.T@wrist_rot
    grasp_offset=rotation.T@(state.body(wrist).xpos-spool_pos)
if args.regrip_deg:
    ids=[model.joint(n).id for n in names if n.startswith("g1_b/left_")]
    q,v=model.jnt_qposadr[ids],model.jnt_dofadr[ids]
    initial_angle=rotation.copy()
    for phase in np.linspace(0,1,21)[1:]:
        rotated=Rotation.from_rotvec(initial_angle[:,2]*np.deg2rad(args.regrip_deg)*phase).as_matrix()@initial_angle
        target=spool_pos+rotated@grasp_offset
        desired=rotated@relative
        def wrist_residual(values):
            state.qpos[q]=values
            mujoco.mj_kinematics(model,state)
            return np.r_[target-state.body(wrist).xpos,.08*Rotation.from_matrix(desired@state.body(wrist).xmat.reshape(3,3).T).as_rotvec()]
        start=state.qpos[q].copy()
        result=least_squares(wrist_residual,start,bounds=model.jnt_range[ids].T,max_nfev=80)
        state.qpos[q]=result.x
        mujoco.mj_kinematics(model,state)
    for j in ids:
        tracks[0,names.index(model.joint(j).name)]=state.qpos[model.jnt_qposadr[j]]
    rotation=state.body(wrist).xmat.reshape(3,3)@relative.T
    actual=state.body(wrist).xpos-rotation@grasp_offset
    regrip_error=1000*np.linalg.norm(actual-spool_pos)
    spool_pos=actual
brace_error=None
if args.brace_handle:
    ids=[j for j in range(model.njnt) if (model.joint(j).name.startswith("g1_b/right_") and
         any(k in model.joint(j).name for k in ("shoulder","elbow","wrist"))) or
         model.joint(j).name.startswith("g1_b/wuji_right/r_index_finger_")]
    q=model.jnt_qposadr[ids]
    initial=state.qpos[q].copy()
    shaft=rotation[:,2]
    down=np.array([0.,0.,-1.])
    down-=shaft*(shaft@down)
    down/=np.linalg.norm(down)
    handle_center=spool_pos+.065*shaft
    target=handle_center-.030*shaft+.014*down
    state.joint("bandage_spool_free").qpos[:]=np.r_[spool_pos,np.roll(Rotation.from_matrix(rotation).as_quat(),1)]
    avoid=[g for g in range(model.ngeom) if model.geom_contype[g] and
           model.body(model.geom_bodyid[g]).name.startswith(("g1_b/wuji_right/","g1_b/right_elbow","g1_b/right_wrist"))]
    obs=[model.geom(n).id for n in ("manikin_forearm","bandage_roll","bandage_handle_prototype")]
    tip=state.site("g1_b/wuji_right/r_index_finger_tip")
    def brace_residual(values):
        state.qpos[q]=values
        mujoco.mj_kinematics(model,state)
        gaps=[]
        for g in avoid:
            for obstacle in obs:
                if obstacle==obs[-1] and "r_index_finger_distal" in model.body(model.geom_bodyid[g]).name:
                    continue
                gaps.append(min(0.,mujoco.mj_geomDistance(model,state,g,obstacle,.004,None)-.003))
        return np.r_[tip.xpos-target,2*np.array(gaps),.0015*(values-initial)]
    solution=least_squares(brace_residual,initial,bounds=model.jnt_range[ids].T,max_nfev=90)
    state.qpos[q]=solution.x
    mujoco.mj_kinematics(model,state)
    for j in ids:
        n=model.joint(j).name
        if n in names:
            tracks[0,names.index(n)]=state.qpos[model.jnt_qposadr[j]]
    brace_error=float(1000*np.linalg.norm(tip.xpos-target))
root = build(drum_turns=3)
strip = root.find(".//flexcomp")
spool = root.find(".//body[@name='bandage_spool']")
if args.centered_yoke:
    up_local=rotation.T@np.array([0.,0.,1.])
    up_local[2]=0.
    up_local/=np.linalg.norm(up_local)
    handle_local=.052*up_local
    nominal_spool=spool_pos.copy()
    spool_pos=spool_pos+rotation@(np.array([0.,0.,.065])-handle_local)
    grasp_offset=rotation.T@(state.body(wrist).xpos-spool_pos)
    if args.fit_yoke_arm:
        ids=[model.joint(n).id for n in names if n.startswith("g1_b/left_")]
        q=model.jnt_qposadr[ids]
        initial=state.qpos[q].copy()
        desired=state.body(wrist).xmat.reshape(3,3).copy()
        wrist_target=nominal_spool+rotation@grasp_offset
        def register_yoke(values):
            state.qpos[q]=values
            mujoco.mj_kinematics(model,state)
            current=state.body(wrist)
            return np.r_[wrist_target-current.xpos,
                         .12*Rotation.from_matrix(desired@current.xmat.reshape(3,3).T).as_rotvec(),.001*(initial-values)]
        fit=least_squares(register_yoke,initial,bounds=model.jnt_range[ids].T,max_nfev=90)
        state.qpos[q]=fit.x
        mujoco.mj_kinematics(model,state)
        for j in ids:
            tracks[0,names.index(model.joint(j).name)]=state.qpos[model.jnt_qposadr[j]]
        rotation=state.body(wrist).xmat.reshape(3,3)@relative.T
        spool_pos=state.body(wrist).xpos-rotation@grasp_offset
    spool.find("geom[@name='bandage_handle_prototype']").set("pos",numbers(handle_local))
    for n,z in enumerate((-.036,.036)):
        edge=np.array([0.,0.,z])
        ET.SubElement(spool,"geom",name=f"yoke_side_{n}",type="capsule",
                      fromto=numbers(np.r_[edge,edge+handle_local]),size=".003",mass=".004")
if args.shouldered_handle:
    for cap,zcap in enumerate((.025,.105)):
        ET.SubElement(spool,"geom",name=f"handle_lip_{cap}",type="cylinder",size=".018 .0015",
                      pos=f"0 0 {zcap}",mass=".002",friction="1 .005 .0001")
coil = np.fromstring(strip.get("point"),sep=" ").reshape(-1,3) - np.fromstring(spool.get("pos"),sep=" ")
if not args.contact_grasp:
    spool.remove(spool.find("freejoint"))
    spool.set("mocap","true")
spool.set("pos",numbers(spool_pos))
spool.set("quat",numbers(np.roll(Rotation.from_matrix(rotation).as_quat(),1)))
# Rotate the freely spinning core at setup so the lead lies on the arm surface.
tip = state.site("g1_b/wuji_right/r_index_finger_tip").xpos
best = None
for spin in np.linspace(-np.pi,np.pi,721):
    turn = Rotation.from_rotvec([0,0,spin]).as_matrix()
    tail = spool_pos + rotation @ turn @ coil[-2:].mean(axis=0)
    delta = tail-center
    surface_error = abs(np.linalg.norm(delta-axis*(axis@delta))-.049)
    score = surface_error+.003*np.linalg.norm(tail-tip)
    if best is None or score<best[0]:
        best = score,turn
vertices = spool_pos+coil @ best[1].T @ rotation.T
strip.set("point",numbers(vertices.flat))
eq = root.find("equality")
for side in (0,1):
    ET.SubElement(eq,"connect",name=f"initial_tail_{side}",body1=f"joint_bandage_strip_{len(coil)-2+side}",
                  anchor="0 0 0",solref=".003 1")
    if args.arm_anchor:
        eq[-1].set("body2","training_forearm_dynamic")
for side in (0,1):
    end=len(coil)-2+side
    ET.SubElement(eq,"connect",name=f"clasp_{side}",body1=f"joint_bandage_strip_{end}",
                  body2=f"joint_bandage_strip_{end-2*args.clasp_row}",anchor="0 0 0",active="false",solref=".003 1")
if args.precut:
    split_strip(root,strip,vertices,args.clasp_row+4)
if args.preload:
    ET.SubElement(root.find("worldbody"),"body",name="pickup_stand_frame",mocap="true",
                  pos=numbers(spool_pos),quat=numbers(np.roll(Rotation.from_matrix(rotation).as_quat(),1)))
    ET.SubElement(eq,"weld",name="pickup_stand",body1="bandage_spool",body2="pickup_stand_frame",solref=".002 1")
sim = mujoco.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))
cloth_id=mujoco.mj_name2id(sim,mujoco.mjtObj.mjOBJ_FLEX,"joint_bandage_strip")
cloth=slice(sim.flex_vertadr[cloth_id],sim.flex_vertadr[cloth_id]+sim.flex_vertnum[cloth_id])
data = copy_robot_pose(model,sim,state.qpos)
if args.isolate_handle:
    data.eq_active[:]=0
    sim.flex_contype[:]=0
    sim.flex_conaffinity[:]=0
if args.arm_anchor:
    forearm=state.body("training_forearm_dynamic")
    for side in (0,1):
        sim.eq_data[sim.equality(f"initial_tail_{side}").id,3:6]=forearm.xmat.reshape(3,3).T@(vertices[-2+side]-forearm.xpos)
clasp_ids=[sim.equality(f"clasp_{n}").id for n in (0,1)]
sim.eq_data[clasp_ids,:6]=0.
moving=np.array([sim.joint(n).qposadr[0] for n in names])
frozen=[]
for joint in range(sim.njnt):
    if sim.joint(joint).name.startswith(("g1_a/","g1_b/")):
        start=sim.jnt_qposadr[joint]
        width=7 if sim.jnt_type[joint]==mujoco.mjtJoint.mjJNT_FREE else 1
        frozen.extend(range(start,start+width))
fixed_pose=data.qpos[frozen].copy()
robot_velocity=np.concatenate([np.arange(sim.jnt_dofadr[j],sim.jnt_dofadr[j]+(6 if sim.jnt_type[j]==mujoco.mjtJoint.mjJNT_FREE else 1))
    for j in range(sim.njnt) if sim.joint(j).name.startswith(("g1_a/","g1_b/"))])
grip_digits=[]
if args.loaded_grip_n:
    digits=["thumb","index_finger"]
    if args.power_grasp:
        digits+=["middle_finger","ring_finger","pinky"]
    for digit in digits:
        prefix=f"g1_b/wuji_left/l_{digit}_"
        acts=np.array([a for a in range(sim.nu) if sim.joint(sim.actuator_trnid[a,0]).name.startswith(prefix)])
        ids=sim.actuator_trnid[acts,0]
        dofs,q=sim.jnt_dofadr[ids],sim.jnt_qposadr[ids]
        geoms=[g for g in range(sim.ngeom) if sim.geom_contype[g] and sim.body(sim.geom_bodyid[g]).name.startswith(prefix)]
        if args.power_grasp and (digit in digits[2:] or args.transverse_grasp):
            original=data.qpos[q].copy()
            distal=[g for g in geoms if "distal" in sim.body(sim.geom_bodyid[g]).name]
            handle_geom=sim.geom("bandage_handle_prototype").id
            def fit(values):
                data.qpos[q]=values
                mujoco.mj_kinematics(sim,data)
                distances=np.array([mujoco.mj_geomDistance(sim,data,handle_geom,g,.2,None) for g in geoms])
                tip_gap=min(distances[geoms.index(g)] for g in distal)
                residual=np.r_[tip_gap+.0004,3*np.minimum(distances+.001,0),.001*(values-original)]
                if args.enclose:
                    azimuth={"thumb":30,"index_finger":190,"middle_finger":225,"ring_finger":245,"pinky":225}[digit]
                    normal=wrist_rot@np.array([0.,np.cos(np.deg2rad(azimuth)),np.sin(np.deg2rad(azimuth))])
                    distal_center=data.geom_xpos[distal[0]]-data.geom_xpos[handle_geom]
                    lateral=distal_center-shaft*(shaft@distal_center)
                    residual=np.r_[residual,.9*(lateral-.018*normal)]
                return residual
            bounds=sim.jnt_range[ids].T
            starts=[original,np.clip(original+.45,*bounds),np.clip(original-.35,*bounds)]
            fits=[least_squares(fit,v,bounds=bounds,max_nfev=65) for v in starts]
            data.qpos[q]=min(fits,key=lambda result:result.cost).x
            mujoco.mj_forward(sim,data)
        grip_digits.append((acts,dofs,data.qpos[q].copy(),geoms))
        frozen=[k for k in frozen if k not in q]
        robot_velocity=np.setdiff1d(robot_velocity,dofs)
    fixed_pose=data.qpos[frozen].copy()
vel=np.array([sim.joint(n).dofadr[0] for n in names])
handle=sim.body("bandage_spool").mocapid[0]
positions=np.array([f["position_m"] for f in frames])
initial_center=center.copy()
normal=0.
engaged=None
samples=[]
gap_best=None
dt=sim.opt.timestep
last=tracks[0]
guide_names=[n for n in names if n.startswith("g1_b/right_")]+[
    sim.joint(j).name for j in range(sim.njnt) if sim.joint(j).name.startswith("g1_b/wuji_right/r_index_finger_")]
guide_ids=[sim.joint(n).id for n in guide_names]
guide_q,guide_v=sim.jnt_qposadr[guide_ids],sim.jnt_dofadr[guide_ids]
guide_pose=data.qpos[guide_q].copy()
tip_site=sim.site("g1_b/wuji_right/r_index_finger_tip").id
mujoco.mj_forward(sim,data)
static_grasp=initial_grasp_wrench(sim,data) if args.contact_grasp else None
peak_pen=0.
peak_self_pen=0.
middle_spool_pen=0.
worst_pair=[]
max_turns=0.
nearest_material=None
hand_prefixes=("g1_a/wuji_left/","g1_a/wuji_right/","g1_b/wuji_left/","g1_b/wuji_right/")
hand_frames=np.zeros(4,dtype=int)
free_hold_gap=0.
free_hold_error=0.
position_actuators=np.array([sim.actuator(a.get("name")).id for a in root.find("actuator") if a.tag=="position"])
finger_commands=sim.jnt_qposadr[sim.actuator_trnid[position_actuators,0]]
left_ids=[sim.joint(n).id for n in names if n.startswith("g1_b/left_")]
left_q,left_v=sim.jnt_qposadr[left_ids],sim.jnt_dofadr[left_ids]
left_offset=np.zeros(len(left_q))
ref_forearm=state.body("training_forearm_dynamic")
guide_geoms=[g for g in range(sim.ngeom) if sim.geom_contype[g] and
             sim.body(sim.geom_bodyid[g]).name.startswith("g1_b/wuji_right/")]
obstacles=[sim.geom("manikin_forearm").id]+[g for g in range(sim.ngeom)
          if sim.geom_contype[g] and sim.body(sim.geom_bodyid[g]).name in ("bandage_spool","payout_drum")]
guide_wrist=sim.body("g1_b/wuji_right/r_wrist").id
max_grasp_slip=0.
first_grasp_loss=None
a_left=[sim.joint(j).id for j in range(sim.njnt) if sim.joint(j).name.startswith("g1_a/left_")
        and any(part in sim.joint(j).name for part in ("shoulder","elbow","wrist"))]
a_q,a_v=sim.jnt_qposadr[a_left],sim.jnt_dofadr[a_left]
a_pose=data.qpos[a_q].copy()
a_wrist=sim.body("g1_a/wuji_left/l_wrist").id
initial_palm=state.body("g1_a/wuji_left/l_wrist").xpos.copy()
initial_palm_rotation=state.body("g1_a/wuji_left/l_wrist").xmat.reshape(3,3).copy()
carry_geoms=[g for g in range(sim.ngeom) if sim.geom_contype[g] and
             sim.body(sim.geom_bodyid[g]).name.startswith(("g1_b/wuji_left/","g1_b/left_elbow","g1_b/left_wrist"))]
carry_jac=np.zeros((3,sim.nv))
steer_axial=0.
opposed_s=0.
free_opposed_s=0.
grip_torques=np.zeros(sim.nv)
peak_digit_load=np.zeros(2)
for step in range(round(((1.05 if args.preload else .8) if args.test_hold else 7)/dt)):
    t=step*dt
    if args.preload and step==round(.25/dt):
        data.eq_active[sim.equality("pickup_stand").id]=0
    phase=0. if args.test_hold else np.clip((t-.25)/4.,0.,1.)
    progress=(len(frames)-1)*phase*phase*(3-2*phase)
    i=min(int(progress),len(frames)-2)
    f=progress-i
    joints=(1-f)*tracks[i]+f*tracks[i+1]
    data.qpos[frozen]=fixed_pose
    data.qpos[moving]=joints
    data.qvel[robot_velocity]=0.
    data.qvel[vel]=(joints-last)/dt
    last=joints
    if args.support_feedback:
        data.qpos[a_q]=a_pose
        mujoco.mj_kinematics(sim,data)
        mujoco.mj_comPos(sim,data)
        target=initial_palm+.04*axis*min(t/.8,1.)
        target[2]+=np.clip(1.1*(initial_center[2]-data.geom("manikin_forearm").xpos[2]),-.006,.020)
        jp,jr=np.zeros((3,sim.nv)),np.zeros((3,sim.nv))
        mujoco.mj_jacBody(sim,data,jp,jr,a_wrist)
        A=np.vstack((jp[:,a_v],.07*jr[:,a_v]))
        err=np.r_[target-data.xpos[a_wrist],.07*Rotation.from_matrix(initial_palm_rotation@data.xmat[a_wrist].reshape(3,3).T).as_rotvec()]
        rate=A.T@np.linalg.solve(A@A.T+.0004*np.eye(6),8*err)
        new=np.clip(a_pose+dt*np.clip(rate,-.7,.7),*sim.jnt_range[a_left].T)
        data.qvel[a_v]=(new-a_pose)/dt
        data.qpos[a_q]=a_pose=new
    mujoco.mj_kinematics(sim,data)
    orient=data.body(wrist).xmat.reshape(3,3) @ relative.T
    commanded_spool=(1-f)*positions[i]+f*positions[i+1]
    if args.pickup_grip or args.regrip_deg or args.transverse_grasp or args.centered_yoke:
        commanded_spool=data.body(wrist).xpos-orient@grasp_offset
    if args.follow_forearm or args.steer_roll:
        arm=data.body("training_forearm_dynamic")
        transform=arm.xmat.reshape(3,3)@ref_forearm.xmat.reshape(3,3).T
        wrist_target=arm.xpos+transform@(data.body(wrist).xpos-ref_forearm.xpos)
        rot_target=transform@data.body(wrist).xmat.reshape(3,3)
        if args.steer_roll:
            sheet=data.flexvert_xpos[cloth].reshape(-1,2,3)[::-1]
            current_axis=transform@axis
            measured=(sheet[args.clasp_row].mean(axis=0)-sheet[0].mean(axis=0))@current_axis
            if 1.5<t<4.5:
                steer_axial=np.clip(steer_axial+np.clip(-.8*measured*dt,-.00004,.00004),-.036,.036)
            wrist_target=data.body(wrist).xpos.copy()+steer_axial*current_axis
            rot_target=data.body(wrist).xmat.reshape(3,3).copy()
        nominal=data.qpos[left_q].copy()
        data.qpos[left_q]=np.clip(nominal+left_offset,*sim.jnt_range[left_ids].T)
        mujoco.mj_kinematics(sim,data)
        mujoco.mj_comPos(sim,data)
        jp,jr=np.zeros((3,sim.nv)),np.zeros((3,sim.nv))
        mujoco.mj_jacBody(sim,data,jp,jr,sim.body(wrist).id)
        error=np.r_[wrist_target-data.body(wrist).xpos,
                    .08*Rotation.from_matrix(rot_target@data.body(wrist).xmat.reshape(3,3).T).as_rotvec()]
        J=np.vstack((jp[:,left_v],.08*jr[:,left_v]))
        if args.steer_roll:
            mats=[J,.012*np.eye(len(left_q))]
            goals=[error,-.012*left_offset]
            for g in carry_geoms:
                points=np.zeros(6)
                distance=mujoco.mj_geomDistance(sim,data,sim.geom("manikin_forearm").id,g,.014,points)
                if abs(distance)<1.e-8 or distance>=.005: continue
                normal=(points[3:]-points[:3])/distance
                mujoco.mj_jac(sim,data,carry_jac,None,points[3:],sim.geom_bodyid[g])
                mats.append(4*(normal@carry_jac[:,left_v])[None,:])
                goals.append([4*(.005-distance)])
            change=np.linalg.lstsq(np.vstack(mats),np.concatenate(goals),rcond=None)[0]
        else:
            change=J.T@np.linalg.solve(J@J.T+.0001*np.eye(6),error)
        offset=np.clip(nominal+left_offset+np.clip(.07*change,-.0018,.0018),*sim.jnt_range[left_ids].T)-nominal
        data.qvel[left_v]+=(offset-left_offset)/dt
        left_offset=offset
        data.qpos[left_q]=nominal+offset
        mujoco.mj_kinematics(sim,data)
        orient=data.body(wrist).xmat.reshape(3,3)@relative.T
        commanded_spool=data.body(wrist).xpos-orient@grasp_offset
    if not args.contact_grasp:
        data.mocap_pos[handle]=commanded_spool
        data.mocap_quat[handle]=np.roll(Rotation.from_matrix(orient).as_quat(),1)
    if args.guide_tab:
        nominal_rotation=data.xmat[guide_wrist].reshape(3,3).copy()
        data.qpos[guide_q]=guide_pose
        mujoco.mj_kinematics(sim,data)
        mujoco.mj_comPos(sim,data)
        rows=data.flexvert_xpos[cloth].reshape(-1,2,3)[::-1]
        anchor=rows[0].mean(axis=0)
        tab=rows[args.clasp_row].mean(axis=0)
        outward=anchor-data.geom("manikin_forearm").xpos
        outward-=axis*(axis@outward)
        outward/=max(np.linalg.norm(outward),1.e-9)
        proximity=np.linalg.norm(data.body("bandage_spool").xpos-anchor)
        target=anchor+.023*outward
        if proximity<.085:
            target=anchor+.055*outward-.035*axis
        elif np.linalg.norm(tab-anchor)<.035 and t>2.0:
            target=(tab+anchor)/2+.002*outward
        if t>=5.:
            target=vertices[-2:].mean(axis=0)+.085*outward
        jac=np.zeros((3,sim.nv))
        mujoco.mj_jacSite(sim,data,jac,None,tip_site)
        error=target-data.site_xpos[tip_site]
        velocity=error*min(9.,.16/max(np.linalg.norm(error),1.e-9))
        J=jac[:,guide_v]
        if args.protected_guide:
            angular=np.zeros_like(jac)
            mujoco.mj_jacBody(sim,data,None,angular,guide_wrist)
            rotation_error=Rotation.from_matrix(nominal_rotation@data.xmat[guide_wrist].reshape(3,3).T).as_rotvec()
            matrices=[J,.035*angular[:,guide_v],.015*np.eye(len(guide_q))]
            rhs=[velocity,.14*rotation_error,np.zeros(len(guide_q))]
            for g in guide_geoms:
                for obstacle in obstacles:
                    segment_out=np.zeros(6)
                    dist=mujoco.mj_geomDistance(sim,data,obstacle,g,.012,segment_out)
                    if dist>=.006 or abs(dist)<1.e-8:
                        continue
                    outward_normal=(segment_out[3:]-segment_out[:3])/dist
                    if np.linalg.norm(outward_normal)<.5:
                        continue
                    mujoco.mj_jac(sim,data,jac,None,segment_out[3:],sim.geom_bodyid[g])
                    matrices.append(3*(outward_normal@jac[:,guide_v])[None,:])
                    rhs.append([3*min(.3,30*(.006-dist))])
            dq=np.linalg.lstsq(np.vstack(matrices),np.concatenate(rhs),rcond=None)[0]
        else:
            dq=J.T@np.linalg.solve(J@J.T+.0004*np.eye(3),velocity)
        next_pose=np.clip(guide_pose+dt*np.clip(dq,-1.5,1.5),*sim.jnt_range[guide_ids].T)
        data.qvel[guide_v]=(next_pose-guide_pose)/dt
        data.qpos[guide_q]=guide_pose=next_pose
    if step==round(5/dt):
        if args.precut:
            data.eq_active[[sim.equality(f"{label}_{side}").id for label in ("initial_tail","perforation") for side in (0,1)]]=0
        else:
            data.eq_active[:4]=0
    if args.arm_anchor:
        data.ctrl[position_actuators]=data.qpos[finger_commands]
    if args.loaded_grip_n:
        mujoco.mj_kinematics(sim,data)
        mujoco.mj_comPos(sim,data)
        if args.wrench_grip and step%5==0:
            body=data.body("bandage_spool")
            angle=Rotation.from_matrix(orient@body.xmat.reshape(3,3).T).as_rotvec()
            speed=data.joint("bandage_spool_free").qvel
            correction=np.r_[np.clip(70*(commanded_spool-body.xpos)-2*speed[:3],-3.,3.),
                             np.clip(.12*angle-.004*(body.xmat.reshape(3,3)@speed[3:]),-.15,.15)]
            grip_torques=initial_grasp_wrench(sim,data,correction)
        handle_geom=sim.geom("bandage_handle_prototype").id
        for acts,dofs,reference,geoms in grip_digits:
            best_dist=.05
            contact=None
            for g in geoms:
                points=np.zeros(6)
                dist=mujoco.mj_geomDistance(sim,data,handle_geom,g,best_dist,points)
                if dist<best_dist and abs(dist)>1.e-8:
                    best_dist,contact=dist,(g,points)
            control=reference.copy()
            if contact is not None:
                g,points=contact
                outward=(points[3:]-points[:3])/best_dist
                jac=np.zeros((3,sim.nv))
                mujoco.mj_jac(sim,data,jac,None,points[3:],sim.geom_bodyid[g])
                torque=jac[:,dofs].T@(-args.loaded_grip_n*outward)
                control+=np.clip(torque/sim.actuator_gainprm[acts,0],-.45,.45)
            if args.wrench_grip and np.linalg.norm(grip_torques[dofs])>1.e-5:
                current=data.qpos[sim.jnt_qposadr[sim.actuator_trnid[acts,0]]]
                control=current+.15*(reference-current)+grip_torques[dofs]/sim.actuator_gainprm[acts,0]
            data.ctrl[acts]=np.clip(control,*sim.actuator_ctrlrange[acts].T)
    mujoco.mj_step(sim,data)
    if args.contact_grasp and t<5:
        slip=np.linalg.norm(data.body("bandage_spool").xpos-commanded_spool)
        max_grasp_slip=max(max_grasp_slip,slip)
        if slip>.02 and first_grasp_loss is None:
            first_grasp_loss=t
    rows=data.flexvert_xpos[cloth].reshape(-1,2,3)[::-1]
    arm_axis=data.body("training_forearm_dynamic").xmat.reshape(3,3) @ np.array([.34,-.17,-.04])
    arm_axis/=np.linalg.norm(arm_axis)
    x=np.cross([0.,0.,1.],arm_axis)
    x/=np.linalg.norm(x)
    y=np.cross(arm_axis,x)
    delta=rows[:args.clasp_row+1].mean(axis=1)-data.geom("manikin_forearm").xpos
    angle=np.unwrap(np.arctan2(delta@y,delta@x))
    turns=(angle[-1]-angle[0])/(2*np.pi)
    if t<5.:
        max_turns=max(max_turns,abs(turns))
    gap=1000*np.linalg.norm(rows[0]-rows[args.clasp_row],axis=1).max()
    radii=np.hypot(delta@x,delta@y)
    if t>=5.25:
        free_hold_gap=max(free_hold_gap,float(np.max(abs(radii-.048))))
        free_hold_error=max(free_hold_error,abs(abs(turns)-1))
    if 2.<t<5. and step%10==0:
        line=rows.mean(axis=1)-data.geom("manikin_forearm").xpos
        winding=np.unwrap(np.arctan2(line@y,line@x))
        candidates=np.flatnonzero((abs(winding-winding[0])>1.9*np.pi)&(np.arange(len(rows))<110))
        if candidates.size:
            gaps=np.linalg.norm(rows[candidates]-rows[0],axis=2).max(axis=1)
            ix=int(np.argmin(gaps))
            if nearest_material is None or 1000*gaps[ix]<nearest_material["gap_mm"]:
                nearest_material=dict(time_s=t,row=int(candidates[ix]),gap_mm=1000*gaps[ix],
                                      material_turns=float((winding[candidates[ix]]-winding[0])/(2*np.pi)))
    normal=0.
    tab=rows[args.clasp_row]
    segment=tab[1]-tab[0]
    hands=set()
    digit_load=np.zeros(2)
    digit_normals=[None,None]
    for ci,c in enumerate(data.contact):
        if min(c.geom)>=0 and -c.dist>peak_self_pen:
            bnames=[sim.body(sim.geom_bodyid[g]).name for g in c.geom]
            if all(n.startswith("g1_b/") for n in bnames):
                peak_self_pen=-c.dist
        if min(c.geom)>=0 and -c.dist>middle_spool_pen:
            bodies=[sim.body(sim.geom_bodyid[g]).name for g in c.geom]
            if any(n in ("bandage_spool","payout_drum") for n in bodies) and any(n.startswith("g1_b/wuji_right/r_middle") for n in bodies):
                middle_spool_pen=-c.dist
        if args.contact_grasp and sim.geom("bandage_handle_prototype").id in c.geom and min(c.geom)>=0:
            for digit_index,digit in enumerate(("thumb","index_finger")):
                if any(sim.body(sim.geom_bodyid[g]).name.startswith(f"g1_b/wuji_left/l_{digit}_") for g in c.geom):
                    wrench=np.zeros(6)
                    mujoco.mj_contactForce(sim,data,ci,wrench)
                    digit_load[digit_index]+=max(0.,wrench[0])
                    digit_normals[digit_index]=c.frame[:3].copy()*(1 if c.geom[0]==sim.geom("bandage_handle_prototype").id else -1)
        if c.dist<=0:
            body_names=[sim.body(sim.geom_bodyid[g]).name for g in c.geom if g>=0]
            if cloth_id in c.flex or any(n.startswith(("training_","bandage_spool","payout_drum","dressing_pad")) for n in body_names):
                hands.update(i for i,prefix in enumerate(hand_prefixes) if any(n.startswith(prefix) for n in body_names))
        if min(c.geom)>=0 and -c.dist>peak_pen:
            pair=[sim.body(sim.geom_bodyid[g]).name for g in c.geom]
            cross=any(n.startswith("g1_b/") for n in pair) and any(n.startswith(("g1_a/","training_")) for n in pair)
            roll=any(n in ("payout_drum","bandage_spool") for n in pair) and any(
                n.startswith(("training_","g1_")) and not n.startswith("g1_b/wuji_left/") for n in pair)
            if roll or cross:
                peak_pen,worst_pair=-c.dist,pair
        if cloth_id not in c.flex or not any(g>=0 and sim.body(sim.geom_bodyid[g]).name.startswith("g1_b/wuji_right/") for g in c.geom):
            continue
        point=tab[0]+segment*np.clip((c.pos-tab[0])@segment/max(segment@segment,1.e-12),0,1)
        if np.linalg.norm(c.pos-point)<.006:
            wrench=np.zeros(6)
            mujoco.mj_contactForce(sim,data,ci,wrench)
            normal+=max(0.,wrench[0])
    for i in hands:
        hand_frames[i]+=1
    peak_digit_load=np.maximum(peak_digit_load,digit_load)
    if min(digit_load)>.05 and digit_normals[0]@digit_normals[1]<-.5:
        opposed_s+=dt
        if not args.preload or t>=.25:
            free_opposed_s+=dt
    if t<5 and abs(turns)>.95:
        if gap_best is None or gap<gap_best["gap_mm"]:
            gap_best=dict(time_s=t,gap_mm=gap,force_n=normal)
            gap_best.update(edge_axial_mm=(1000*(tab-rows[0])@arm_axis).tolist(),
                            radial_error_mm=float(1000*np.max(abs(radii-.048))))
        if gap<=3 and normal>.01 and engaged is None:
            data.eq_active[clasp_ids]=1
            engaged=t
    if step%100==0:
        samples.append(dict(time_s=t,turns=turns,gap_mm=gap,tab_normal_n=normal,
                            forearm_displacement_mm=1000*np.linalg.norm(data.geom("manikin_forearm").xpos-initial_center)))
report=dict(scope="Prescribed robot joints and spool grasp, dynamic forearm and uncut cloth; initial end fixtures released at 5 s",
            source=args.trajectory.name,initial_grasp_registration_error_mm=1000*registration_error,closest_wrapped_seam=gap_best,engaged_s=engaged,
            maximum_material_turns_before_release=max_turns, peak_rigid_penetration_mm=1000*peak_pen,worst_pair=worst_pair,
            nearest_material_overlap=nearest_material,hand_object_contact_s=dict(zip(hand_prefixes,hand_frames*dt)),
            free_hold_radial_error_mm=1000*free_hold_gap,free_hold_winding_error_turns=free_hold_error,
            spool_right_middle_penetration_mm=1000*middle_spool_pen,
            peak_b_self_penetration_mm=1000*peak_self_pen,
            warnings=data.warning.number.tolist(),samples=samples)
if args.contact_grasp:
    report.update(scope="Prescribed robot joints, freely moving spool, dynamic forearm and uncut cloth",
                  max_spool_tracking_error_mm=1000*max_grasp_slip,first_20mm_tracking_error_s=first_grasp_loss,
                  opposed_handle_contact_s=opposed_s,peak_thumb_index_normal_n=peak_digit_load.tolist())
    report["static_gravity_wrench_screen"]=static_grasp
    if args.preload:
        report.update(stand_release_s=.25,opposed_after_stand_release_s=free_opposed_s)
suffix="_guide" if args.guide_tab else ""
if args.arm_anchor:
    suffix+="_armhold"
if args.follow_forearm:
    suffix+="_follow"
if args.protected_guide:
    suffix+="_clear"
if args.support_feedback:
    suffix+="_support"
if args.steer_roll:
    suffix+="_steer"
if args.contact_grasp:
    suffix+="_freegrasp"
if args.precut:
    report["scope"]=report["scope"].replace("uncut cloth","perforated cloth")
    suffix+="_precut"
if args.registered:
    suffix+="_registered"
if args.loaded_grip_n:
    suffix+=f"_grip{args.loaded_grip_n:g}N"
if args.test_hold:
    suffix+="_holdonly"
    report.update(test="stationary grasp only",free_hold_radial_error_mm=None,free_hold_winding_error_turns=None)
if args.power_grasp:
    suffix+="_power"
if args.shouldered_handle:
    suffix+="_lipped"
if args.isolate_handle:
    suffix+="_unloaded"
if args.pickup_grip:
    suffix+="_pickup"
if args.regrip_deg:
    report["regrip_center_error_mm"]=regrip_error
    suffix+=f"_spin{args.regrip_deg:g}"
if args.transverse_grasp:
    suffix+=f"_transverse{args.transverse_grasp}"
if args.wrench_grip:
    suffix+="_wrench"
if args.preload:
    suffix+="_preload"
if args.enclose:
    suffix+="_enclose"
if args.brace_handle:
    report["initial_right_index_support_error_mm"]=brace_error
    suffix+="_brace"
if args.centered_yoke:
    suffix+="_yoke"
if args.fit_yoke_arm:
    report["refitted_yoke_center_error_mm"]=float(1000*np.linalg.norm(spool_pos-nominal_spool))
    suffix+="_refit"
if layout["base_yaw_deg"]:
    suffix+=f"_yaw{layout['base_yaw_deg']:g}"
if args.clasp_row!=85:
    suffix+=f"_row{args.clasp_row}"
suffix+="_elbowfix"
if "_self" in args.trajectory.stem:
    suffix+="_"+hashlib.sha256(args.trajectory.read_bytes()).hexdigest()[:10]
(OUT/f"dual_spool_integrated_cloth_replay{suffix}.json").write_text(json.dumps(report,indent=2)+"\n")
