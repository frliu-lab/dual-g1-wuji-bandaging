"""Join complementary IK branches, then remeasure the full periodic sweep."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import lsq_linear

from build_spool_payout import SOURCE, TARGET, OUT


def branch(record, sign):
    rows=record["interpolation_samples"]
    angle=np.unwrap([r["spool_angle"] for r in rows])
    phase=sign*(angle-angle[0])/(2*np.pi)
    keep=np.r_[True,np.diff(np.maximum.accumulate(phase))>1.e-7]
    return phase[keep],np.array([r["guard_q_rad"] for r in rows])[keep]


def sample(phase, branch_data):
    grid,values=branch_data
    return np.stack([np.interp(phase,grid,column) for column in values.T],axis=-1)


parser=argparse.ArgumentParser()
parser.add_argument("forward",type=Path)
parser.add_argument("reverse",type=Path)
parser.add_argument("--repair-seam",action="store_true",help="Solve tool tracking and collision separation during the branch change")
parser.add_argument("--extra-radius-mm",type=float,default=0.)
args=parser.parse_args()
forward,reverse=[json.loads(p.read_text()) for p in (args.forward,args.reverse)]
names=forward["guard_joints"]
if names!=reverse["guard_joints"] or forward["orbit_center_world_m"]!=reverse["orbit_center_world_m"]:
    parser.error("Matching joints and orbit plane required")
layout=forward["samples"][0]
for key in ("base_shift_m","base_lateral_m","base_yaw_deg","entry_deg"):
    if layout[key]!=reverse["samples"][0][key]:
        parser.error("Initial layouts differ")
fwd,rev=branch(forward,1),branch(reverse,-1)
if np.max(abs(fwd[1][0]-rev[1][0]))>1.e-5:
    raise ValueError("Start configurations disagree")
model=mujoco.MjModel.from_xml_path(str(TARGET))
source=mujoco.MjModel.from_xml_path(str(SOURCE))
state=mujoco.MjData(model)
seed=np.load(OUT/"joint_b_pinchtab_rrt_path.npz")["qpos"][-1]
for j in range(source.njnt):
    name=source.joint(j).name
    if not name.startswith(("g1_a/","g1_b/")) and name not in ("training_elbow_hinge","bandage_spool_free"):
        continue
    width=7 if source.jnt_type[j]==mujoco.mjtJoint.mjJNT_FREE else 1
    a=source.jnt_qposadr[j]
    state.joint(name).qpos[:]=seed[a:a+width]
support=np.load(OUT/"joint_a_left_near_elbow_support_palm_only_candidate.npz")
for key in support["joint_names"]:
    state.joint(str(key)).qpos[:]=support["qpos"][source.joint(str(key)).qposadr]
mujoco.mj_forward(model,state)
wrist=state.body("g1_b/wuji_left/l_wrist")
guide=state.body("g1_b/wuji_right/r_wrist").xpos.copy()
relative=state.body("bandage_spool").xmat.reshape(3,3).T@wrist.xmat.reshape(3,3)
offset=np.asarray(forward["initial_spool_to_wrist_offset_m"])
center=np.asarray(forward["orbit_center_world_m"])
z=state.body("training_forearm_dynamic").xmat.reshape(3,3)@np.array([.34,-.17,-.04])
z/=np.linalg.norm(z)
x=np.cross([0,0,1],z)
x/=np.linalg.norm(x)
y=np.cross(z,x)
base=state.joint("g1_b/floating_base").qpos
direction=center[:2]-base[:2]
direction/=np.linalg.norm(direction)
base[:2]+=layout["base_shift_m"]*direction+layout["base_lateral_m"]*np.array([-direction[1],direction[0]])
base[3:]=np.roll((Rotation.from_euler("z",layout["base_yaw_deg"],degrees=True)*
                  Rotation.from_quat(np.roll(base[3:],-1))).as_quat(),1)
adrs=np.array([model.joint(n).qposadr[0] for n in names])
main=[model.joint(n).qposadr[0] for n in forward["joint_names"]]
body_names=[model.body(model.geom_bodyid[g]).name for g in range(model.ngeom)]
ids=[model.joint(n).id for n in names]
vadr=model.jnt_dofadr[ids]
if args.repair_seam:
    model.geom_margin[:]=np.maximum(model.geom_margin,.003)
spool_q=state.joint("bandage_spool_free").qpos
overlap=(max(0.,1-rev[0][-1]),min(1.,fwd[0][-1]))
width=min(.10,(overlap[1]-overlap[0])*.45)
if width<=0:
    raise ValueError(f"Arcs do not overlap: {overlap}")
centres=np.linspace(overlap[0]+width/2,overlap[1]-width/2,65)
errors=np.linalg.norm(sample(centres,fwd)-sample(1-centres,rev),axis=1)
seam=centres[np.argmin(errors)]
grid=np.arange(2017)/1440
phase=grid%1
u=np.clip((phase-seam)/width+.5,0.,1.)
blend=(u*u*(3-2*u))[:,None]
path=(1-blend)*sample(phase,fwd)+blend*sample(1-phase,rev)
rows=[]
previous=None
for index,q in enumerate(path):
    nominal=q
    u_now=phase[index]
    if args.repair_seam and seam-width*.8<u_now<seam+width*1.1:
        weight=np.clip(min((u_now-seam+width*.8)/(.25*width),(seam+width*1.1-u_now)/(.50*width)),0.,1.)
        q=q.copy() if previous is None else nominal+weight*(previous-path[index-1])
        q=np.clip(q,*model.jnt_range[ids].T)
        ang=layout["entry_deg"]*np.pi/180+2*np.pi*u_now
        radial=x*np.cos(ang)+y*np.sin(ang)
        desired=center+(.09+.001*args.extra_radius_mm*weight)*radial
        best=q.copy()
        best_cost=np.inf
        for iteration in range(35):
            state.qpos[adrs]=q
            mujoco.mj_kinematics(model,state)
            rot=wrist.xmat.reshape(3,3)@relative.T
            pos=wrist.xpos-rot@offset
            spool_q[:]=np.r_[pos,np.roll(Rotation.from_matrix(rot).as_quat(),1)]
            mujoco.mj_kinematics(model,state)
            mujoco.mj_comPos(model,state)
            mujoco.mj_collision(model,state)
            jp,jr=np.zeros((3,model.nv)),np.zeros((3,model.nv))
            mujoco.mj_jac(model,state,jp,jr,pos,wrist.id)
            mats=[jp[:,vadr],.08*np.cross(jr[:,vadr].T,rot[:,2]).T,.015*np.eye(len(q))]
            goals=[desired-pos,.08*(z-rot[:,2]),.015*(nominal-q)]
            for c in state.contact:
                if min(c.geom)<0 or c.dist>=.003: continue
                nm=[body_names[g] for g in c.geom]
                spool=any(n in ("payout_drum","bandage_spool") for n in nm) and any(
                    n.startswith(("g1_","training_")) and not n.startswith("g1_b/wuji_left/") for n in nm)
                robot=any(n.startswith("g1_b/") for n in nm) and (all(n.startswith("g1_b/") for n in nm)
                      or any(n.startswith(("g1_a/","training_")) for n in nm))
                if not (spool or robot): continue
                bodies=[wrist.id if n in ("payout_drum","bandage_spool") else model.geom_bodyid[g] for n,g in zip(nm,c.geom)]
                mujoco.mj_jac(model,state,jp,None,c.pos,bodies[0])
                mujoco.mj_jac(model,state,jr,None,c.pos,bodies[1])
                row=c.frame[:3]@(jr-jp)[:,vadr]
                if np.linalg.norm(row)<1.e-6: continue
                mats.append(8*row[None,:])
                goals.append([8*(.003-c.dist)])
            residual=np.concatenate(goals)
            cost=residual@residual
            if cost>best_cost+1.e-12:
                if max(abs(q-best))<1.e-5: break
                q=.5*(q+best)
                continue
            best_cost,best=cost,q.copy()
            lo,hi=model.jnt_range[ids].T-q
            delta=lsq_linear(np.vstack(mats),residual,bounds=(np.maximum(lo,-.04),np.minimum(hi,.04)),method="bvls").x
            if max(abs(delta))<1.e-4: break
            q=np.clip(q+delta,*model.jnt_range[ids].T)
        q=nominal+weight*(best-nominal)
    previous=q.copy()
    state.qpos[adrs]=q
    mujoco.mj_kinematics(model,state)
    rot=wrist.xmat.reshape(3,3)@relative.T
    pos=wrist.xpos-rot@offset
    spool_q[:]=np.r_[pos,np.roll(Rotation.from_matrix(rot).as_quat(),1)]
    mujoco.mj_forward(model,state)
    pen=middle=0.
    pair=[]
    for c in state.contact:
        if min(c.geom)<0 or c.dist>=0: continue
        nm=[body_names[g] for g in c.geom]
        spool=any(n in ("payout_drum","bandage_spool") for n in nm) and any(
            n.startswith(("g1_","training_")) and not n.startswith("g1_b/wuji_left/") for n in nm)
        robot=any(n.startswith("g1_b/") for n in nm) and (all(n.startswith("g1_b/") for n in nm)
                  or any(n.startswith(("g1_a/","training_")) for n in nm))
        if spool and any(n.startswith("g1_b/wuji_right/r_middle") for n in nm):
            middle=max(middle,-c.dist)
        if (spool or robot) and -c.dist>pen:
            pen,pair=-c.dist,nm
    delta=pos-center
    rows.append(dict(spool_angle=float(np.arctan2(y@delta,x@delta)),max_pen_mm=1000*pen,
                     spool_middle_pen_mm=1000*middle,pair=pair,guard_q_rad=q.tolist(),
                     q_rad=state.qpos[main].tolist(),position_m=pos.tolist(),radial_mm=1000*np.hypot(x@delta,y@delta),
                     axial_error_mm=1000*(z@delta),guide_wrist_error_mm=1000*np.linalg.norm(state.body("g1_b/wuji_right/r_wrist").xpos-guide)))
forward.update(scope="Periodic joint-space path reconstructed from complementary sweeps; rigid geometry audit",
               interpolation_samples=rows,branch_sources=[args.forward.name,args.reverse.name],
               switch_turn=float(seam),blend_width_turns=float(width),joint_mismatch_l2_rad=float(np.min(errors)))
filename=args.forward.stem+"_periodic.json"
if args.repair_seam:
    filename=filename.replace(".json",f"_repair{args.extra_radius_mm:g}.json")
(OUT/filename).write_text(json.dumps(forward,indent=2)+"\n")
print(filename,len(rows),max(row["max_pen_mm"] for row in rows))
