"""Follow a screened right-hand approach in the moving reel frame during winding."""
import copy
import json

import mujoco
import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation


class ReceivingAssist:
    def __init__(self, path, model, seed, names, tracks, positions, relative, carry_wrist):
        rec=json.loads(path.read_text())
        if not rec["opposite_handle_prototype"] or rec["base_yaw_deg"]:
            raise ValueError("A double-ended receiving pose at the current base placement is required")
        candidates=[(s["path_fraction"],c,t) for s in rec["samples"] for c in s["candidates"]
                    for t in c.get("local_finger_approach",{}).get("trials",[]) if t["passed"]]
        if not candidates: raise ValueError(f"No screened local approach in {path.name}")
        phase,c,trial=min(candidates,key=lambda p:(p[0],p[2]["worst_unintended_penetration_mm"]))
        self.fraction=phase
        self.joint_path=np.asarray(trial["reversed_approach_q_rad"])
        ids=[model.joint(n).id for n in c["local_finger_approach"]["joints"]]
        self.q,self.v=model.jnt_qposadr[ids],model.jnt_dofadr[ids]
        self.bounds=model.jnt_range[ids].T
        self.previous=seed.qpos[self.q].copy()
        self.wrist=model.body("g1_b/wuji_right/r_wrist").id
        self.reel=model.body("bandage_spool").id
        self.handle=model.geom("receiving_handle_prototype").id
        self.pads={g for g in range(model.ngeom) if model.geom_contype[g] and model.body(model.geom_bodyid[g]).name in
                   ("g1_b/wuji_right/r_index_finger_tip_sensor_frame","g1_b/wuji_right/r_thumb_tip_sensor_frame")}
        self.hand_geoms=np.asarray([g for g in range(model.ngeom) if model.geom_contype[g] and
                                   model.body(model.geom_bodyid[g]).name.startswith(("g1_b/wuji_right/","g1_b/right_wrist","g1_b/right_elbow","g1_b/right_shoulder"))])
        self.obstacles=np.asarray([g for g in range(model.ngeom) if model.geom_contype[g] and
                                   model.body(model.geom_bodyid[g]).name.startswith(("training_","g1_a/","g1_b/wuji_left/","g1_b/left_",
                                   "g1_b/torso","g1_b/pelvis","g1_b/waist","bandage_spool","payout_drum"))])
        self.check_pair=np.ones((len(self.hand_geoms),len(self.obstacles)),dtype=bool)
        exclusions=set(model.exclude_signature.tolist())
        for i,g in enumerate(self.hand_geoms):
            for j,o in enumerate(self.obstacles):
                a,b=sorted((int(model.geom_bodyid[g]),int(model.geom_bodyid[o])))
                wa,wb=model.body_weldid[[a,b]]
                if wa==wb or int(model.body_weldid[model.body_parentid[wa]])==wb or int(model.body_weldid[model.body_parentid[wb]])==wa or ((a<<16)+b) in exclusions:
                    self.check_pair[i,j]=False
        fk=copy.copy(seed)
        ix=round(phase*(len(tracks)-1))
        fk.qpos[[model.joint(n).qposadr[0] for n in names]]=tracks[ix]
        mujoco.mj_kinematics(model,fk)
        rotation=fk.body(carry_wrist).xmat.reshape(3,3)@relative.T
        fk.qpos[[model.joint(n).qposadr[0] for n in rec["joints"]]]=c["receiving_q_rad"]
        self.frames=[]
        for node in self.joint_path:
            fk.qpos[self.q]=node
            mujoco.mj_kinematics(model,fk)
            self.frames.append((rotation.T@(fk.xpos[self.wrist]-positions[ix]),rotation.T@fk.xmat[self.wrist].reshape(3,3)))
        self.pad_seconds=0.
        self.opposed_seconds=0.
        self.dual_grip_streak=0.
        self.longest_dual_grip=0.
        self.transfer_ready=False

    def advance(self, model, data, progress, dt, lost=False):
        u=np.clip((progress-self.fraction+.25)/.25,0.,1.)
        k=round(u*(len(self.frames)-1))
        offset,rot=self.frames[k]
        data.qpos[self.q]=self.previous
        mujoco.mj_kinematics(model,data)
        mujoco.mj_comPos(model,data)
        reel_rot=data.xmat[self.reel].reshape(3,3)
        err=data.xpos[self.reel]+reel_rot@offset-data.xpos[self.wrist]
        angular=Rotation.from_matrix(reel_rot@rot@data.xmat[self.wrist].reshape(3,3).T).as_rotvec()
        jp,jr=np.zeros((3,model.nv)),np.zeros((3,model.nv))
        mujoco.mj_jacBody(model,data,jp,jr,self.wrist)
        A=np.vstack((jp[:,self.v],.055*jr[:,self.v],.025*np.eye(len(self.v))))
        target=np.r_[8*err,.33*angular,.12*(self.joint_path[k]-self.previous)]
        if lost: target[:]=0.
        centers=data.geom_xpos[self.hand_geoms,None,:]-data.geom_xpos[self.obstacles]
        broad=model.geom_rbound[self.hand_geoms,None]+model.geom_rbound[self.obstacles]+.028
        near_rows=[]
        near_goals=[]
        near_pairs=[]
        for hi,oi in zip(*np.where(self.check_pair & (np.sum(centers**2,axis=2)<broad**2))):
            g,o=self.hand_geoms[hi],self.obstacles[oi]
            if g in self.pads and o==self.handle and not lost: continue
            pts=np.zeros(6)
            dist=mujoco.mj_geomDistance(model,data,o,g,.028,pts)
            if dist>=.025 or abs(dist)<1.e-9: continue
            jac=np.zeros_like(jp)
            mujoco.mj_jac(model,data,jac,None,pts[3:],model.geom_bodyid[g])
            margin=.006 if o==self.handle else .018
            if dist>=margin: continue
            near_rows.append(12.*(pts[3:]-pts[:3])@jac[:,self.v]/dist)
            near_goals.append(12.*min(.35,35.*(margin-dist)))
            near_pairs.append((o,g,dist))
        if near_rows:
            A=np.vstack((A,near_rows))
            target=np.r_[target,near_goals]
        dq=lsq_linear(A,target,bounds=(-1.5,1.5),method="bvls",max_iter=35).x if near_rows else np.clip(np.linalg.lstsq(A,target,rcond=None)[0],-1.5,1.5)
        next_pose=np.clip(self.previous+dt*dq,*self.bounds)
        if near_pairs:
            increment=next_pose-self.previous
            for scale in (1.,.5,.125,0.):
                next_pose=self.previous+scale*increment
                data.qpos[self.q]=next_pose
                mujoco.mj_kinematics(model,data)
                if all(mujoco.mj_geomDistance(model,data,o,g,.028,None)>=min(.002,start)-1.e-7
                       for o,g,start in near_pairs): break
        data.qvel[self.v]=(next_pose-self.previous)/dt
        data.qpos[self.q]=next_pose
        self.previous=next_pose

    def observe(self,model,data,dt,carrying_opposed):
        normals={}
        for i,c in enumerate(data.contact):
            if self.handle not in c.geom: continue
            other=next((g for g in c.geom if g in self.pads),None)
            if other is None: continue
            wrench=np.zeros(6)
            mujoco.mj_contactForce(model,data,i,wrench)
            if wrench[0]>.1:
                normals[other]=c.frame[:3]*(1 if c.geom[0]==self.handle else -1)
        self.pad_seconds+=dt*bool(normals)
        opposed=False
        if len(normals)==2:
            a,b=normals.values()
            opposed=a@b<-.5
        self.opposed_seconds+=dt*opposed
        self.dual_grip_streak=self.dual_grip_streak+dt if opposed and carrying_opposed else 0.
        self.longest_dual_grip=max(self.longest_dual_grip,self.dual_grip_streak)
        if self.dual_grip_streak>=.1-1.e-8:
            self.transfer_ready=True
