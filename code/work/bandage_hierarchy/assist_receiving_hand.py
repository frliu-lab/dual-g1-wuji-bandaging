"""Follow a screened right-hand approach in the moving reel frame during winding."""
import copy
import json

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


class ReceivingAssist:
    def __init__(self, path, model, seed, names, tracks, positions, relative, carry_wrist):
        rec=json.loads(path.read_text())
        if not rec["opposite_handle_prototype"] or rec["base_yaw_deg"]:
            raise ValueError("A double-ended receiving pose at the current base placement is required")
        candidates=[(s["path_fraction"],c,t) for s in rec["samples"] for c in s["candidates"]
                    for t in c.get("local_finger_approach",{}).get("trials",[]) if t["passed"]]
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

    def advance(self, model, data, progress, dt):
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
        dq=np.linalg.lstsq(A,target,rcond=None)[0]
        next_pose=np.clip(self.previous+dt*np.clip(dq,-1.5,1.5),*self.bounds)
        data.qvel[self.v]=(next_pose-self.previous)/dt
        data.qpos[self.q]=next_pose
        self.previous=next_pose

    def observe(self,model,data,dt):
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
        if len(normals)==2:
            a,b=normals.values()
            self.opposed_seconds+=dt*(a@b<-.5)
