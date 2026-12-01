"""Gravity-load a free reel against the receiving hand at a screened handoff pose."""
import copy

import mujoco
import numpy as np
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation


def verify_saved_paths(model,seed,names,tracks,positions,relative,wrist,records):
    """Replay archived approach configurations with the carrier and reel at the screened pose."""
    verified=[]
    d=copy.copy(seed)
    gq=[model.joint(n).qposadr[0] for n in names]
    handle=model.geom("receiving_handle_prototype").id
    for filename,rec in records:
        q=[model.joint(n).qposadr[0] for n in rec["joints"]]
        for sample in rec["samples"]:
            ix=round(sample["path_fraction"]*(len(tracks)-1))
            for c in sample["candidates"]:
                approach_record=c.get("local_finger_approach",{})
                for trial in approach_record.get("trials",[]):
                    path=trial.get("reversed_approach_q_rad")
                    if not path: continue
                    d.qpos[:]=seed.qpos
                    d.qpos[gq]=tracks[ix]
                    mujoco.mj_kinematics(model,d)
                    rot=d.body(wrist).xmat.reshape(3,3)@relative.T
                    base=d.joint("g1_b/floating_base").qpos
                    if rec["base_yaw_deg"]:
                        towards=positions[ix][:2]-base[:2]
                        base[:2]+=.08*towards/np.linalg.norm(towards)
                        turn=Rotation.from_euler("z",rec["base_yaw_deg"],degrees=True)
                        base[3:]=np.roll((turn*Rotation.from_quat(np.roll(base[3:],-1))).as_quat(),1)
                    d.joint("bandage_spool_free").qpos[:]=np.r_[positions[ix],np.roll(Rotation.from_matrix(rot).as_quat(),1)]
                    d.qpos[q]=c["receiving_q_rad"]
                    path_q=[model.joint(n).qposadr[0] for n in approach_record["joints"]]
                    digits=["thumb","index_finger"]+(["middle_finger"] if len(c["distal_gaps_mm"])==3 else [])
                    pads=[next(g for g in range(model.ngeom) if model.geom_contype[g] and
                               model.body(model.geom_bodyid[g]).name=="g1_b/wuji_right/r_"+digit+"_tip_sensor_frame") for digit in digits]
                    peak=np.zeros(2)
                    gaps=[]
                    path=np.asarray(path)
                    nodes=[a+f*(b-a) for a,b in zip(path,path[1:]) for f in np.arange(8)/8]+[path[-1]]
                    for i,node in enumerate(nodes):
                        d.qpos[path_q]=node
                        mujoco.mj_forward(model,d)
                        if i in (0,len(nodes)-1):
                            gaps.append([1000*mujoco.mj_geomDistance(model,d,handle,g,.2,None) for g in pads])
                        for con in d.contact:
                            if min(con.geom)<0 or con.dist>=0: continue
                            bodies=[model.body(model.geom_bodyid[g]).name for g in con.geom]
                            if not any(n.startswith(("g1_b/right_","g1_b/wuji_right/")) for n in bodies): continue
                            slot=int(handle in con.geom and any(g in pads for g in con.geom))
                            peak[slot]=max(peak[slot],-1000*con.dist)
                    passed=min(gaps[0])>=25. and min(gaps[1])>=-1. and max(gaps[1])<=.5 and peak[0]<=.1 and peak[1]<=1.
                    verified.append(dict(file=filename,path_fraction=sample["path_fraction"],z_mm=c["z_mm"],azimuth_deg=c["azimuth_deg"],
                                         samples=len(nodes),start_pad_gaps_mm=gaps[0],end_pad_gaps_mm=gaps[1],
                                         peak_unintended_mm=peak[0],peak_pad_mm=peak[1],passed=bool(passed)))
    return verified


def approach(model, pose, handle, pads):
    """Reverse a collision-checked opening and withdrawal at fixed carrier pose."""
    receiver="g1_b/wuji_right/"
    joints=[j for j in range(model.njnt) if model.joint(j).name.startswith(
        (receiver,"g1_b/right_shoulder","g1_b/right_elbow","g1_b/right_wrist"))]
    q,v=model.jnt_qposadr[joints],model.jnt_dofadr[joints]
    lo,hi=model.jnt_range[joints].T
    bodies=[model.geom_bodyid[group[0]] for group in pads]
    local=[]
    starts=[]
    normals=[]
    for group,b in zip(pads,bodies):
        pts=np.zeros(6)
        dist=mujoco.mj_geomDistance(model,pose,handle,group[0],.1,pts)
        starts.append(pts[3:].copy())
        local.append(pose.xmat[b].reshape(3,3).T@(pts[3:]-pose.xpos[b]))
        normals.append((pts[3:]-pts[:3])/dist)
    axis=pose.geom_xpos[handle]-pose.body("payout_drum").xpos
    palm=pose.body(receiver+"r_wrist").xpos-np.mean(starts,axis=0)
    trials=[]
    d=copy.copy(pose)
    def penetration():
        other=pad=0.
        for c in d.contact:
            if min(c.geom)<0 or c.dist>=0: continue
            names=[model.body(model.geom_bodyid[g]).name for g in c.geom]
            if not any(n.startswith((receiver,"g1_b/right_")) for n in names): continue
            if handle in c.geom and any(g in group for group in pads for g in c.geom):
                pad=max(pad,-c.dist)
            else:
                other=max(other,-c.dist)
        return pad,other
    lateral=np.cross(axis/np.linalg.norm(axis),normals[0])
    lateral/=max(np.linalg.norm(lateral),1.e-8)
    directions=[axis,palm,axis/np.linalg.norm(axis)+palm/np.linalg.norm(palm)]
    if np.linalg.norm(lateral)>.9:
        directions.extend((lateral,-lateral,lateral+axis/np.linalg.norm(axis),-lateral+axis/np.linalg.norm(axis)))
    for outward in directions:
        d.qpos[:]=pose.qpos
        retreat=outward/np.linalg.norm(outward)
        path=[d.qpos[q].tolist()]
        worst=0.
        achieved=0.
        for step in range(1,61):
            targets=starts+min(1.,step/20)*.008*np.array(normals)+max(0.,(step-20)/40)*.040*retreat
            for _ in range(4):
                mujoco.mj_forward(model,d)
                matrices=[.002*np.eye(len(v))]
                goals=[.002*(pose.qpos[q]-d.qpos[q])]
                for b,p,target in zip(bodies,local,targets):
                    actual=d.xpos[b]+d.xmat[b].reshape(3,3)@p
                    jac=np.zeros((3,model.nv))
                    mujoco.mj_jac(model,d,jac,None,actual,b)
                    matrices.append(jac[:,v])
                    goals.append(target-actual)
                delta=np.linalg.lstsq(np.vstack(matrices),np.concatenate(goals),rcond=None)[0]
                d.qpos[q]=np.clip(d.qpos[q]+np.clip(delta,-.018,.018),lo,hi)
            mujoco.mj_forward(model,d)
            worst=max(worst,penetration()[1])
            achieved=min(mujoco.mj_geomDistance(model,d,handle,group[0],.1,None) for group in pads)
            path.append(d.qpos[q].tolist())
            if worst>.0001: break
        passed=len(path)==61 and achieved>=.025 and worst<=.0001
        dense_count=0
        dense_pad=0.
        if passed:
            for a,b in zip(path,path[1:]):
                for u in np.linspace(0.,1.,5):
                    d.qpos[q]=(1-u)*np.asarray(a)+u*np.asarray(b)
                    mujoco.mj_forward(model,d)
                    pad,other=penetration()
                    worst=max(worst,other)
                    dense_pad=max(dense_pad,pad)
                    dense_count+=1
            passed=worst<=.0001 and dense_pad<=.001
        trials.append(dict(sample_count=len(path),final_min_pad_clearance_mm=1000*achieved,
                           dense_checks=dense_count,dense_pad_penetration_mm=1000*dense_pad,
                           worst_unintended_penetration_mm=1000*worst,passed=bool(passed),
                           reversed_approach_q_rad=path[::-1] if passed else None))
    return dict(joints=[model.joint(j).name for j in joints],trials=trials)


def probe(model, pose, handle, pads):
    reel = model.joint("bandage_spool_free")
    shaft = model.joint("payout_axle")
    hand = "g1_b/wuji_right/"
    acts = [a for a in range(model.nu) if model.actuator(a).name.startswith(hand)]
    joints = model.actuator_trnid[acts, 0]
    q, v = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    free_q = np.r_[q, reel.qposadr[0]:reel.qposadr[0]+7, shaft.qposadr]
    free_v = np.r_[v, reel.dofadr[0]:reel.dofadr[0]+6, shaft.dofadr]
    pinned_q = np.setdiff1d(np.arange(model.nq),free_q)
    pinned_v = np.setdiff1d(np.arange(model.nv),free_v)
    reel_geoms = {g for g in range(model.ngeom) if model.body(model.geom_bodyid[g]).name in ("bandage_spool","payout_drum")}
    masks = [model.geom_contype,model.geom_conaffinity,model.flex_contype,model.flex_conaffinity]
    original = [a.copy() for a in masks]
    external = [g for g in range(model.ngeom) if g not in reel_geoms and not model.body(model.geom_bodyid[g]).name.startswith(hand)]
    ref = pose.qpos[q].copy()
    # Joint displacement that brings the two opposing pad surfaces inward.
    J = []
    force_basis=[]
    joint_basis=[]
    reel_bodies=[model.body(n).id for n in ("bandage_spool","payout_drum")]
    mass=model.body_mass[reel_bodies]
    center=np.average(pose.xipos[reel_bodies],axis=0,weights=mass)
    for group in pads:
        pts = np.zeros(6)
        geom = group[0]
        dist = mujoco.mj_geomDistance(model,pose,handle,geom,.1,pts)
        if abs(dist)<1.e-12:
            raise ValueError("Coincident closest points give no surface normal")
        normal = (pts[3:]-pts[:3])/dist
        jac = np.zeros((3,model.nv))
        mujoco.mj_jac(model,pose,jac,None,pts[3:],model.geom_bodyid[geom])
        J.append(normal@jac[:,v])
        tangent=np.cross(normal,np.eye(3)[np.argmin(abs(normal))])
        tangent/=np.linalg.norm(tangent)
        for theta in np.arange(8)*np.pi/4:
            f=-normal+.7*(np.cos(theta)*tangent+np.sin(theta)*np.cross(normal,tangent))
            force_basis.append(np.r_[f,np.cross(pts[:3]-center,f)/.04])
            joint_basis.append(jac[:,v].T@f)
    J = np.asarray(J)
    direction = J.T@np.linalg.solve(J@J.T+1.e-6*np.eye(len(pads)),-np.ones(len(pads)))
    W=np.array(force_basis).T
    T=np.array(joint_basis).T
    demand=np.r_[-mass.sum()*model.opt.gravity,np.zeros(3)]
    groups=np.repeat(np.eye(len(pads)),8,axis=1)
    bounds=np.vstack((np.c_[W,-np.ones(6)],np.c_[-W,-np.ones(6)],
                      np.c_[groups,np.zeros(len(pads))],np.c_[-groups,np.zeros(len(pads))],
                      np.c_[T,np.zeros(len(acts))],np.c_[-T,np.zeros(len(acts))]))
    limits=np.r_[demand,-demand,np.full(len(pads),5.),np.full(len(pads),-1.),
                 model.actuator_forcerange[acts,1],-model.actuator_forcerange[acts,0]]
    result=linprog(np.r_[np.full(W.shape[1],.0001),1.],A_ub=bounds,b_ub=limits,bounds=(0,None),method="highs")
    feedforward=T@result.x[:-1]/model.actuator_gainprm[acts,0] if result.success else None
    power = np.zeros(len(q))
    for digit in ("middle_finger","ring_finger","pinky"):
        body=model.body(hand+"r_"+digit+"_tip_sensor_frame").id
        geom=next(g for g in range(model.ngeom) if model.geom_bodyid[g]==body and model.geom_contype[g])
        if any(geom in group for group in pads): continue
        pts=np.zeros(6)
        gap=mujoco.mj_geomDistance(model,pose,handle,geom,.25,pts)
        jac=np.zeros((3,model.nv))
        mujoco.mj_jac(model,pose,jac,None,pts[3:],body)
        row=(pts[3:]-pts[:3])@jac[:,v]/max(gap,1.e-5)
        power-=row*(gap+.008)/(row@row+1.e-5)
    trials = []
    try:
        model.geom_contype[external]=model.geom_conaffinity[external]=0
        model.flex_contype[:]=model.flex_conaffinity[:]=0
        commands=[(travel,assist,False) for travel,assist in [(-6.,False),(0.,False),(3.,False),(6.,False),(10.,False),
                              (18.,False),(30.,False),(18.,True),(30.,True)]]
        if feedforward is not None: commands.extend([(6.,False,True),(18.,False,True),(18.,True,True)])
        d=copy.copy(pose)
        for travel,assist,gravity_control in commands:
            mujoco.mj_resetData(model,d)
            d.qpos[:]=pose.qpos
            d.mocap_pos[:]=pose.mocap_pos
            d.mocap_quat[:]=pose.mocap_quat
            d.eq_active[:]=0
            d.qvel[:]=0
            d.qacc_warmstart[:]=0
            dt=model.opt.timestep
            start=pose.qpos[reel.qposadr[0]:reel.qposadr[0]+7].copy()
            held=0.
            max_drift=0.
            peak_load=np.zeros(len(pads))
            other_contact=0.
            for step in range(round(1.25/dt)):
                t=step*dt
                d.qpos[pinned_q]=pose.qpos[pinned_q]
                d.qvel[pinned_v]=0.
                if t<.25:
                    d.qpos[reel.qposadr[0]:reel.qposadr[0]+7]=start
                    d.qvel[reel.dofadr[0]:reel.dofadr[0]+6]=0.
                bias=travel*.001*direction+(power if assist else 0.)
                if gravity_control: bias+=feedforward
                d.ctrl[acts]=np.clip(ref+min(1.,t/.15)*bias,*model.actuator_ctrlrange[acts].T)
                mujoco.mj_step(model,d)
                if t<.25: continue
                drift=np.linalg.norm(d.joint("bandage_spool_free").qpos[:3]-start[:3])
                max_drift=max(max_drift,drift)
                loads=np.zeros(len(pads))
                normals=np.zeros((len(pads),3))
                other=False
                for ci,c in enumerate(d.contact):
                    if not reel_geoms.intersection(c.geom): continue
                    wrench=np.zeros(6)
                    mujoco.mj_contactForce(model,d,ci,wrench)
                    if wrench[0]<=.01: continue
                    for k,group in enumerate(pads):
                        if handle in c.geom and any(g in group for g in c.geom):
                            loads[k]+=wrench[0]
                            normals[k]+=wrench[0]*c.frame[:3]*(1 if c.geom[0]==handle else -1)
                            break
                    else:
                        other=True
                peak_load=np.maximum(peak_load,loads)
                other_contact+=dt*other
                product=np.linalg.norm(normals[0])*np.linalg.norm(normals[1])
                held+=dt*(min(loads)>.01 and normals[0]@normals[1]<-.5*product and drift<.005)
                if drift>.025 or any(d.warning.number): break
            trials.append(dict(closure_travel_mm=travel,three_extra_digits=assist,gravity_feedforward=gravity_control,
                               static_wrench_residual_scaled_n=(float(result.x[-1]) if result.success else None),
                               opposed_within_5mm_s=held,
                               peak_pad_normal_n=peak_load.tolist(),peak_drift_mm=1000*max_drift,
                               other_hand_reel_contact_s=other_contact,warnings=d.warning.number.tolist(),
                               passed=bool(held>=1.-1.e-8 and not any(d.warning.number))))
    finally:
        for arr,old in zip(masks,original): arr[:]=old
    return trials
