"""Plan placing the grasped dressing on the marked forearm in the registered dual-G1 scene."""
import copy

import mujoco
import numpy as np
from scipy.optimize import OptimizeResult,least_squares
from scipy.spatial.transform import Rotation


def screen(model,seed,base_offset=0.,repair_endpoint=False,refine_plan=None):
    d=copy.copy(seed)
    wrist=model.body("g1_a/wuji_right/r_wrist").id
    support=model.body("g1_a/wuji_left/l_wrist").id
    pad=model.geom("dressing_pad_contact").id
    fore=model.geom("manikin_forearm").id
    free=model.joint("dressing_pad_free").qposadr[0]
    right=[g for g in range(model.ngeom) if model.geom_contype[g] and model.body(model.geom_bodyid[g]).name.startswith("g1_a/wuji_right/")]
    def gap(a,b): return mujoco.mj_geomDistance(model,d,a,b,1.,None)
    initial=dict(forearm_to_dressing_gap_mm=1000*gap(fore,pad),right_hand_to_dressing_gap_mm=1000*min(gap(g,pad) for g in right),
                 center_to_wound_center_mm=1000*np.linalg.norm(d.geom_xpos[pad]-d.geom("wound_target_visual").xpos))
    support_pos=d.xpos[support].copy()
    support_rot=d.xmat[support].reshape(3,3).copy()
    wrist_rot=d.xmat[wrist].reshape(3,3).copy()
    local_center=wrist_rot.T@(d.geom_xpos[pad]-d.xpos[wrist])
    relative=wrist_rot.T@d.geom_xmat[pad].reshape(3,3)
    axis=d.geom_xmat[fore].reshape(3,3)[:,2].copy()
    center=d.geom_xpos[fore]+axis*(axis@(d.geom("wound_target_visual").xpos-d.geom_xpos[fore]))
    up=np.array([0.,0.,1.])-axis*axis[2]
    up/=np.linalg.norm(up)
    side=np.cross(axis,up)
    base=d.joint("g1_a/floating_base").qpos
    direction=center[:2]-base[:2]
    base[:2]+=base_offset*direction/np.linalg.norm(direction)
    joints=[j for j in range(model.njnt) if model.joint(j).name.startswith(("g1_a/waist_","g1_a/right_shoulder",
            "g1_a/right_elbow","g1_a/right_wrist","g1_a/left_shoulder","g1_a/left_elbow","g1_a/left_wrist"))]
    q,v=model.jnt_qposadr[joints],model.jnt_dofadr[joints]
    lo,hi=model.jnt_range[joints].T
    start=d.qpos[q].copy()
    reg=np.full(len(q),.0006)
    prior=start
    start_pad=seed.geom_xpos[pad].copy()
    start_orientation=seed.geom_xmat[pad].reshape(3,3).copy()
    padbody=model.geom_bodyid[pad]
    floor=model.geom("floor").id
    def stance_contact(c):
        return floor in c.geom and any(model.body(model.geom_bodyid[g]).name in
            ("g1_a/right_ankle_roll_link","g1_a/left_ankle_roll_link") for g in c.geom)
    stance_depth=max((-c.dist for c in seed.contact if min(c.geom)>=0 and stance_contact(c)),default=0.)
    initial["standing_foot_floor_depth_mm"]=1000*stance_depth
    def jac(body):
        jp,jr=np.zeros((3,model.nv)),np.zeros((3,model.nv))
        mujoco.mj_jacBody(model,d,jp,jr,body)
        return jp[:,v],jr[:,v]
    def apply_pad():
        R=d.xmat[wrist].reshape(3,3)
        d.qpos[free:free+3]=d.xpos[wrist]+R@local_center
        d.qpos[free+3:free+7]=np.roll(Rotation.from_matrix(R@relative).as_quat(),1)
        mujoco.mj_forward(model,d)
    def collision(active=None):
        worst=0.
        pair=[]
        for c in d.contact:
            if min(c.geom)<0 or (active is None and -c.dist<=worst): continue
            if stance_contact(c) and -c.dist<=stance_depth+1.e-7: continue
            a,b=model.geom_bodyid[c.geom]
            names=[model.body(j).name for j in (a,b)]
            if not any(n.startswith("g1_a/") for n in names) and padbody not in (a,b): continue
            if padbody in (a,b) and (fore in c.geom or any(n.startswith("g1_a/wuji_right/") for n in names)): continue
            if fore in c.geom and any(n.startswith("g1_a/wuji_left/") for n in names): continue
            if active is not None and c.dist<.001: active.add(tuple(map(int,c.geom)))
            if -c.dist>worst: worst,pair=-c.dist,names
        return 1000*worst,pair
    candidates=[]
    shortlist={(c["radial_angle_deg"],c["normal_sign"],c["twist_deg"]) for c in (refine_plan or {}).get("candidates",[])
               if any(t.get("interpolated_samples") for t in c.get("lift_transfer_lower",[]))}
    repair_from_failed=bool(refine_plan and not shortlist)
    if repair_from_failed:
        near=sorted((c for c in refine_plan["candidates"] if c["placement_error_mm"]<5),
                    key=lambda c:c["unintended_penetration_mm"])[:12]
        shortlist={(c["radial_angle_deg"],c["normal_sign"],c["twist_deg"]) for c in near}
    subdivisions=32 if refine_plan else 12
    for angle in ((0,15,-15,30,-30,45,-45,60,-60,90,-90) if repair_endpoint else (0,45,-45,90,-90)):
        az=np.deg2rad(angle)
        radial=np.cos(az)*up+np.sin(az)*side
        target=center+(model.geom_size[fore,0]+model.geom_size[pad,2]-.0001)*radial
        for flip in (1,-1):
            for twist in (range(0,360,20) if repair_endpoint and flip==1 else (0,90,180,270)):
                if refine_plan and (angle,flip,twist) not in shortlist: continue
                normal=flip*radial
                tangent=Rotation.from_rotvec(normal*np.deg2rad(twist)).apply(axis)
                desired=np.column_stack((tangent,np.cross(normal,tangent),normal))@relative.T
                wrist_target=target-desired@local_center
                reg[:]=.0006
                prior=start
                def fun(x):
                    d.qpos[q]=x
                    mujoco.mj_kinematics(model,d)
                    return np.r_[d.xpos[wrist]-wrist_target,.10*Rotation.from_matrix(d.xmat[wrist].reshape(3,3)@desired.T).as_rotvec(),
                                 2*(d.xpos[support]-support_pos),.16*Rotation.from_matrix(d.xmat[support].reshape(3,3)@support_rot.T).as_rotvec(),reg*(x-prior)]
                def deriv(x):
                    d.qpos[q]=x
                    mujoco.mj_kinematics(model,d)
                    mujoco.mj_comPos(model,d)
                    jp,jr=jac(wrist)
                    sp,sr=jac(support)
                    return np.vstack((jp,.10*jr,2*sp,.16*sr,np.diag(reg)))
                def correct(waypoint):
                    active=set()
                    for _ in range(4):
                        depth,_pair=collision(active)
                        if depth<=.2: break
                        pairs=sorted(active)
                        def clearance(x,with_jac):
                            basic=deriv(x) if with_jac else fun(x)
                            apply_pad()
                            extra=[]
                            for g,h in pairs:
                                pts=np.zeros(6)
                                dist=mujoco.mj_geomDistance(model,d,g,h,.015,pts)
                                if not with_jac:
                                    extra.append(4*min(0.,dist-.001))
                                    continue
                                row=np.zeros(len(v))
                                if abs(dist)>1.e-10 and dist<.001:
                                    normal=(pts[3:]-pts[:3])/dist
                                    for geom,sign,pos in ((g,-1,pts[:3]),(h,1,pts[3:])):
                                        b=model.geom_bodyid[geom]
                                        if b==padbody: b=wrist
                                        if not model.body(b).name.startswith("g1_a/"): continue
                                        jp=np.zeros((3,model.nv))
                                        mujoco.mj_jac(model,d,jp,None,pos,b)
                                        row+=sign*normal@jp[:,v]
                                extra.append(4*row)
                            return np.vstack((basic,extra)) if with_jac else np.r_[basic,extra]
                        waypoint=least_squares(lambda x:clearance(x,False),waypoint.x,
                            jac=lambda x:clearance(x,True),bounds=(lo,hi),max_nfev=40)
                        d.qpos[q]=waypoint.x
                        mujoco.mj_kinematics(model,d)
                        apply_pad()
                    return waypoint
                guess=start
                if refine_plan:
                    previous=next(c for c in refine_plan["candidates"] if (c["radial_angle_deg"],c["normal_sign"],c["twist_deg"])==(angle,flip,twist))
                    guess=np.asarray(previous["q_rad"])
                    prior=guess
                d.qpos[q]=guess
                mujoco.mj_kinematics(model,d)
                apply_pad()
                warm_depth,warm_pair=collision()
                keep=refine_plan and warm_depth<=.5 and -.5<=1000*gap(fore,pad)<=.5 and np.linalg.norm(d.geom_xpos[pad]-target)<=.003
                fit=OptimizeResult(x=guess.copy()) if keep else least_squares(fun,np.clip(guess,lo,hi),jac=deriv,bounds=(lo,hi),max_nfev=160)
                d.qpos[q]=fit.x
                mujoco.mj_kinematics(model,d)
                apply_pad()
                if repair_endpoint and not keep and np.linalg.norm(d.geom_xpos[pad]-target)<.015 and (repair_from_failed or collision()[0]<30.):
                    fit=correct(fit)
                error=1000*np.linalg.norm(d.geom_xpos[pad]-target)
                drift=1000*np.linalg.norm(d.xpos[support]-support_pos)
                rotation_error=np.rad2deg(Rotation.from_matrix(d.xmat[wrist].reshape(3,3)@desired.T).magnitude())
                pen,pair=collision()
                gap_mm=1000*gap(fore,pad)
                passed=error<=3. and drift<=2. and rotation_error<=5. and -.5<=gap_mm<=.5 and pen<=.5
                candidates.append(dict(radial_angle_deg=angle,normal_sign=flip,twist_deg=twist,
                    initial_candidate_penetration_mm=warm_depth,initial_candidate_pair=warm_pair,
                    placement_error_mm=error,forearm_gap_mm=gap_mm,support_drift_mm=drift,orientation_error_deg=rotation_error,
                    unintended_penetration_mm=pen,worst_pair=pair,passed_endpoint=bool(passed),q_rad=fit.x.tolist()))
                if passed:
                    peak=drift_peak=0.
                    worst_pair=[]
                    for u in np.linspace(0.,1.,81):
                        d.qpos[q]=start+u*(fit.x-start)
                        mujoco.mj_kinematics(model,d)
                        apply_pad()
                        current,which=collision()
                        if current>peak: peak,worst_pair=current,which
                        drift_peak=max(drift_peak,1000*np.linalg.norm(d.xpos[support]-support_pos))
                    candidates[-1]["linear_delivery"]=dict(samples=81,unintended_penetration_mm=peak,
                        worst_pair=worst_pair,support_drift_mm=drift_peak,passed=bool(peak<=.5 and drift_peak<=2.))
                    if base_offset==0. and not (repair_endpoint and any(p['passed'] for c in candidates for p in c.get('lift_transfer_lower',[]))):
                        paths=[]
                        target_R=desired@relative
                        spin=Rotation.from_matrix(target_R@start_orientation.T).as_rotvec()
                        for height in ((.24,.22,.26) if refine_plan else (.08,.16,.24)):
                            for lateral in ((-.10,-.12,-.08) if refine_plan else (0.,.10,-.10)):
                                raised=start_pad+[0,0,height]
                                above=target+[0,0,height]
                                middle=(raised+above)/2+lateral*side
                                knots=[start_pad,raised,middle,above,target]
                                nodes=[start.copy()]
                                path_peak=support_peak=position_peak=0.
                                bad_pair=[]
                                for i in range(1,4*subdivisions+1):
                                    t=(i-1)//subdivisions
                                    f=((i-1)%subdivisions+1)/subdivisions
                                    point=(1-f)*knots[t]+f*knots[t+1]
                                    blend=np.clip((i-subdivisions)/(2*subdivisions),0.,1.)
                                    desired=Rotation.from_rotvec(blend*spin).as_matrix()@start_orientation@relative.T
                                    wrist_target=point-desired@local_center
                                    prior=nodes[-1]
                                    reg=np.array([.001 if "/right_" in model.joint(j).name else .014 for j in joints])
                                    waypoint=least_squares(fun,nodes[-1],jac=deriv,bounds=(lo,hi),max_nfev=35)
                                    d.qpos[q]=waypoint.x
                                    mujoco.mj_kinematics(model,d)
                                    apply_pad()
                                    waypoint=correct(waypoint)
                                    depth,pair=collision()
                                    if depth>path_peak: path_peak,bad_pair=depth,pair
                                    support_peak=max(support_peak,1000*np.linalg.norm(d.xpos[support]-support_pos))
                                    position_peak=max(position_peak,1000*np.linalg.norm(d.geom_xpos[pad]-point))
                                    nodes.append(waypoint.x)
                                    if path_peak>1. or support_peak>3. or position_peak>5.: break
                                success=len(nodes)==4*subdivisions+1 and path_peak<=.5 and support_peak<=2. and position_peak<=3.
                                dense_count=0
                                final_gap=None
                                if success:
                                    for a,b in zip(nodes,nodes[1:]):
                                        for frac in np.arange(1,9)/8:
                                            d.qpos[q]=a+frac*(b-a)
                                            mujoco.mj_kinematics(model,d)
                                            apply_pad()
                                            depth,pair=collision()
                                            if depth>path_peak: path_peak,bad_pair=depth,pair
                                            support_peak=max(support_peak,1000*np.linalg.norm(d.xpos[support]-support_pos))
                                            dense_count+=1
                                    final_gap=1000*gap(fore,pad)
                                    success=path_peak<=.5 and support_peak<=2. and -.5<=final_gap<=.5
                                paths.append(dict(height_m=height,lateral_m=lateral,samples=len(nodes),peak_unintended_mm=path_peak,
                                    interpolated_samples=dense_count,final_forearm_gap_mm=final_gap,
                                    worst_pair=bad_pair,peak_support_drift_mm=support_peak,peak_pad_tracking_mm=position_peak,
                                    passed=bool(success),q_path=[x.tolist() for x in nodes] if success else None))
                        candidates[-1]["lift_transfer_lower"]=paths
    return dict(initial=initial,base_offset_m=base_offset,scope="Static targets with dressing rigidly carried for IK only. No physical transport or retention claim.",
                joints=[model.joint(j).name for j in joints],candidates=candidates)
