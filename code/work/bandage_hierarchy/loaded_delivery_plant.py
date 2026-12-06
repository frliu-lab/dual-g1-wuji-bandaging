"""A flexible, gravity-loaded payout roll driven by the rigid-model WBC."""
import copy
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from build_spool_payout import build
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def clearance_damper(m,clearance=.014,protect_receiver=False,guard_pinky=False,independent_digits=False):
    groups=[np.array([g for g in range(m.ngeom) if m.geom_contype[g] and m.body(m.geom_bodyid[g]).name.startswith(prefix)]) for prefix in ("g1_a/","g1_b/")]
    ga,gb=np.meshgrid(*groups,indexing="ij")
    ga,gb=ga.ravel(),gb.ravel()
    family=np.zeros(len(ga),dtype=int)
    if protect_receiver:
        names=[m.body(m.geom_bodyid[g]).name for g in range(m.ngeom)]
        receiving=[g for g,n in enumerate(names) if n.startswith("g1_b/wuji_right/") and m.geom_contype[g]]
        for i,others in enumerate(([g for g,n in enumerate(names) if n in ("bandage_spool","payout_drum") and m.geom_contype[g]],
                                   [g for g,n in enumerate(names) if n.startswith("g1_b/wuji_left/") and m.geom_contype[g]]),1):
            a,b=np.meshgrid(receiving,others,indexing="ij")
            ga=np.r_[ga,a.ravel()];gb=np.r_[gb,b.ravel()]
            family=np.r_[family,np.full(a.size,i)]
    if guard_pinky:
        tips=[g for g in range(m.ngeom) if m.geom_contype[g] and m.body(m.geom_bodyid[g]).name.startswith("g1_b/wuji_right/r_pinky_")]
        ga=np.r_[ga,tips];gb=np.r_[gb,np.full(len(tips),m.geom("manikin_forearm").id)]
        family=np.r_[family,np.full(len(tips),3)]
    outer=(m.geom_rbound[ga]+m.geom_rbound[gb]+.045)**2
    digit_dofs=np.array([m.jnt_dofadr[j] for j in range(m.njnt) if "/wuji_" in (m.joint(j).name or "")],dtype=int) if independent_digits else None
    def compute(d):
        delta=d.geom_xpos[ga]-d.geom_xpos[gb]
        close=np.flatnonzero(np.einsum("ij,ij->i",delta,delta)<outer)
        active=[]
        for k in close:
            a,b=ga[k],gb[k]
            pts=np.zeros(6)
            gap=mj.mj_geomDistance(m,d,a,b,.045,pts)
            if gap>=.045 or abs(gap)<1.e-9: continue
            normal=(pts[3:]-pts[:3])/gap
            ja=np.zeros((3,m.nv));jb=np.zeros_like(ja)
            da=np.zeros_like(ja);db=np.zeros_like(ja)
            for geom,point,jac,djac in ((a,pts[:3],ja,da),(b,pts[3:],jb,db)):
                body=m.geom_bodyid[geom]
                mj.mj_jac(m,d,jac,None,point,body)
                mj.mj_jacDot(m,d,djac,None,point,body)
            row=normal@(jb-ja)
            speed=row@d.qvel
            margin=clearance if family[k]==0 else (.012 if family[k]==3 else .003)
            lower=150*(margin-gap)-25*speed-normal@(db-da)@d.qvel
            if independent_digits and family[k]==0 and np.any(row[digit_dofs]):
                # The finger driver issues its own position setpoints after inverse dynamics.
                # Assign cross-hand braking to the arm chains and retain measured finger velocity.
                row[digit_dofs]=0.
                lower+=10.*max(0.,-speed)
            active.append((gap+.07*min(0.,speed)-margin,row,lower,family[k]))
        J=np.zeros((8,m.nv)); low=np.full(8,-1.)
        ordered=sorted(active,key=lambda x:x[0])
        selected=list(range(min(len(ordered),8)))
        if protect_receiver or guard_pinky:
            reserved=[j for f in range(4) for j in [k for k,x in enumerate(ordered) if x[3]==f][:2]]
            selected=(reserved+[k for k in range(len(ordered)) if k not in reserved])[:8]
        for i,k in enumerate(selected):
            _,row,bound,_=ordered[k]
            J[i]=row; low[i]=bound
        return J,low
    return compute


def place_bedside(m,d,plan=None,standoff=0.,wound=None,side_entry=False,bedside_yaw=None):
    """Screen collision-free initial bed-side stances preserving both loaded wrists."""
    mj.mj_forward(m,d)
    seed=d.qpos.copy()
    arm=d.geom("manikin_forearm").xpos.copy()
    center=d.body("bandage_spool").xpos.copy()
    if wound is not None:
        arm_frame=d.geom("manikin_forearm").xmat.reshape(3,3).copy()
        patch=arm+arm_frame@wound
        tips=[d.body("g1_b/wuji_right/r_"+n+"_tip_sensor_frame").xpos for n in ("thumb","index_finger")]
        lead_offset=np.mean(tips,axis=0)-center
        little_offset=d.body("g1_b/wuji_right/r_pinky_tip_sensor_frame").xpos.copy()-center
        ring_center=arm+arm_frame[:,2]*wound[2]
    joints=[d.joint("g1_b/floating_base"),d.joint("bandage_spool_free")]
    initial=[j.qpos.copy() for j in joints]
    names=[m.body(b).name for b in m.geom_bodyid]
    moving=[n.startswith("g1_b/") or n in ("bandage_spool","payout_drum") for n in names]
    best=None
    nodes=None
    if plan:
        paths=[p for c in plan["candidates"] for p in c.get("lift_transfer_lower",[]) if p["passed"]]
        path=min(paths,key=lambda p:(p["peak_unintended_mm"],p["peak_pad_tracking_mm"]))
        full=np.asarray(path["q_path"])
        nodes=full[np.unique(np.linspace(0,len(full)-1,min(35,len(full))).astype(int))]
        q=m.jnt_qposadr[[m.joint(n).id for n in plan["joints"]]]
        # Expand only B's collision query envelope during the stance screen.
        original=m.geom_margin.copy()
        m.geom_margin[[i for i in range(m.ngeom) if names[i].startswith("g1_b/")]]+=.025
    for az in np.arange(0,360,30):
        direction=np.r_[np.cos(np.deg2rad(az)),np.sin(np.deg2rad(az))]
        for yaw in (np.arange(-180,180,30) if bedside_yaw is None else (bedside_yaw,)):
            R=Rotation.from_euler("z",yaw,degrees=True)
            for radius in ((.065,.085,.11,.15,.19,.24) if wound is not None else (.085,.13,.18,.24)):
                origin=arm if wound is None else patch
                dest=np.r_[origin[:2]+radius*direction,center[2]]
                if standoff:
                    pelvis=dest+R.apply(initial[0][:3]-center)
                    away=pelvis[:2]-d.body("g1_a/pelvis").xpos[:2]
                    dest[:2]+=standoff*away/max(1.e-8,np.linalg.norm(away))
                for j,old in zip(joints,initial):
                    j.qpos[:3]=dest+R.apply(old[:3]-center)
                    j.qpos[3:]=np.roll((R*Rotation.from_quat(np.roll(old[3:],-1))).as_quat(),1)
                mj.mj_kinematics(m,d)
                mj.mj_collision(m,d)
                worst=max([0.,*[-c.dist for c in d.contact if min(c.geom)>=0 and moving[c.geom1]!=moving[c.geom2] and
                                 not any(m.geom(g).name=="floor" for g in c.geom)]])
                if worst>.0005: continue
                if nodes is not None:
                    blocked=False
                    for sample in nodes:
                        d.qpos[q]=sample
                        mj.mj_kinematics(m,d)
                        mj.mj_collision(m,d)
                        if any(min(c.geom)>=0 and c.dist<.025 and
                               ((names[c.geom1].startswith("g1_a/") and names[c.geom2].startswith("g1_b/")) or
                                (names[c.geom2].startswith("g1_a/") and names[c.geom1].startswith("g1_b/"))) for c in d.contact):
                            blocked=True
                            break
                    d.qpos[q]=seed[q]
                    if blocked: continue
                cost=radius+.012*np.linalg.norm(d.joint("g1_b/floating_base").qpos[:2]-initial[0][:2])+.00003*abs(yaw)
                if wound is not None:
                    lead=dest+R.apply(lead_offset)
                    cost=.12*cost+np.linalg.norm(lead-patch)+.3*abs(np.linalg.norm(dest-patch)-.085)
                if side_entry:
                    def radial(point):
                        vec=point-ring_center
                        return np.linalg.norm(vec-arm_frame[:,2]*(vec@arm_frame[:,2]))
                    # Select a start on the accessible circumference, leaving the wrist outside and the thumb/index free.
                    lead=dest+R.apply(lead_offset)
                    little=dest+R.apply(little_offset)
                    axial=abs((lead-ring_center)@arm_frame[:,2])
                    r_lead=radial(lead); r_little=radial(little)
                    cost=np.hypot(axial,r_lead-.063)+.8*max(0.,.028+r_lead-r_little)+.35*abs(radial(dest)-.105)
                if best is None or cost<best[0]: best=(cost,d.qpos.copy(),radius,yaw,worst)
    if nodes is not None: m.geom_margin[:]=original
    if best is None:
        d.qpos[:]=seed; mj.mj_forward(m,d)
        return dict(accepted=False)
    d.qpos[:]=best[1]
    for name in ("g1_b/floating_base","bandage_spool_free"): d.joint(name).qvel[:]=0.
    mj.mj_forward(m,d)
    return dict(accepted=True,radial_xy_m=float(np.linalg.norm(d.body("bandage_spool").xpos[:2]-arm[:2])),yaw_deg=float(best[3]),overlap_mm=1000*best[4])


def free_lead(points,rows,down=None,level_up=None):
    """Unroll outer rows along their tangent, preserving segment lengths and strip width."""
    if not rows: return points
    pairs=points.reshape(-1,2,3).copy()
    centers=pairs.mean(axis=1)
    start=len(pairs)-rows-1
    tangent=centers[start]-centers[start-1]
    tangent/=np.linalg.norm(tangent)
    lengths=np.linalg.norm(np.diff(centers[start:],axis=0),axis=1)
    targets=centers[start]+np.cumsum(lengths)[:,None]*tangent
    if level_up is not None:
        across=pairs[start,1]-pairs[start,0]
        direction=np.cross(across,level_up)
        # With a nearly vertical width axis the stock tangent is already nearly level.
        # A tiny change in wrist tilt must not turn a 12 cm free lead through a large angle.
        inclination=np.linalg.norm(direction)/(np.linalg.norm(across)*np.linalg.norm(level_up))
        if inclination>.04:
            direction/=np.linalg.norm(direction)
            if direction@tangent<0: direction=-direction
            blend=np.clip((inclination-.04)/.18,0.,1.)
            down=(1.-blend)*tangent+blend*direction
        else: down=tangent
    if down is not None:
        width=pairs[start,1]-pairs[start,0]
        width/=np.linalg.norm(width)
        lateral=np.cross(width,tangent)
        angle=np.arctan2(lateral@down,tangent@down)
        bend=np.minimum(1.,np.arange(1,rows+1)/6.)*angle
        directions=np.cos(bend)[:,None]*tangent+np.sin(bend)[:,None]*lateral
        targets=centers[start]+np.cumsum(lengths[:,None]*directions,axis=0)
    pairs[start+1:]+= (targets-centers[start+1:])[:,None,:]
    return pairs.reshape(-1,3)


def park_receiving_arm(model,data,offset,roll_deg=0.,shoulder_space=False):
    mj.mj_forward(model,data)
    wrist=data.body("g1_b/wuji_right/r_wrist")
    tips=[data.body("g1_b/wuji_right/r_"+digit+"_tip_sensor_frame") for digit in ("thumb","index_finger")]
    outward=(tips[0].xpos+tips[1].xpos)*.5-data.body("payout_drum").xpos
    outward[2]=0.
    target=wrist.xpos+offset*outward/max(np.linalg.norm(outward),1.e-8)
    orientation=wrist.xmat.reshape(3,3).copy()
    if roll_deg:
        center=.5*(tips[0].xpos+tips[1].xpos)
        axis=tips[1].xpos-tips[0].xpos
        turn=Rotation.from_rotvec(np.deg2rad(roll_deg)*axis/np.linalg.norm(axis))
        target=center+turn.apply(wrist.xpos-center)+(target-wrist.xpos)
        orientation=turn.as_matrix()@orientation
    joints=[j for j in range(model.njnt) if model.joint(j).name.startswith(("g1_b/right_shoulder","g1_b/right_elbow","g1_b/right_wrist"))]
    q,v=model.jnt_qposadr[joints],model.jnt_dofadr[joints]
    def overlaps():
        contacts={}
        for c in data.contact:
            if min(c.geom)<0 or c.dist>=0: continue
            if not any(model.body(model.geom_bodyid[g]).name.startswith(("g1_b/wuji_right/","g1_b/right_")) for g in c.geom): continue
            pair=tuple(sorted(c.geom))
            if pair not in contacts or c.dist<contacts[pair].dist: contacts[pair]=c
        return contacts
    def shoulder_deficit():
        witness=np.zeros(6)
        torso=model.geom("g1_b/torso_link").id
        upper=model.geom("g1_b/right_shoulder_yaw_link").id
        gap=mj.mj_geomDistance(model,data,torso,upper,.02,witness)
        return max(0.,.003-gap),gap,witness,torso,upper
    initial={pair:-c.dist for pair,c in overlaps().items()}
    for _ in range(80):
        linear=target-wrist.xpos
        angular=Rotation.from_matrix(orientation@wrist.xmat.reshape(3,3).T).as_rotvec()
        contacts=overlaps()
        jp=np.zeros((3,model.nv)); jr=np.zeros_like(jp)
        mj.mj_jacBody(model,data,jp,jr,wrist.id)
        rows=[jp[:,v],.055*jr[:,v]]
        errors=[linear,.055*angular]
        for pair,c in contacts.items():
            violation=-c.dist-initial.get(pair,0.)
            if violation<=0.: continue
            ja=np.zeros_like(jp); jb=np.zeros_like(jp)
            mj.mj_jac(model,data,ja,None,c.pos,model.geom_bodyid[c.geom1])
            mj.mj_jac(model,data,jb,None,c.pos,model.geom_bodyid[c.geom2])
            rows.append(6.*c.frame[:3]@(jb-ja)[:,v])
            errors.append(np.array([6.*(violation+.0003)]))
        if shoulder_space:
            deficit,gap,witness,torso,upper=shoulder_deficit()
            if deficit>0 and abs(gap)>1.e-9:
                ja=np.zeros_like(jp); jb=np.zeros_like(jp)
                mj.mj_jac(model,data,ja,None,witness[:3],model.geom_bodyid[torso])
                mj.mj_jac(model,data,jb,None,witness[3:],model.geom_bodyid[upper])
                axis=(witness[3:]-witness[:3])/gap
                rows.append(8.*axis@(jb-ja)[:,v]);errors.append(np.array([8.*deficit]))
        if len(rows)==2 and np.linalg.norm(linear)<.0003 and np.linalg.norm(angular)<.01: break
        jac=np.vstack(rows)
        step=np.linalg.solve(jac.T@jac+.00002*np.eye(len(q)),jac.T@np.concatenate(errors))
        step*=min(1.,.05/max(np.max(np.abs(step)),1.e-8))
        def cost():
            translation=target-wrist.xpos
            rotation=Rotation.from_matrix(orientation@wrist.xmat.reshape(3,3).T).as_rotvec()
            penetration=sum(max(0.,-c.dist-initial.get(pair,0.)+.00005)**2 for pair,c in overlaps().items())
            return translation@translation+.055**2*(rotation@rotation)+36.*penetration+(64.*shoulder_deficit()[0]**2 if shoulder_space else 0.)
        q_prev=data.qpos[q].copy()
        score=cost()
        for alpha in (1.,.5,.25,.125,.0625,.03125):
            data.qpos[q]=np.clip(q_prev+alpha*step,*model.jnt_range[joints].T)
            mj.mj_forward(model,data)
            if cost()<score: break
        else:
            data.qpos[q]=q_prev
            mj.mj_forward(model,data)
            break
    excess=max([0.,*[-c.dist-initial.get(pair,0.) for pair,c in overlaps().items()]])
    pos_error=np.linalg.norm(target-wrist.xpos)
    rot_error=Rotation.from_matrix(orientation@wrist.xmat.reshape(3,3).T).magnitude()
    return dict(accepted=bool(pos_error<.001 and rot_error<.01 and excess<1.e-6 and (not shoulder_space or shoulder_deficit()[1]>.001)),
                shoulder_gap_mm=1000*shoulder_deficit()[1] if shoulder_space else None,
                wrist_error_mm=1000*pos_error,orientation_error_rad=rot_error,extra_penetration_mm=1000*excess)


def stage_receiver(m,d,register=False,presentation_m=.14,lead_rows=0,pregrasp=False,neutral=False,balance=False,hanging=False,tab_edges=False,height=0.,spread=False,tuck=False,tab_offset=.010,park_carrier=False,mount_clearance=False,dress_fit=False,park_gap=0.,tripod=False,face_tab=False,folded_tab=False,staged_standoff=0.,outlet_tray=False):
    """Fit a conditional two-arm pickup posture around the manufactured free lead."""
    mj.mj_forward(m,d)
    q0=d.qpos.copy()
    original_com=d.subtree_com[m.body("g1_b/pelvis").id].copy()
    feet=[d.body("g1_b/"+side+"_ankle_roll_link") for side in ("left","right")]
    foot_pos=[foot.xpos.copy() for foot in feet]
    foot_rot=[foot.xmat.reshape(3,3).copy() for foot in feet]
    left=d.body("g1_b/wuji_left/l_wrist")
    left_p,left_rot=left.xpos.copy(),left.xmat.reshape(3,3).copy()
    tips=[d.body("g1_b/wuji_right/r_"+digit+"_tip_sensor_frame") for digit in ("thumb","index_finger")]
    joints=[j for j in range(m.njnt) if m.joint(j).name.startswith(("g1_b/waist_","g1_b/right_shoulder","g1_b/right_elbow","g1_b/right_wrist","g1_b/left_shoulder","g1_b/left_elbow","g1_b/left_wrist","g1_b/wuji_right/r_thumb_","g1_b/wuji_right/r_index_finger_"))]
    joints.extend(j for j in range(m.njnt) if j not in joints and m.joint(j).name.startswith("g1_b/wuji_right/"))
    if neutral:
        presentation_m=0.
        joints=[j for j in joints if m.joint(j).name.startswith(("g1_b/right_","g1_b/wuji_right/"))]
    q=m.jnt_qposadr[joints]
    v=m.jnt_dofadr[joints]
    lo,hi=m.jnt_range[joints].T
    margin=np.minimum(.045,.15*(hi-lo))
    lo=lo+margin
    hi=hi-margin
    spool=d.body("payout_drum")
    strip=build(world_frame=False,drum_turns=3 if dress_fit else 2).find(".//flexcomp")
    points=np.fromstring(strip.get("point"),sep=" ").reshape(-1,3)
    best=None
    def obstructs(c):
        if min(c.geom)<0: return False
        names=[m.body(m.geom_bodyid[g]).name for g in c.geom]
        if not any(n.startswith("g1_b/") for n in names): return False
        if any(m.geom(g).name=="floor" for g in c.geom): return False
        if any(n.startswith("g1_b/wuji_left/") for n in names) and any(n in ("bandage_spool","payout_drum") for n in names): return False
        return True
    mount_pairs=set()
    if mount_clearance:
        bodies=[m.body(m.geom_bodyid[g]).name for g in range(m.ngeom)]
        mounts=[g for g,n in enumerate(bodies) if m.geom_contype[g] and n=="g1_b/wuji_right/r_mount"]
        digits=[g for g,n in enumerate(bodies) if m.geom_contype[g] and n.startswith(("g1_b/wuji_left/l_pinky","g1_b/wuji_left/l_ring_finger"))]
        mount_pairs={tuple(sorted((a,b))) for a in mounts for b in digits}
    presentation=presentation_m*(.5*(tips[0].xpos+tips[1].xpos)-spool.xpos)/max(1.e-6,np.linalg.norm(.5*(tips[0].xpos+tips[1].xpos)-spool.xpos))
    presentation[2]+=height
    for angle in np.linspace(-np.pi,np.pi,8,endpoint=False):
        d.qpos[:]=q0
        d.joint("bandage_spool_free").qpos[:3]+=presentation
        d.joint("payout_axle").qpos[0]=angle
        mj.mj_forward(m,d)
        basis=spool.xmat.reshape(3,3)
        material=free_lead(points,lead_rows,-basis[2] if hanging else None,basis[2] if outlet_tray else None).reshape(-1,2,3)
        local=material[-2].mean(axis=0)
        mid=spool.xpos+basis@local
        normal=basis[:,0].copy()
        if tab_edges:
            end=material[-1].mean(axis=0)
            tangent=end-local
            mid=spool.xpos+basis@(end+tab_offset*tangent/np.linalg.norm(tangent))
            width=material[-1,1]-material[-1,0]
            if folded_tab:
                along=tangent/np.linalg.norm(tangent)
                up=np.cross(along,width);up/=np.linalg.norm(up)
                mid=spool.xpos+basis@(end+(tab_offset-.009)*along+.009*up)
                normal=basis@(-along if face_tab else width/np.linalg.norm(width))
            elif face_tab:
                face=np.cross(tangent,width)
                normal=basis@(face/np.linalg.norm(face))
            else:
                normal=basis@(width/np.linalg.norm(width))
        if (tips[0].xpos-tips[1].xpos)@normal<0: normal=-normal
        if staged_standoff:
            outward=mid-spool.xpos
            outward[2]=0.
            mid+=staged_standoff*outward/max(1.e-8,np.linalg.norm(outward))
        if pregrasp and not spread: mid=mid+np.array([0.,0.,park_gap or (.008 if tab_edges else .035)])
        aperture=.018 if pregrasp and not spread else (.012 if tab_edges else .006)
        goals=[mid+aperture*normal,mid-aperture*normal]
        def residual(x):
            d.qpos[q]=x
            mj.mj_kinematics(m,d)
            return np.r_[tips[0].xpos-goals[0],tips[1].xpos-goals[1],3*(left.xpos-left_p-presentation),
                         .3*Rotation.from_matrix(left.xmat.reshape(3,3)@left_rot.T).as_rotvec(),.002*(x-q0[q])]
        def jacobian(x):
            d.qpos[q]=x
            mj.mj_kinematics(m,d); mj.mj_comPos(m,d)
            rows=[]
            for body in [*tips,left]:
                jp=np.zeros((3,m.nv)); jr=np.zeros_like(jp)
                mj.mj_jacBody(m,d,jp,jr,body.id)
                rows.append(jp[:,v]*(3 if body.id==left.id else 1))
            return np.vstack((*rows,.3*jr[:,v],.002*np.eye(len(q))))
        fit=least_squares(residual,np.clip(q0[q],lo,hi),jac=jacobian,bounds=(lo,hi),max_nfev=100)
        pairs=set()
        for _ in range(4):
            residual(fit.x)
            mj.mj_forward(m,d)
            active={tuple(sorted(map(int,c.geom))) for c in d.contact if c.dist<.0005 and obstructs(c)}
            active.update((a,b) for a,b in mount_pairs if mj.mj_geomDistance(m,d,a,b,.016,None)<.015)
            if not active: break
            pairs.update(active)
            ordered=sorted(pairs)
            def clearance(x,derivative=False):
                base=jacobian(x) if derivative else residual(x)
                rows=[]
                for a,b in ordered:
                    pts=np.zeros(6)
                    margin=.015 if (a,b) in mount_pairs else .0006
                    gap=mj.mj_geomDistance(m,d,a,b,margin+.005,pts)
                    if not derivative:
                        rows.append(4*max(0.,margin-gap))
                    elif gap>=margin or abs(gap)<1.e-9:
                        rows.append(np.zeros(len(q)))
                    else:
                        ja=np.zeros((3,m.nv)); jb=np.zeros_like(ja)
                        mj.mj_jac(m,d,ja,None,pts[:3],m.geom_bodyid[a])
                        mj.mj_jac(m,d,jb,None,pts[3:],m.geom_bodyid[b])
                        rows.append(-4*((pts[3:]-pts[:3])/gap)@(jb-ja)[:,v])
                return np.vstack((base,rows)) if derivative else np.r_[base,rows]
            fit=least_squares(clearance,fit.x,jac=lambda x:clearance(x,True),bounds=(lo,hi),max_nfev=55)
        err=residual(fit.x)
        mj.mj_forward(m,d)
        overlaps=[-c.dist for c in d.contact if obstructs(c)]
        overlap=max([0.,*overlaps])
        deficit=max((.015-mj.mj_geomDistance(m,d,a,b,.015,None) for a,b in mount_pairs),default=0.)
        score=np.linalg.norm(err[:12])+6*overlap+4*deficit
        if best is None or score<best[0]: best=(score,d.qpos.copy(),overlap,max(np.linalg.norm(err[:3]),np.linalg.norm(err[3:6])),np.linalg.norm(err[6:9])/3)
    _,posture,overlap,error,carrier_error=best
    # This checks only a staging pose. The fingers close the remaining distance
    # in the dynamics run, where loads on both terminal cloth edges are audited.
    if overlap>.001 or error>.035 or carrier_error>.002:
        d.qpos[:]=q0
        mj.mj_forward(m,d)
        return dict(accepted=False,overlap_mm=1000*overlap,tip_error_mm=1000*error,carrier_error_mm=1000*carrier_error)
    d.qpos[:]=posture
    d.qvel[v]=0.
    mj.mj_forward(m,d)
    if register:
        true_rotation=left.xmat.reshape(3,3)@left_rot.T
        joint=d.joint("bandage_spool_free")
        joint.qpos[:3]=left.xpos+true_rotation@(joint.qpos[:3]-presentation-left_p)
        joint.qpos[3:]=np.roll((Rotation.from_matrix(true_rotation)*Rotation.from_quat(np.roll(joint.qpos[3:],-1))).as_quat(),1)
        mj.mj_forward(m,d)
        overlap=max([0.,*[-c.dist for c in d.contact if obstructs(c)]])
        if overlap>.001: return dict(accepted=False,overlap_mm=1000*overlap,tip_error_mm=1000*error)
    if balance:
        # Change the initial stance, retaining the loaded arm and receiver geometry.
        for name in ("g1_b/floating_base","bandage_spool_free"): d.joint(name).qpos[2]-=.022
        leg=[j for j in range(m.njnt) if m.joint(j).name.startswith("g1_b/") and any(s in m.joint(j).name for s in ("_ankle_","_knee_","_hip_"))]
        lq=m.jnt_qposadr[leg]; lv=m.jnt_dofadr[leg]
        for side in ("left","right"):
            for axis,bend in (("knee",.35),("hip_pitch",-.175),("ankle_pitch",-.175)):
                d.joint(f"g1_b/{side}_{axis}_joint").qpos[0]+=bend
        for _ in range(45):
            mj.mj_forward(m,d)
            shift=d.subtree_com[m.body("g1_b/pelvis").id]-original_com
            shift[2]=0.
            errors=[]; rows=[]
            for foot,point,frame in zip(feet,foot_pos,foot_rot):
                jp=np.zeros((3,m.nv));jr=np.zeros_like(jp)
                mj.mj_jacBody(m,d,jp,jr,foot.id)
                errors.extend((point+shift-foot.xpos,.16*Rotation.from_matrix(frame@foot.xmat.reshape(3,3).T).as_rotvec()))
                rows.extend((jp[:,lv],.16*jr[:,lv]))
            J=np.vstack(rows);err=np.concatenate(errors)
            if np.max(np.abs(err))<.0002: break
            delta=J.T@np.linalg.solve(J@J.T+.00003*np.eye(len(err)),err)
            d.qpos[lq]=np.clip(d.qpos[lq]+np.clip(delta,-.06,.06),*m.jnt_range[leg].T)
        if np.max(np.abs(err))>.001:
            return dict(accepted=False,reason="stance IK",foot_residual=float(np.max(np.abs(err))))
        d.qvel[lv]=0.
        mj.mj_forward(m,d)
    if spread:
        start=np.array([tip.xpos.copy() for tip in tips])
        closed=d.qpos.copy()
        line=start[1]-start[0];line/=max(1e-8,np.linalg.norm(line))
        for index,(tip,digit) in enumerate(zip(tips,("thumb","index_finger"))):
            joints=[j for j in range(m.njnt) if m.joint(j).name.startswith("g1_b/wuji_right/r_"+digit+"_")]
            qq=m.jnt_qposadr[joints];vv=m.jnt_dofadr[joints]
            goal=start[index]+(2*index-1)*.012*line+np.array([0.,0.,.006])
            for _ in range(30):
                mj.mj_forward(m,d)
                delta=goal-tip.xpos
                if np.linalg.norm(delta)<.0005: break
                jac=np.zeros((3,m.nv));mj.mj_jacBody(m,d,jac,None,tip.id)
                J=jac[:,vv]
                step=J.T@np.linalg.solve(J@J.T+1e-5*np.eye(3),delta)
                d.qpos[qq]=np.clip(d.qpos[qq]+np.clip(step,-.08,.08),*m.jnt_range[joints].T)
            d.qvel[vv]=0.
        mj.mj_forward(m,d)
        overlap=max([0.,*[-c.dist for c in d.contact if obstructs(c)]])
        if overlap>.001:
            opened=d.qpos.copy()
            for fraction in (.85,.70,.55,.40):
                d.qpos[:]=closed+fraction*(opened-closed)
                mj.mj_forward(m,d)
                overlap=max([0.,*[-c.dist for c in d.contact if obstructs(c)]])
                aperture_gain=np.linalg.norm(tips[1].xpos-tips[0].xpos)-np.linalg.norm(start[1]-start[0])
                if overlap<=.001 and aperture_gain>=.006: break
            else: return dict(accepted=False,reason="open finger collision or insufficient aperture",overlap_mm=1000*overlap)
    tuck_fraction=0.
    if tuck:
        fingers=[j for j in range(m.njnt) if m.joint(j).name.startswith(
            ("g1_b/wuji_right/r_middle_finger_","g1_b/wuji_right/r_ring_finger_","g1_b/wuji_right/r_pinky_"))]
        addresses=m.jnt_qposadr[fingers]
        start=d.qpos[addresses].copy()
        target=np.array([.70 if m.joint(j).name.endswith("mcp_flex") else
                         .95 if m.joint(j).name.endswith("_pip") else
                         .60 if m.joint(j).name.endswith("_dip") else 0. for j in fingers])
        for fraction in np.linspace(.05,1.,20):
            d.qpos[addresses]=start+fraction*(target-start)
            mj.mj_forward(m,d)
            if any(c.dist<-.00025 and obstructs(c) for c in d.contact): break
            tuck_fraction=float(fraction)
        d.qpos[addresses]=start+tuck_fraction*(target-start)
        d.qvel[m.jnt_dofadr[fingers]]=0.
        mj.mj_forward(m,d)
    parked_clearance={}
    if park_carrier:
        names=[m.body(m.geom_bodyid[g]).name for g in range(m.ngeom)]
        partners=[g for g,n in enumerate(names) if m.geom_contype[g] and n.startswith("g1_b/wuji_right/")]
        for digit in ("pinky","ring_finger"):
            prefix="g1_b/wuji_left/l_"+digit+"_"
            joints=[j for j in range(m.njnt) if m.joint(j).name.startswith(prefix)]
            own=[g for g,n in enumerate(names) if m.geom_contype[g] and n.startswith(prefix)]
            q=m.jnt_qposadr[joints]; original=d.qpos[q].copy()
            good=None
            for curl in (0.,.35,.70,1.05):
                for spread_angle in (0.,-.35,.35):
                    target=original.copy() if curl==0 and spread_angle==0 else np.array([
                        spread_angle if m.joint(j).name.endswith("abd") else
                        1.3*curl if m.joint(j).name.endswith("pip") else curl for j in joints])
                    d.qpos[q]=np.clip(target,*m.jnt_range[joints].T)
                    mj.mj_forward(m,d)
                    if any(c.dist<-.0003 and any(g in own for g in c.geom) for c in d.contact): continue
                    gap=.06
                    for g in own:
                        for h in partners:
                            if np.linalg.norm(d.geom_xpos[g]-d.geom_xpos[h])>m.geom_rbound[g]+m.geom_rbound[h]+gap: continue
                            gap=min(gap,mj.mj_geomDistance(m,d,g,h,gap,None))
                            if gap<=0: break
                        if gap<=0: break
                    score=gap-.001*np.linalg.norm(d.qpos[q]-original)
                    if good is None or score>good[0]: good=(score,d.qpos[q].copy(),gap)
            d.qpos[q]=good[1] if good is not None else original
            d.qvel[m.jnt_dofadr[joints]]=0.
            parked_clearance[digit]=1000*good[2] if good is not None else None
            mj.mj_forward(m,d)
    middle_contact=None
    if tripod:
        handle=m.geom("bandage_handle_prototype").id
        middle=d.body("g1_b/wuji_left/l_middle_finger_tip_sensor_frame")
        jids=[j for j in range(m.njnt) if m.joint(j).name.startswith("g1_b/wuji_left/l_middle_finger_")]
        addr=m.jnt_qposadr[jids]; neutral=d.qpos[addr].copy()
        group=[g for g in range(m.ngeom) if m.geom_contype[g] and m.body(m.geom_bodyid[g]).name.startswith("g1_b/wuji_left/l_middle_finger_")]
        contact_geoms=[g for g in group if m.geom_bodyid[g]==middle.id or m.body(m.geom_bodyid[g]).name.endswith("distal")]
        basis=d.geom_xmat[handle].reshape(3,3).copy()
        center=d.geom_xpos[handle].copy()
        winner=None
        for z in (-.034,-.028,-.021):
            for y in (-.008,.003,.012):
                target=np.array([-.015,y,z])
                def place(x):
                    d.qpos[addr]=x
                    mj.mj_kinematics(m,d)
                    return np.r_[basis.T@(middle.xpos-center)-target,.0004*(x-neutral)]
                fit=least_squares(place,np.clip(neutral,*m.jnt_range[jids].T),bounds=m.jnt_range[jids].T)
                # Select the closest posture that can be approached without crossing the handle or another digit.
                for blend in np.linspace(0.,1.,26):
                    d.qpos[addr]=neutral+blend*(fit.x-neutral)
                    mj.mj_forward(m,d)
                    if any(c.dist<-.0001 and any(g in group for g in c.geom) for c in d.contact): break
                    gap=min(mj.mj_geomDistance(m,d,g,handle,.10,None) for g in contact_geoms)
                    score=gap+.15*np.linalg.norm(middle.xpos-center-basis@target)
                    if winner is None or score<winner[0]:
                        winner=(score,d.qpos[addr].copy(),gap,(basis.T@(middle.xpos-center)).copy())
        if winner is None or winner[2]>.012:
            return dict(accepted=False,reason="third carrier digit cannot approach the spindle without collision",gap_m=winner[2] if winner else None)
        d.qpos[addr]=winner[1];d.qvel[m.jnt_dofadr[jids]]=0.;mj.mj_forward(m,d)
        middle_contact=dict(gap_m=winner[2],tip_local=winner[3].tolist())
    return dict(accepted=True,overlap_mm=1000*overlap,tip_error_mm=1000*error,tuck_fraction=tuck_fraction,
                parked_carrier_to_receiver_mm=parked_clearance,third_contact=middle_contact)


class LoadedDeliveryPlant:
    def __init__(self, scene, rigid, state,lead_rows=0,pull_tab=False,physical_snap=False,presentation_tray=False,catch_tray=False,hanging=False,feed_guide=False,tab_offset=.010,precut=False,fit_strip=False,dress_fit=False,pickup_rest=False,guide_channel=False,inner_clip=False,edge_tray=False,narrow_guide=False,folded_tab=False,guide_cutback_mm=0.,slotted_tray=False,guide_row=8,rolled_edge=False,landing_shelf=False,fixed_upstream=0,thin_jaw=False,outlet_tray=False,catch_pocket=False,overhang_mm=0.,open_side=False,tab_detent=False,rear_span_mm=0.,rail_setback_mm=0.,fixed_relief_mm=0.,tray_depth_mm=0.,thumb_notch=False,backing_cradle=False,parking_eyelet=False,pull_lip=False,guided_pin=False,bearing_pin=False,outboard_eyelet=False,swivel_eyelet=False,tab_saddle=False,relieved_seat=False,clear_mount=False,axial_mount=False):
        root=copy.deepcopy(scene)
        spool=root.find(".//body[@name='bandage_spool']")
        center=state.body("bandage_spool").xpos
        rotation=state.body("payout_drum").xmat.reshape(3,3)
        spool.set("pos"," ".join(map(str,center)))
        spool.set("quat"," ".join(map(str,state.body("bandage_spool").xquat)))
        # Compile the two inner-edge connections at the staged axle angle.
        # The plant and controller retain the same physical joint coordinate.
        drum=spool.find("body[@name='payout_drum']")
        relative=state.body("bandage_spool").xmat.reshape(3,3).T@rotation
        quat=np.empty(4)
        mj.mju_mat2Quat(quat,relative.ravel())
        drum.set("quat"," ".join(map(str,quat)))
        drum.find("joint[@name='payout_axle']").set("ref",str(float(state.joint("payout_axle").qpos[0])))
        original=build(world_frame=False,drum_turns=3 if dress_fit else 2)
        strip=original.find(".//flexcomp")
        points=free_lead(np.fromstring(strip.get("point"),sep=" ").reshape(-1,3),lead_rows,-rotation[2] if hanging else None,rotation[2] if outlet_tray else None)
        self.precut=precut
        centerline=points.reshape(-1,2,3)[::-1].mean(axis=1)
        lengths=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(centerline,axis=0),axis=1))]
        radius=float(rigid.geom("manikin_forearm").size[0])
        self.skin_circumference=2*np.pi*radius
        self.target_strip_length=2*np.pi*(radius+float(strip.get("radius")))+.003
        self.dress_fit=dress_fit
        self.wound_local=None
        if dress_fit:
            pad_size=rigid.geom("dressing_pad_contact").size
            band_radius=float(strip.get("radius"))
            phase=2*np.pi*np.arange(720)/720
            skin=(radius+band_radius)*np.column_stack((np.cos(phase),np.sin(phase)))
            width=min(pad_size[:2])
            top=radius+2*pad_size[2]+band_radius
            self.target_strip_length=float(ConvexHull(np.vstack((skin,[-width,top],[width,top]))).area)
        self.snap_row=int(np.argmin(abs(lengths[:-4]-self.target_strip_length))) if fit_strip or dress_fit else 85
        self.snap_length=float(lengths[self.snap_row])
        if precut:
            full_rows=len(points)//2
            rows=self.snap_row+5
            points=points[-2*rows:]
            strip.set("mass",str(float(strip.get("mass"))*(rows-1)/(full_rows-1)))
            strip.set("element"," ".join(str(v) for i in range(rows-1) for v in (2*i,2*i+1,2*i+2,2*i+1,2*i+3,2*i+2)))
        self.inner_clip=inner_clip
        self.inner_clip_n=0.
        self.peak_inner_clip_n=0.
        if inner_clip:
            # Removable friction grip on the rotating hub. Neither fabric edge is pinned.
            ends=points.reshape(-1,2,3)
            point=ends[1].mean(axis=0)
            across=ends[1,1]-ends[1,0]
            across/=np.linalg.norm(across)
            tangent=ends[2].mean(axis=0)-ends[0].mean(axis=0)
            normal=np.cross(across,tangent)
            normal/=np.linalg.norm(normal)
            fmt=lambda x:" ".join(map(str,x))
            radius=.00035
            for sign in (-1,1):
                jaw=ET.SubElement(drum,"body",name=f"inner_clip_{sign}",
                                  pos=fmt(point+sign*(float(strip.get("radius"))+radius+.0001)*normal))
                if sign==1:
                    ET.SubElement(jaw,"joint",name="inner_clip_slide",type="slide",axis=fmt(normal),
                                  stiffness="240",springref="-.002",damping=".15",limited="true",range="-.0008 .003")
                ET.SubElement(jaw,"geom",name=f"inner_clip_pad_{sign}",type="capsule",size=str(radius),
                              fromto=fmt(np.r_[-.007*across,.007*across]),mass=".0006",friction=".85 .001 .0001")
        strip.set("point"," ".join(map(str,(points@rotation.T+center).ravel())))
        strip.remove(strip.find("pin"))
        root.find("worldbody").append(strip)
        self.pickup_rest=pickup_rest
        self.rest_force=0.
        self.spool_support_n=0.
        self.spool_material_n=0.
        self.cloth_fixture_n=0.
        self.peak_rest_force=0.
        self.middle_force=0.
        self.peak_middle_force=0.
        self.rest_after_handoff=0.
        if pickup_rest:
            core=state.geom("bandage_core")
            up=core.xmat.reshape(3,3)[:,2].copy()
            if up[2]<0: up=-up
            seat=core.xpos-up*(rigid.geom("bandage_core").size[1]+.0032)
            quat=np.zeros(4)
            mj.mju_quatZ2Vec(quat,up)
            fmt=lambda a:" ".join(map(str,a))
            world=root.find("worldbody")
            ET.SubElement(world,"geom",name="bedside_spindle_rest",type="cylinder",size=".013 .003",
                          pos=fmt(seat),quat=fmt(quat),friction=".7 .002 .0001")
            post=seat-.004*up
            ET.SubElement(world,"geom",name="bedside_spindle_post",type="capsule",size=".005",
                          fromto=fmt(np.r_[post[:2],.035,post]),friction=".7 .002 .0001")
        if feed_guide:
            # Passive spring and opposed rounded lips leave the sewn terminal tab exposed.
            pairs=points.reshape(-1,2,3)
            if outlet_tray:
                guide_row=lead_rows+1
                if guide_row+1>len(pairs): raise ValueError("The staged lead must leave a wound section on the drum")
            loc=pairs[-guide_row].mean(axis=0)
            width=pairs[-guide_row,1]-pairs[-guide_row,0];width/=np.linalg.norm(width)
            tangent=pairs[1-guide_row].mean(axis=0)-pairs[-1-guide_row].mean(axis=0)
            normal=np.cross(width,tangent);normal/=np.linalg.norm(normal)
            frame=state.body("bandage_spool").xmat.reshape(3,3).T@rotation
            loc,width,normal=frame@loc,frame@width,frame@normal
            radius=.0025
            half_gap=float(strip.get("radius",".001"))+.00015
            half_width=.004 if narrow_guide else .010
            number=lambda v:" ".join(map(str,v))
            for sign in (-1,1):
                jaw_radius=.001 if thin_jaw and sign==-1 else radius
                pos=loc+sign*(half_gap+jaw_radius)*normal
                jaw_width=width
                if sign==-1 and fixed_upstream:
                    station=guide_row+fixed_upstream
                    fixed_center=pairs[-station].mean(axis=0)
                    fixed_axis=pairs[-station,1]-pairs[-station,0]
                    fixed_tangent=pairs[1-station].mean(axis=0)-pairs[-1-station].mean(axis=0)
                    fixed_normal=np.cross(fixed_axis,fixed_tangent)
                    pos=frame@(fixed_center-(half_gap+jaw_radius)*fixed_normal/np.linalg.norm(fixed_normal))
                    jaw_width=frame@(fixed_axis/np.linalg.norm(fixed_axis))
                jaw=ET.SubElement(spool,"body",name="lead_guide_"+("spring" if sign==1 else "fixed"),pos=number(pos))
                if sign==1:
                    ET.SubElement(jaw,"joint",name="lead_guide_slide",type="slide",axis=number(normal),
                                  stiffness="70",springref="-.002",damping=".08",range="-.0007 .006",limited="true")
                cutback=.001*(guide_cutback_mm+(fixed_relief_mm if sign==-1 else 0.))
                if cutback>=2*half_width: raise ValueError("Guide relief exceeds the lip span")
                ET.SubElement(jaw,"geom",name=f"lead_guide_lip_{sign}",type="capsule",size=str(jaw_radius),
                              fromto=number(np.r_[-half_width*jaw_width,(half_width-cutback)*jaw_width]),mass=str(.0015*(2*half_width-cutback)/.020*(jaw_radius/radius)**2),friction=".6 .001 .0001")
                if guide_channel:
                    # Both stations sit on the same spring jaw so the exposed end remains withdrawable.
                    tip=frame@(pairs[-3].mean(axis=0)-pairs[-guide_row].mean(axis=0))
                    ET.SubElement(jaw,"geom",name=f"lead_guide_outlet_{sign}",type="capsule",size=str(jaw_radius),
                                  fromto=number(np.r_[tip-half_width*width,tip+half_width*width]),mass=str(.0015*half_width/.010),friction=".6 .001 .0001")
        if presentation_tray or catch_tray:
            edge=points[-2:].mean(axis=0)@rotation.T+center
            direction=edge-center
            direction[2]=0.
            direction/=max(1e-8,np.linalg.norm(direction))
            tray_center=edge+.037*direction-np.array([0.,0.,.025])
            if catch_tray: tray_center=center+.018*direction-np.array([0.,0.,.075])
            tray_size=".095 .070 .002" if catch_tray else ".045 .033 .002"
            if edge_tray:
                # Leave the end beyond the tray lip and space beside its 12 mm wide support.
                tray_center=edge-.043*direction
                tray_center[2]=min(edge[2]-.012,center[2]-.043)
                tray_size=".031 .006 .002"
            if landing_shelf:
                # Stage the accessible free end on a shelf outside the roll silhouette.
                table_axis=edge-center
                table_axis[2]=0.
                table_axis/=max(1e-8,np.linalg.norm(table_axis))
                tray_center=edge+.029*table_axis
                tray_center[2]=edge[2]-.012
                tray_size=".030 .028 .002"
            if outlet_tray:
                # Keep the jaws at the roll exit; present the leading edge over a separate narrow ledge.
                heading=(points[-2:].mean(axis=0)-points[-4:-2].mean(axis=0))@rotation.T
                heading[2]=0.
                direction=heading/max(1.e-8,np.linalg.norm(heading))
                tray_center=edge-.021*direction
                tip_section=points[-8:]@rotation.T+center
                tray_center[2]=np.min(tip_section[:,2])-float(strip.get("radius"))-.003
                tray_size=".016 .005 .002"
            tray_yaw=float(np.arctan2(direction[1],direction[0]))
            surfaces=[("bedside_lead_shelf",tray_center,tray_size)]
            if slotted_tray:
                # Keep the landing surface on either side of an open 14 mm finger slot.
                lateral=np.array([-direction[1],direction[0],0.])
                half_width=.070
                slot=.007
                rail_half=(half_width-slot)/2
                surfaces=[("bedside_lead_shelf"+suffix,tray_center+side*(slot+rail_half)*lateral,
                           f".095 {rail_half} .002") for suffix,side in (("",-1),("_far",1))]
            if catch_pocket:
                side_axis=np.array([-direction[1],direction[0],0.])
                # A rear shelf supports the web while two side rails support the tab across an open finger slot.
                plane=edge.copy()-.001*overhang_mm*direction
                plane[2]=tray_center[2]
                surfaces=[("bedside_lead_shelf_rear",plane-.053*direction,".037 .040 .002")]
                if rear_span_mm:
                    half=.0005*rear_span_mm
                    surfaces=[("bedside_lead_shelf_rear",plane-(.016+half)*direction,f"{half} .040 .002")]
                if open_side:
                    # Fabricate the support on the side away from the proximal fingers. Leave the approach side open.
                    knuckles=np.mean([state.body("g1_b/wuji_right/r_"+name+"_proximal").xpos for name in ("middle_finger","index_finger")],axis=0)
                    safe_sign=-1 if (knuckles-plane)@side_axis>=0 else 1
                    surfaces=[("bedside_lead_shelf_rear",plane-.054*direction+safe_sign*.010*side_axis,".036 .026 .002"),
                              ("bedside_lead_shelf_rail",plane-.004*direction+safe_sign*.0185*side_axis,".022 .020 .002")]
                else:
                    for sign in (-1,1):
                        trim=.001*rail_setback_mm if sign==-1 else 0.
                        surfaces.append((f"bedside_lead_shelf_rail_{sign}",plane+(.004-trim/2)*direction+sign*.0225*side_axis,f"{.020-trim/2} .0175 .002"))
            if backing_cradle:
                # Open-top seat below the backing root. Side and rear lips prevent the
                # unsupported terminal sliding off before both fingers reach its distal pad.
                side_axis=np.array([-direction[1],direction[0],0.])
                root_points=points[-4:]@rotation.T+center
                saddle=root_points.mean(axis=0)
                saddle[2]=root_points[:,2].min()-float(strip.get("radius"))-.003
                surfaces.append(("bedside_lead_shelf_cradle_floor",saddle.copy(),".010 .016 .002"))
                for sign in (-1,1):
                    rim=saddle+sign*.017*side_axis+np.array([0.,0.,.004])
                    surfaces.append((f"bedside_lead_shelf_cradle_side_{sign}",rim,".010 .001 .006"))
                rear=saddle-.011*direction+np.array([0.,0.,.003])
                surfaces.append(("bedside_lead_shelf_cradle_back",rear,".001 .016 .005"))
            if thumb_notch:
                if len(surfaces)!=1 or tray_size!=".095 .070 .002":
                    raise ValueError("The measured thumb notch applies to the broad catch tray")
                lateral=np.array([-direction[1],direction[0],0.])
                # Preserve the load-bearing face outside the measured thumb sweep.
                # In tray coordinates the open cut spans x=-64..-18 mm and y=-70..-44 mm.
                surfaces=[]
                for label,x0,x1,y0 in (("rear",-.095,-.064,-.070),("notched",-.064,-.018,-.044),("front",-.018,.095,-.070)):
                    position=tray_center+.5*(x0+x1)*direction+.5*(y0+.070)*lateral
                    extent=f"{.5*(x1-x0)} {.5*(.070-y0)} .002"
                    surfaces.append((f"bedside_lead_shelf_{label}",position,extent))
            for name,position,extent in surfaces:
                tray_contact={}
                if tray_depth_mm:
                    # Preserve the working top height. Supply sufficient thickness for a folded
                    # web and use the tray's contact compliance at the material interface.
                    half=np.fromstring(extent,sep=" ")
                    added=.0005*tray_depth_mm-half[2]
                    position=position-np.array([0.,0.,added])
                    half[2]+=added
                    extent=" ".join(map(str,half))
                    tray_contact=dict(priority="1",solref=".003 1",solimp=".98 .999 .0005")
                ET.SubElement(root.find("worldbody"),"geom",name=name,type="box",**tray_contact,
                              size=extent,pos=" ".join(map(str,position)),
                              quat=f"{np.cos(tray_yaw/2)} 0 0 {np.sin(tray_yaw/2)}",
                              friction=".7 .005 .0001",rgba=".5 .55 .58 1")
        self.physical_snap=physical_snap
        if physical_snap:
            from check_snap_coupon import attach_snap_to_strip
            vertices=points@rotation.T+center
            attach_snap_to_strip(root,vertices,self.snap_row,vertices[-2:].mean(axis=0)-center)
        eq=root.find("equality")
        for side in range(0 if precut else 2):
            ET.SubElement(eq,"connect",body1=f"joint_bandage_strip_{side}",body2="payout_drum",
                          anchor="0 0 0",solref=".003 1",solimp=".99 .999 .0001")
        if pull_tab:
            world_points=points@rotation.T+center
            edge=world_points[-2:].mean(axis=0)
            x=edge-world_points[-4:-2].mean(axis=0); x/=np.linalg.norm(x)
            y=world_points[-1]-world_points[-2]; y/=np.linalg.norm(y)
            z=np.cross(x,y); z/=np.linalg.norm(z)
            orient=np.column_stack((x,np.cross(z,x),z))
            quat=np.empty(4); mj.mju_mat2Quat(quat,orient.ravel())
            if tab_detent:
                # Two passive, rounded cheeks grasp the backing near its root. The wider distal pad is unobstructed.
                station=edge+x*(tab_offset-.009)*.35-y*.004
                if tab_detent=="web":
                    station=world_points[-4:-2].mean(axis=0)-y*.004
                for sign in (-1,1):
                    cheek=ET.SubElement(root.find("worldbody"),"body",name=f"bedside_backing_jaw_{sign}",
                                        pos=" ".join(map(str,station+sign*.00275*z)))
                    ET.SubElement(cheek,"joint",name=f"backing_slide_{sign}",type="slide",
                                  axis=" ".join(map(str,sign*z)),range="-.001 .007",
                                  limited="true",stiffness="140",springref="-.0015",damping=".06")
                    ET.SubElement(cheek,"geom",name=f"bedside_backing_pad_{sign}",type="sphere",
                                  size=".0022",mass=".0007",friction=".95 .002 .0001")
            tab=ET.SubElement(root.find("worldbody"),"body",name="free_lead_grip_tab",pos=" ".join(map(str,edge)),quat=" ".join(map(str,quat)))
            ET.SubElement(tab,"freejoint")
            if tab_offset>.010:
                length=tab_offset-.009
                ET.SubElement(tab,"geom",name="lead_tab_backing",type="box",size=f"{length/2} .008 .0007",
                              pos=f"{length/2} 0 0",mass=str(1.4e-3*.016*length*1000),friction=".6 .005 .0001")
            if parking_eyelet:
                # A removable tab on a vertical parking pin. The four solid rim pieces
                # bear contact; upward removal is free and no constraint changes state.
                side=y.copy()
                side[2]=0.
                side/=max(1.e-8,np.linalg.norm(side))
                if outboard_eyelet:
                    # Use the outward horizontal normal of the grasp plate. Moving along
                    # its width can put the peg seat inside a nearly vertical backing.
                    side=z.copy()
                    side[2]=0.
                    if np.linalg.norm(side)<.1:
                        side=y.copy()
                        side[2]=0.
                    side/=np.linalg.norm(side)
                    if side@(edge-center)<0: side=-side
                if clear_mount:
                    # Select a fixed mounting direction before constructing the plant.
                    # Compare the pin head, seat and stem against oriented hand bounds.
                    hands=[g for g in range(rigid.ngeom) if rigid.geom_contype[g] and
                           "wuji_" in rigid.body(rigid.geom_bodyid[g]).name]
                    basis=state.geom_xmat[hands].reshape(-1,3,3)
                    bounds=rigid.geom_aabb[hands]
                    origin=edge+x*.006+y*.006
                    def score(direction):
                        dist=.021
                        for fc,extent in ((edge+x*length/2,(length/2,.008,.0007)),
                                          (edge+x*tab_offset,(.009,.009,.002))):
                            dist=max(dist,direction@(fc-origin)+np.abs(direction@orient)@extent+.012)
                        minimum=np.inf
                        for span,radius in ((.25*dist,.002),(.65*dist,.002),(dist,.011)):
                            point=origin+span*direction
                            local=np.einsum("ni,nij->nj",point-state.geom_xpos[hands],basis)-bounds[:,:3]
                            ext=np.abs(local)-bounds[:,3:]
                            gap=np.linalg.norm(np.maximum(0.,ext),axis=1)+np.minimum(0.,ext.max(axis=1))
                            minimum=min(minimum,gap.min()-radius)
                        return minimum-.08*dist
                    cross=np.cross(np.array([0.,0.,1.]),side)
                    candidates=[np.cos(a)*side+np.sin(a)*cross for a in np.arange(16)*np.pi/8]
                    side=max(candidates,key=score)
                along=np.cross(side,np.array([0.,0.,1.]))
                seat_frame=np.column_stack((along,side,np.array([0.,0.,1.])))
                attachment=edge+x*.006+y*.006
                hole=attachment+(.014 if bearing_pin else .008)*side
                if outboard_eyelet:
                    hole=attachment+.021*side
                    # The seat must lie laterally outside the complete backing/plate envelope.
                    for face_origin,extent in ((edge+x*length/2,(length/2,.008,.0007)),
                                               (edge+x*tab_offset,(.009,.009,.002))):
                        outer=side@face_origin+np.abs(side@orient)@np.array(extent)
                        missing=outer+.012-side@hole
                        hole+=max(0.,missing)*side
                if axial_mount:
                    # Put the eyelet below the grasp to reduce the overturning moment.
                    # A solid leg joins the plate to the near rim, leaving the hole open.
                    plate=edge+x*tab_offset
                    lower=int(np.argmax(np.abs(orient[2,:2])))
                    foot=plate-.0085*np.sign(orient[2,lower])*orient[:,lower]
                    attachment=foot.copy()
                    attachment[2]=min(foot[2]-.010,plate[2]-.021)
                    hole=attachment+.012*side
                    # Mill a vertical clearance pocket for the lower guide through
                    # the neighboring tray rail. Preserve all material around it.
                    rail_frame=np.column_stack((direction,np.cross([0.,0.,1.],direction),[0.,0.,1.]))
                    world=root.find("worldbody")
                    for rail in list(world.findall("geom")):
                        name=rail.get("name","")
                        if not name.startswith("bedside_lead_shelf_rail"): continue
                        base=np.fromstring(rail.get("pos"),sep=" ")
                        half=np.fromstring(rail.get("size"),sep=" ")
                        local=rail_frame.T@(hole-base)
                        stem=rail_frame.T@(attachment-base)
                        low=np.maximum(-half[:2],np.minimum(local[:2]-.014,stem[:2]-.003))
                        high=np.minimum(half[:2],np.maximum(local[:2]+.014,stem[:2]+.003))
                        if np.any(low>=high): continue
                        rectangles=[(-half[0],low[0],-half[1],half[1]),(high[0],half[0],-half[1],half[1]),
                                    (low[0],high[0],-half[1],low[1]),(low[0],high[0],high[1],half[1])]
                        world.remove(rail)
                        for n,(x0,x1,y0,y1) in enumerate(rectangles):
                            if min(x1-x0,y1-y0)<.0001: continue
                            piece=copy.deepcopy(rail)
                            piece.set("name",f"{name}_pocket_{n}")
                            piece.set("size"," ".join(map(str,[(x1-x0)/2,(y1-y0)/2,half[2]])))
                            piece.set("pos"," ".join(map(str,base+rail_frame@[(x1+x0)/2,(y1+y0)/2,0.])))
                            world.append(piece)
                    ends=np.r_[orient.T@(foot-edge),orient.T@(attachment-edge)]
                    ET.SubElement(tab,"geom",type="capsule",name="eyelet_lower_leg",
                                  fromto=" ".join(map(str,ends)),size=".0015",mass=".00025")
                seat_quat=np.empty(4)
                mj.mju_mat2Quat(seat_quat,seat_frame.ravel())
                local_quat=np.empty(4)
                mj.mju_mat2Quat(local_quat,(orient.T@seat_frame).ravel())
                def values(v): return " ".join(map(str,v))
                rim_parts=(("stem",0.,-.006,.0015,.003),("left",-.0035,0.,.001,.0045),
                                          ("right",.0035,0.,.001,.0045),("front",0.,.0035,.0025,.001),
                                          ("back",0.,-.0035,.0025,.001))
                if bearing_pin:
                    rim_parts=(("stem",0.,-.010,.002,.005),("left",-.006,0.,.002,.008),("right",.006,0.,.002,.008),
                               ("front",0.,.006,.004,.002),("back",0.,-.006,.004,.002))
                if outboard_eyelet:
                    stem_span=np.linalg.norm(hole-attachment)-(.006 if bearing_pin else .0035)
                    edge_y=-np.linalg.norm(hole-attachment)
                    rim_parts=(("stem",0.,edge_y+.5*stem_span,.0015,.5*stem_span+.0005),*rim_parts[1:])
                working_face=dict(priority="1",solref=".003 1",solimp=".98 .999 .0005") if bearing_pin else {}
                ring_body=tab
                ring_origin=edge
                if swivel_eyelet:
                    # Passive rotational freedom at the strap attachment prevents web tilt
                    # from wedging the bearing. The translation of the eyelet remains coupled.
                    pivot_local=orient.T@(attachment-edge)
                    ring_body=ET.SubElement(tab,"body",name="free_lead_grip_tab_swivel",pos=values(pivot_local))
                    ET.SubElement(ring_body,"joint",name="eyelet_pivot",type="ball",limited="true",
                                  range="0 .8",damping=".00018",stiffness=".0003")
                    ring_origin=attachment
                for part,dx,dy,sx,sy in rim_parts:
                    local=orient.T@(hole+dx*along+dy*side-ring_origin)
                    ET.SubElement(ring_body,"geom",type="box",name="pickup_eyelet_"+part,pos=values(local),
                                  quat=values(local_quat),size=values((sx,sy,.001 if bearing_pin else .0007)),mass=str(8*sx*sy*.001*1200) if bearing_pin else ".00008",**working_face)
                # The guided version seats the rim just above its base and gives it a
                # longer free vertical stroke. Both the pin and the base remain fixed solids.
                pin_parts=(("seat",-.004,.002,.006),("pin",.001,.003,.0013))
                if guided_pin:
                    pin_parts=(("seat",-.003,.002,.007),("pin",.0035,.0045,.0012))
                if bearing_pin: pin_parts=(("seat",-.0033,.002,.009),("pin",.0035,.0048,.0023))
                for part,dz,sz,half in pin_parts:
                    location=hole+np.array([0.,0.,dz])
                    pedestal_quat=seat_quat
                    pedestal_half=(half,half,sz)
                    if relieved_seat and part=="seat":
                        # Keep the receiving tip and peg in their original positions. Place
                        # bearing material only under the outer side of the annulus.
                        outward=orient[:,2].copy()
                        outward[2]=0.
                        if np.linalg.norm(outward)<.1: outward=side.copy()
                        outward/=np.linalg.norm(outward)
                        if outward@(hole-edge)<0: outward=-outward
                        crosswise=np.cross(np.array([0.,0.,1.]),outward)
                        mount_frame=np.column_stack((outward,crosswise,np.array([0.,0.,1.])))
                        pedestal_quat=np.empty(4)
                        mj.mju_mat2Quat(pedestal_quat,mount_frame.ravel())
                        location+=.0038*outward
                        pedestal_half=(.003,.0045,sz)
                    ET.SubElement(root.find("worldbody"),"geom",type="box",name="bedside_lead_shelf_eyelet_"+part,
                                  pos=values(location),quat=values(pedestal_quat),
                                  size=values(pedestal_half),friction=".4 .002 .0001",**working_face)
            if tab_saddle:
                # Two low feet bear the lower corners of the grasp plate. The center and
                # upper faces remain open to both digits and to upward extraction.
                lower_axis=int(np.argmax(np.abs(orient[2,:2])))
                transverse=1-lower_axis
                lower=edge+tab_offset*x-.009*np.sign(orient[2,lower_axis])*orient[:,lower_axis]
                foot_height=lower[2]-.009*abs(orient[2,transverse])-.002*abs(orient[2,2])-.0005
                for sign in (-1,1):
                    foot=lower+sign*.006*orient[:,transverse]
                    foot[2]=foot_height-.002
                    ET.SubElement(root.find("worldbody"),"geom",name=f"bedside_lead_shelf_tab_foot_{sign}",
                                  type="box",size=".0025 .0025 .002",pos=values(foot),friction=".55 .002 .0001",
                                  priority="1",solref=".003 1",solimp=".98 .999 .0005")
            # A reinforced upright grasp flap, attached at its lower edge to the same three cloth nodes.
            pad_pose=dict(pos=f"{tab_offset} 0 0")
            if folded_tab:
                pad_pose=dict(pos=f"{tab_offset-.009} 0 .009",quat=".707106781 0 -.707106781 0")
            ET.SubElement(tab,"geom",name="free_lead_grip_surface",type="box",size=".009 .009 .002",**pad_pose,mass=".0018",friction="1 .005 .0001")
            if pull_lip:
                # Mold a transverse load-bearing lip on the upper edge of the terminal.
                # Thumb and index can lift under its overhang while compressing the faces.
                upper=int(np.argmax(np.abs(orient[2,:2])))
                lip_pos=np.array([tab_offset,0.,0.])
                lip_pos[upper]+=.009*np.sign(orient[2,upper])
                lip_size=np.array([.008,.008,.005])
                lip_size[upper]=.0015
                ET.SubElement(tab,"geom",name="terminal_pull_lip",type="box",
                              pos=" ".join(map(str,lip_pos)),size=" ".join(map(str,lip_size)),
                              mass=".00055",friction="1 .005 .0001")
            if rolled_edge:
                ET.SubElement(tab,"geom",name="terminal_rolled_hem",type="capsule",
                              fromto=f"{tab_offset+.008} -.009 0 {tab_offset+.008} .009 0",
                              size=".0035",mass=".00045",friction="1 .005 .0001")
            for i in (len(points)-1,len(points)-2,len(points)-3):
                ET.SubElement(eq,"connect",body1=f"joint_bandage_strip_{i}",body2="free_lead_grip_tab",anchor="0 0 0",solref=".003 1")
        root.find("size").set("memory","128M")
        self.model=mj.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))
        self.model.opt.noslip_iterations=rigid.opt.noslip_iterations
        self.data=mj.MjData(self.model)
        q=[]; v=[]
        for j in range(rigid.njnt):
            joint=self.data.joint(rigid.joint(j).name)
            idx=joint.id
            q.extend(range(self.model.jnt_qposadr[idx],self.model.jnt_qposadr[idx]+joint.qpos.size))
            v.extend(range(self.model.jnt_dofadr[idx],self.model.jnt_dofadr[idx]+joint.qvel.size))
        self.q=np.asarray(q)
        self.v=np.asarray(v)
        self.controls=[self.model.actuator(rigid.actuator(a).name).id for a in range(rigid.nu)]
        self.data.qpos[self.q]=state.qpos
        self.data.qvel[self.v]=state.qvel
        mj.mj_forward(self.model,self.data)
        expected=points@rotation.T+center
        registration=np.linalg.norm(self.data.flexvert_xpos-expected,axis=1).max()
        if registration>1.e-5: raise ValueError(f"Cloth pickup registration error {registration:g} m")
        self.max_skin=0.
        self.measured_force=None
        self.contact_generalized=np.zeros(self.model.nv)
        self.body_names=[self.model.body(i).name or "" for i in self.model.geom_bodyid]
        self.hardware_force=False
        self.unmodeled_hardware={g for g,n in enumerate(self.body_names)
                                 if n.startswith(("snap_","free_lead_grip_tab","lead_guide_","inner_clip_")) and
                                 mj.mj_name2id(rigid,mj.mjtObj.mjOBJ_BODY,n)<0}
        self.pad=self.model.geom("dressing_pad_contact").id
        self.arm=self.model.geom("manikin_forearm").id
        self.flex_vertices=self.model.nflexvert
        self.wrench=np.zeros(6)
        self.handle=self.model.geom("bandage_handle_prototype").id
        self.handle_rest=mj.mj_name2id(self.model,mj.mjtObj.mjOBJ_GEOM,"spindle_palm_rest")
        self.grip_surfaces={g for g in range(self.model.ngeom)
                            if self.model.geom_bodyid[g]==self.model.geom_bodyid[self.handle]
                            and (g in (self.handle,self.handle_rest) or (self.model.geom(g).name or "").startswith(("seat_","grip_contour_")))}
        self.receiver_guards=None
        self.snapshot_check_state=None
        self.tab=self.model.geom("free_lead_grip_surface").id if pull_tab else None
        self.tab_geoms={g for g in range(self.model.ngeom) if self.body_names[g].startswith("free_lead_grip_tab")}
        self.retainer_geoms={g for g in range(self.model.ngeom) if self.body_names[g].startswith("bedside_backing_jaw_")}
        if self.tab is not None:
            tip_mid=np.mean([self.data.body("g1_b/wuji_right/r_"+digit+"_tip_sensor_frame").xpos for digit in ("thumb","index_finger")],axis=0)
            self.start_presentation=dict(tab_m=self.data.geom_xpos[self.tab].tolist(),tip_midpoint_m=tip_mid.tolist(),
                                         midpoint_minus_tab_mm=(1000*(tip_mid-self.data.geom_xpos[self.tab])).tolist())

        self.receiver_surfaces=[
            [g for g,name in enumerate(self.body_names) if self.model.geom_contype[g] and
             name in (f"g1_b/wuji_right/r_{digit}_distal",f"g1_b/wuji_right/r_{digit}_tip_sensor_frame")]
            for digit in ("thumb","index_finger")]
        self.hand_force=np.zeros(2)
        self.grip_force=np.zeros(2)
        self.cross_depth=0.
        self.thumb_fixed_depth=0.
        self.receiver_wrist_roll_depth=0.
        self.receiver_middle_press_index_depth=0.
        self.right_middle_pair_depth=0.
        self.interhand_depth=0.
        self.b_self_depth=0.
        self.a_self_depth=0.
        self.deepest_a_self=None
        self.deepest_b_self=None
        self.furniture_depth=0.
        self.deepest_furniture=None
        self.first_cross_contact=None
        self.deepest_cross_contact=None
        self.reel_ids={self.model.body(n).id for n in ("bandage_spool","payout_drum")}
        self.reel_ids.update(b for b in range(self.model.nbody)
                             if (self.model.body(b).name or "").startswith(("inner_clip_","lead_guide_")))
        if feed_guide:
            self.reel_ids.update(self.model.body(n).id for n in ("lead_guide_spring","lead_guide_fixed"))
        self.tail_trace=[]
        self.max_material_turns=0.
        self.track_delivery_orbit=False
        self.previous_reel_angle=None
        self.reel_angle=0.
        self.peak_reel_turns=0.
        self.closest_snap_after_turn=None
        self.snap_approached=False
        self.snap_engaged=False
        self.track_wrap=False
        self.wrap_prev=None
        self.wrap_rotation=0.
        self.turns_at_snap=None
        self.release_time=0.
        self.longest_release=0.
        self.guide_peak=np.zeros(2)
        self.guide_load=np.zeros(2)
        self.required_normal=np.zeros(2)
        self.guide_points=np.zeros((2,3))
        self.guide_normals=np.zeros((2,3))
        self.carrier_patches=[]
        self.track_carrier_patches=False
        self.track_feed=False
        self.end_step_observation=False
        self.feed_force=np.zeros(3)
        self.feed_torque=np.zeros(3)
        self.supply_root=self.model.body("bandage_spool").id
        self.supply_geoms=set(np.flatnonzero(self.model.body_rootid[self.model.geom_bodyid]==self.supply_root))
        self.peak_feed_torque=0.
        self.peak_couple_residual=0.
        self.handle_points=np.zeros((2,3))
        self.opposed=False
        self.handle_normals=np.zeros((2,3))
        self.shelves={g for g in range(self.model.ngeom) if self.model.geom(g).name.startswith("bedside_lead_shelf")}
        self.tail_shelf_n=0.
        self.terminal_skin_n=0.
        self.peak_tail_shelf_n=0.
        self.face_grip=False
        self.guide_hold=0.
        self.guide_longest=0.
        self.guide_pinch=False
        self.pinch_streak=self.longest_pinch=0.
        self.guide_core_overlap=0.
        self.deepest_receiver_core=None
        self.pinky_geoms=[g for g,n in enumerate(self.body_names) if self.model.geom_contype[g] and n.startswith("g1_b/wuji_right/r_pinky_")]
        self.support=0.
        self.support_loads={}
        self.support_point=np.zeros(3)
        self.support_direction=np.zeros(3)
        self.min_pinky_gap=np.inf
        self.support_contact=None

    def pin_sweep(self):
        """Check rigid tab/fixture clearance on a copy of the measured state."""
        probe=mj.MjData(self.model)
        probe.qpos[:]=self.data.qpos
        joint=self.model.body_jntadr[self.model.geom_bodyid[self.tab]]
        z=self.model.jnt_qposadr[joint]+2
        start=probe.qpos[z]
        rows=[]
        for dz in np.arange(0.,.0201,.001):
            probe.qpos[z]=start+dz
            mj.mj_fwdPosition(self.model,probe)
            pairs=[]
            for contact in probe.contact:
                if contact.dist>=0 or min(contact.geom)<0: continue
                a,b=map(int,contact.geom)
                if (a in self.shelves and b in self.tab_geoms) or (b in self.shelves and a in self.tab_geoms):
                    pairs.append((self.model.geom(a).name,self.model.geom(b).name,round(-1000*contact.dist,5)))
            rows.append(dict(rise_mm=round(1000*dz),contacts=sorted(pairs,key=lambda pair:-pair[2])[:4]))
        return rows

    def pin_tip_in_eyelet(self):
        left=self.data.geom("pickup_eyelet_left")
        right=self.data.geom("pickup_eyelet_right")
        front=self.data.geom("pickup_eyelet_front")
        back=self.data.geom("pickup_eyelet_back")
        center=.5*(left.xpos+right.xpos)
        frame=left.xmat.reshape(3,3)
        pin=self.data.geom("bedside_lead_shelf_eyelet_pin")
        axis=pin.xmat.reshape(3,3)[:,2]
        half_height=self.model.geom_size[pin.id,2]
        tip=(pin.xpos+half_height*axis-center)@frame
        direction=axis@frame
        bounds=np.array([.5*np.linalg.norm(left.xpos-right.xpos)-self.model.geom_size[left.id,0],
                         .5*np.linalg.norm(front.xpos-back.xpos)-self.model.geom_size[front.id,1]])
        threaded=False
        if direction[2]>1.e-6:
            distance=tip[2]/direction[2]
            cut=tip[:2]-distance*direction[:2]
            threaded=bool(0.<distance<2.*half_height and np.all(abs(cut)<bounds))
        return tip,bounds,threaded

    def pin_engagement(self):
        left=self.data.geom("pickup_eyelet_left")
        right=self.data.geom("pickup_eyelet_right")
        pin=self.data.geom("bedside_lead_shelf_eyelet_pin")
        center=.5*(left.xpos+right.xpos)
        frame=left.xmat.reshape(3,3)
        pin_frame=pin.xmat.reshape(3,3)
        axis=pin_frame[:,2]
        normal=frame[:,2]
        half=self.model.geom_size[pin.id]
        denom=float(normal@axis)
        if abs(denom)<1.e-6: return False,False
        # Test all four vertical edges at the upper and lower faces of the eyelet.
        # A centered pin whose tip lies below the ring cannot count as threaded.
        pin_corners=pin.xpos+(np.array([[-1,-1],[-1,1],[1,-1],[1,1]])*half[:2])@pin_frame[:,:2].T
        h=(center-pin_corners)@normal/denom
        intersections=pin_corners+h[:,None]*axis
        hole_half=.5*np.linalg.norm(left.xpos-right.xpos)-self.model.geom_size[left.id,0]
        thickness=self.model.geom_size[left.id,2]
        tilt_extent=abs(frame[:,:2].T@axis)*thickness/abs(denom)
        inside=np.all(np.abs((intersections-center)@frame[:,:2])+tilt_extent<=hole_half)
        threaded=inside and np.max(np.abs(h))+thickness/abs(denom)<half[2]
        bottom=min(self.data.geom("pickup_eyelet_"+n).xpos[2]-
                   abs(self.data.geom("pickup_eyelet_"+n).xmat.reshape(3,3)[2])@self.model.geom_size[self.model.geom("pickup_eyelet_"+n).id]
                   for n in ("left","right","front","back"))
        cleared=bottom>pin.xpos[2]+half[2]+.003
        return bool(threaded),bool(cleared)

    def tail_tray_gap(self):
        # Include the terminal cloth triangles, their thickness and the entire rigid grip tab.
        clearance=np.inf
        for shelf in self.shelves:
            p=self.data.geom_xpos[shelf]; R=self.data.geom_xmat[shelf].reshape(3,3)
            local=(self.data.flexvert_xpos[-8:]-p)@R
            # Every point in the terminal triangles lies above the lowest vertex:
            # height above the infinite top plane is conservative near the shelf edge.
            gap=np.min(local[:,2])-self.model.geom_size[shelf,2]-self.model.flex_radius[0]
            for tab in self.tab_geoms:
                gap=min(gap,mj.mj_geomDistance(self.model,self.data,shelf,tab,.2,None))
            clearance=min(clearance,gap)
        for jaw in self.retainer_geoms:
            for tab in self.tab_geoms:
                clearance=min(clearance,mj.mj_geomDistance(self.model,self.data,jaw,tab,.2,None))
        return clearance

    def patch_frame(self,element,vertex):
        if element<0 and vertex<0:
            return self.data.geom_xpos[self.tab],self.data.geom_xmat[self.tab].reshape(3,3)
        triangles=self.model.flex_elem.reshape(-1,3)
        if element<0:
            element=int(np.flatnonzero(np.any(triangles==vertex,axis=1))[0])
        a,b,c=self.data.flexvert_xpos[triangles[element]]
        x=b-a
        z=np.cross(x,c-a)
        if min(np.linalg.norm(x),np.linalg.norm(z))<1e-10: return None
        x=x/np.linalg.norm(x); z=z/np.linalg.norm(z)
        return a,np.column_stack((x,np.cross(z,x),z))

    def dispenser_clearance(self,entry=False,drum=False):
        """Nearest measured B receiving-hand gaps to the guide and carrying palm."""
        if self.receiver_guards is None or (entry,drum)!=getattr(self,"entry_guards",None):
            self.entry_guards=(entry,drum)
            def geoms(prefixes):
                return [g for g,n in enumerate(self.body_names) if self.model.geom_contype[g] and n.startswith(prefixes)]
            left=geoms(("g1_b/wuji_left/l_wrist","g1_b/wuji_left/l_mount","inner_clip_","lead_guide_"))
            if drum: left+=geoms(("payout_drum","bandage_spool"))
            if entry:
                left+=geoms(("snap_",))
                left.extend(sorted(self.shelves|self.retainer_geoms))
            right=geoms(("g1_b/wuji_right/",))
            g,h=np.meshgrid(right,left,indexing="ij")
            g,h=g.ravel(),h.ravel()
            self.receiver_guards=(g,h,(self.model.geom_rbound[g]+self.model.geom_rbound[h]+.009)**2)
        g,h,limit=self.receiver_guards
        delta=self.data.geom_xpos[g]-self.data.geom_xpos[h]
        near=np.flatnonzero(np.einsum("ij,ij->i",delta,delta)<limit)
        pairs=[]
        for i in near:
            points=np.zeros(6)
            gap=mj.mj_geomDistance(self.model,self.data,g[i],h[i],.008,points)
            if abs(gap)>1.e-9 and gap<.008:
                normal=(points[:3]-points[3:])/gap
                pairs.append((gap,self.body_names[g[i]],self.body_names[h[i]],points,normal))
        return sorted(pairs,key=lambda row:row[0])

    def tray_exit(self,preferred):
        """Find a short lateral exit for the currently supported fabric contacts."""
        points=[]
        for contact in self.data.contact:
            if min(contact.geom)<0 and any(g in self.shelves for g in contact.geom):
                points.append(contact.pos.copy())
        if not points: return preferred,0.
        angles=np.linspace(0.,2*np.pi,32,endpoint=False)
        directions=np.column_stack((np.cos(angles),np.sin(angles),np.zeros_like(angles)))
        travel=np.linspace(0.,.12,41)
        cloud=np.asarray(points)[None,None,:,:]+directions[:,None,None,:]*travel[None,:,None,None]
        blocked=np.zeros((len(angles),len(travel)),dtype=bool)
        for g in self.shelves:
            local=(cloud-self.data.geom_xpos[g])@self.data.geom_xmat[g].reshape(3,3)
            inside=np.all(abs(local[...,:2])<=self.model.geom_size[g,:2]+.004,axis=-1)
            blocked|=inside.any(axis=-1)
        # Require a clear corridor beyond the lip, including neighboring shelf pieces.
        clear=~np.logical_or.accumulate(blocked[:,::-1],axis=1)[:,::-1]
        feasible=np.flatnonzero(clear.any(axis=1))
        if not len(feasible): return preferred,0.
        distances=travel[np.argmax(clear[feasible],axis=1)]
        choice=int(np.argmin(distances+.008*(1.-directions[feasible]@preferred)))
        return directions[feasible[choice]],float(distances[choice])

    def clear_receiver_snapshot(self):
        # mj_step has advanced qpos; check the state that will actually be serialized.
        if self.snapshot_check_state is None:
            self.snapshot_check_state=mj.MjData(self.model)
        check=self.snapshot_check_state
        check.qpos[:]=self.data.qpos
        check.qvel[:]=self.data.qvel
        mj.mj_fwdPosition(self.model,check)
        for contact in check.contact:
            if min(contact.geom)<0 or contact.dist>=0: continue
            a,b=contact.geom
            if not any(self.body_names[g].startswith(("g1_b/right_shoulder","g1_b/right_elbow","g1_b/right_wrist","g1_b/wuji_right/")) for g in (a,b)): continue
            if contact.dist>=-.0001 and self.tab in (a,b) and any(g in group for g in (a,b) for group in self.receiver_surfaces): continue
            return False
        return True

    def dispenser_acceleration_bounds(self,rigid,state,carrier_wrist,fixtures=False):
        # The fixed guide rides with the roll. Use both wrists in the commanded acceleration
        # and measure the actual relative velocity, including guide spring and spool motion.
        rows=np.zeros((3,rigid.nv))
        bounds=np.full(3,-1.)
        choices={}
        for gap,link,obstacle,points,normal in self.dispenser_clearance(entry=fixtures,drum=not fixtures):
            fixed=fixtures and (obstacle=="world" or obstacle.startswith("bedside_backing_jaw_"))
            if not fixed and not obstacle.startswith(("lead_guide_","bandage_spool","payout_drum")): continue
            jr=np.zeros((3,rigid.nv)); jc=np.zeros_like(jr)
            dr=np.zeros_like(jr); dc=np.zeros_like(jc)
            for body,point,jac,deriv in ((rigid.body(link).id,points[:3],jr,dr),(carrier_wrist,points[3:],jc,dc)):
                if fixed and jac is jc: continue
                mj.mj_jac(rigid,state,jac,None,point,body)
                mj.mj_jacDot(rigid,state,deriv,None,point,body)
            actual=np.zeros((3,self.model.nv))
            mj.mj_jac(self.model,self.data,actual,None,points[3:],self.model.body(obstacle).id)
            speed=normal@(jr@state.qvel-actual@self.data.qvel)
            key=link.split("/r_")[-1].split("_")[0]
            risk=gap+.045*min(speed,0.)
            if key not in choices or risk<choices[key][0]:
                choices[key]=(risk,normal@(jr-jc),400*(.0025-gap)-40*speed-normal@(dr-dc)@state.qvel)
        for k,(_,row,lower) in enumerate(sorted(choices.values(),key=lambda x:x[0])[:3]):
            rows[k]=row
            bounds[k]=lower
        return rows,bounds

    def tab_contact_offsets(self,tips):
        """Offset of the closest distal collision surface from its tip sensor frame."""
        offsets=[]
        for tip,group in zip(tips,self.receiver_surfaces):
            nearest=.06
            offset=np.zeros(3)
            for geom in group:
                points=np.zeros(6)
                distance=mj.mj_geomDistance(self.model,self.data,geom,self.tab,nearest,points)
                if distance<nearest and np.isfinite(points).all():
                    nearest=distance
                    offset=points[:3]-tip.xpos
                    if nearest<=0: break
            offsets.append(offset)
        return offsets

    def step(self,rigid,state):
        self.inner_clip_n=0.
        self.data.ctrl[self.controls]=state.ctrl
        mj.mj_step(self.model,self.data)
        if self.end_step_observation:
            mj.mj_forward(self.model,self.data)
        for g in self.pinky_geoms:
            self.min_pinky_gap=min(self.min_pinky_gap,mj.mj_geomDistance(self.model,self.data,g,self.arm,.5,None))
        self.support_loads.clear()
        self.support_point.fill(0.)
        self.support_direction.fill(0.)
        self.middle_force=0.
        self.rest_force=0.
        self.spool_support_n=0.
        self.spool_material_n=0.
        self.cloth_fixture_n=0.
        self.fixture_resultant=np.zeros(3)
        self.terminal_force=np.zeros(3)
        self.terminal_moment=np.zeros(3)
        self.contact_generalized.fill(0)
        self.fixture_loads={}
        self.supported_material={}
        skin=0.
        self.hand_force[:]=0
        self.grip_force[:]=0
        self.support=0.
        self.external=0.
        normals=np.zeros((2,3))
        guide_load=np.zeros(2)
        guide_normals=np.zeros((2,3))
        self.required_normal.fill(0.)
        self.guide_points.fill(0.)
        self.digit_patch=[None,None]
        self.carrier_patches.clear()
        self.feed_force.fill(0.)
        self.feed_torque.fill(0.)
        self.handle_points.fill(0.)
        self.terminal_skin_n=0.
        self.tail_shelf_n=0.
        touches_band=False
        snap_press=0.
        self.support_contact=None
        for i,c in enumerate(self.data.contact):
            if self.track_feed:
                first,second=c.geom
                if (first in self.supply_geoms)!=(second in self.supply_geoms):
                    other=second if first in self.supply_geoms else first
                    if other<0 or not self.body_names[other].startswith("g1_b/wuji_left/"):
                        mj.mj_contactForce(self.model,self.data,i,self.wrench)
                        basis=c.frame.reshape(3,3).T*(1 if second in self.supply_geoms else -1)
                        force=basis@self.wrench[:3]
                        self.feed_force+=force
                        self.feed_torque+=np.cross(c.pos-self.data.xpos[self.supply_root],force)+basis@self.wrench[3:]
            if min(c.geom)<0:
                for side in (0,1):
                    geom=int(c.geom[side])
                    if geom<0 or c.flex[1-side]!=0: continue
                    if self.inner_clip and self.body_names[geom].startswith("inner_clip_"):
                        mj.mj_contactForce(self.model,self.data,i,self.wrench)
                        self.inner_clip_n+=max(0.,self.wrench[0])
                    if (self.model.geom(geom).name or "").startswith(("bedside_","equipment_tray","manikin_chair","dressing_stage","floor")):
                        mj.mj_contactForce(self.model,self.data,i,self.wrench)
                        self.cloth_fixture_n+=max(0.,self.wrench[0])
                        self.fixture_resultant+=(1. if side==0 else -1.)*(c.frame.reshape(3,3).T@self.wrench[:3])
                        name=self.model.geom(geom).name
                        self.fixture_loads[name]=self.fixture_loads.get(name,0.)+max(0.,self.wrench[0])
                        idx=int(c.vert[1-side])
                        if idx<0 and c.elem[1-side]>=0: idx=int(np.min(self.model.flex_elem.reshape(-1,3)[c.elem[1-side]]))
                        region=("end" if idx>=self.flex_vertices-8 else "inner" if 0<=idx<8 else "web")
                        self.supported_material[region]=self.supported_material.get(region,0.)+max(0.,self.wrench[0])
                    if "/wuji_" in self.body_names[geom]: touches_band=True
                    if self.measured_force is not None and self.model.geom_bodyid[geom]:
                        mj.mj_contactForce(self.model,self.data,i,self.wrench)
                        basis=c.frame.reshape(3,3).T*(1 if side==1 else -1)
                        mj.mj_applyFT(self.model,self.data,basis@self.wrench[:3],basis@self.wrench[3:],
                                      c.pos,self.model.geom_bodyid[geom],self.contact_generalized)
                    in_tail=c.vert[1-side]>=self.flex_vertices-8 or c.elem[1-side]>=self.model.nflexelem-6
                    if not in_tail: continue
                    if geom==self.arm:
                        mj.mj_contactForce(self.model,self.data,i,self.wrench)
                        self.terminal_skin_n+=max(0.,self.wrench[0])
                    if geom in self.shelves or geom in self.retainer_geoms:
                        mj.mj_contactForce(self.model,self.data,i,self.wrench)
                        self.tail_shelf_n+=max(0.,self.wrench[0])
                    for k,digit in enumerate(("thumb","index_finger")):
                        if self.body_names[geom].startswith("g1_b/wuji_right/r_"+digit+"_"):
                            mj.mj_contactForce(self.model,self.data,i,self.wrench)
                            if self.face_grip: continue
                            guide_load[k]+=self.wrench[0]
                            self.required_normal[k]+=np.linalg.norm(self.wrench[1:3]/np.maximum(c.friction[:2],1.e-6))
                            if self.wrench[0]>0 and (self.digit_patch[k] is None or self.wrench[0]>self.digit_patch[k][0]):
                                self.digit_patch[k]=(float(self.wrench[0]),geom,int(c.elem[1-side]),int(c.vert[1-side]),c.pos.copy(),c.frame[:3].copy()*(1 if side==0 else -1))
                            self.guide_points[k]+=self.wrench[0]*c.pos
                            guide_normals[k]+=self.wrench[0]*c.frame[:3]*(1 if side==0 else -1)
                continue
            names=[self.body_names[g] for g in c.geom]
            if "lead_guide_fixed" in names and any(n.startswith("g1_b/wuji_right/r_thumb_") for n in names):
                self.thumb_fixed_depth=max(self.thumb_fixed_depth,-c.dist)
            if any(n.startswith(("snap_","free_lead_grip_tab")) for n in names) and any((self.model.geom(g).name or "").startswith(("bedside_","equipment_tray","manikin_chair","dressing_stage","floor")) for g in c.geom):
                mj.mj_contactForce(self.model,self.data,i,self.wrench)
                self.cloth_fixture_n+=max(0.,self.wrench[0])
                name=next(self.model.geom(g).name for g in c.geom if self.model.geom(g).name.startswith(("bedside_","equipment_tray","manikin_chair","dressing_stage","floor")))
                material_is_second=names[1].startswith(("snap_","free_lead_grip_tab"))
                sign=1. if material_is_second else -1.
                force=sign*(c.frame.reshape(3,3).T@self.wrench[:3])
                self.fixture_resultant+=force
                if self.face_grip and self.tab_geoms.intersection(c.geom):
                    self.terminal_force+=force
                    self.terminal_moment+=np.cross(c.pos-self.data.geom_xpos[self.tab],force)+sign*(c.frame.reshape(3,3).T@self.wrench[3:])
                self.fixture_loads[name]=self.fixture_loads.get(name,0.)+max(0.,self.wrench[0])
                component=next(n for n in names if n.startswith(("snap_","free_lead_grip_tab")))
                self.supported_material[component]=self.supported_material.get(component,0.)+max(0.,self.wrench[0])
            if self.pickup_rest and any(self.model.geom(g).name=="bedside_spindle_rest" for g in c.geom):
                if any(n in ("bandage_spool","payout_drum") for n in names):
                    mj.mj_contactForce(self.model,self.data,i,self.wrench)
                    self.rest_force+=max(0.,self.wrench[0])
            if self.hardware_force:
                for side in (0,1):
                    geom=int(c.geom[side])
                    if c.geom[1-side] not in self.unmodeled_hardware or geom in self.unmodeled_hardware: continue
                    body=self.model.geom_bodyid[geom]
                    if not body: continue
                    mj.mj_contactForce(self.model,self.data,i,self.wrench)
                    frame=c.frame.reshape(3,3).T*(1 if side==1 else -1)
                    mj.mj_applyFT(self.model,self.data,frame@self.wrench[:3],frame@self.wrench[3:],c.pos,body,self.contact_generalized)
            if c.dist<0:
                if "payout_drum" in names and any(n in ("g1_b/wuji_right/r_wrist","g1_b/right_wrist_pitch_link","g1_b/right_wrist_roll_link","g1_b/right_wrist_yaw_link") for n in names):
                    self.receiver_wrist_roll_depth=max(self.receiver_wrist_roll_depth,-c.dist)
                if any(n.startswith("g1_b/wuji_right/r_middle_finger_") for n in names) and any(n.startswith("g1_a/wuji_right/r_index_finger_") for n in names):
                    self.receiver_middle_press_index_depth=max(self.receiver_middle_press_index_depth,-c.dist)
                if any(n.startswith("g1_b/wuji_right/r_middle_finger_") for n in names) and any(n.startswith("g1_a/wuji_right/r_middle_finger_") for n in names):
                    self.right_middle_pair_depth=max(self.right_middle_pair_depth,-c.dist)
                if all(n.startswith("g1_a/") for n in names) and -c.dist>self.a_self_depth:
                    self.a_self_depth=-c.dist
                    self.deepest_a_self=dict(time_s=float(self.data.time),bodies=names,depth_mm=-1000*c.dist)
                if all(n.startswith("g1_b/") for n in names) and -c.dist>self.b_self_depth:
                    self.b_self_depth=-c.dist
                    self.deepest_b_self=dict(time_s=float(self.data.time),bodies=names,depth_mm=-1000*c.dist)
                for robot in ("g1_a/","g1_b/"):
                    if any(n.startswith(robot+"wuji_left/") for n in names) and any(n.startswith(robot+"wuji_right/") for n in names):
                        self.interhand_depth=max(self.interhand_depth,-c.dist)
                if any(n.startswith(("g1_a/","g1_b/")) for n in names):
                    if any((self.model.geom(g).name or "").startswith(("bedside_","training_bed","bed_","manikin_chair_","equipment_tray","tray_leg_","dressing_stage")) for g in c.geom):
                        if -c.dist>self.furniture_depth:
                            self.furniture_depth=-c.dist
                            self.deepest_furniture=dict(time_s=float(self.data.time),depth_mm=-1000*c.dist,bodies=names,
                                                       geoms=[self.model.geom(g).name for g in c.geom])
            if self.arm in c.geom and any("/wuji_" in n for n in names): touches_band=True
            if any(n in ("bandage_spool","payout_drum","dressing_pad") for n in names) and any("/wuji_" in n for n in names):
                touches_band=True
            if any(n.startswith(("snap_","free_lead_grip_tab")) for n in names) and any("/wuji_" in n for n in names):
                touches_band=True
                for k in (0,1):
                    if not names[1-k].startswith("g1_b/wuji_right/r_"): continue
                    geom_name=self.model.geom(c.geom[k]).name
                    if geom_name not in ("snap_button","snap_back"): continue
                    mj.mj_contactForce(self.model,self.data,i,self.wrench)
                    force=(1. if k==1 else -1.)*c.frame.reshape(3,3).T@self.wrench[:3]
                    direction=self.data.body("snap_socket").xmat.reshape(3,3)[:,2]
                    snap_press+=max(0.,(1. if geom_name=="snap_back" else -1.)*(force@direction))
            if self.tab_geoms.intersection(c.geom):
                if self.arm in c.geom:
                    mj.mj_contactForce(self.model,self.data,i,self.wrench)
                    self.terminal_skin_n+=max(0.,self.wrench[0])
                if any(g in self.shelves or g in self.retainer_geoms for g in c.geom):
                    mj.mj_contactForce(self.model,self.data,i,self.wrench)
                    self.tail_shelf_n+=max(0.,self.wrench[0])
                for k,digit in enumerate(("thumb","index_finger")):
                    if any(n.startswith("g1_b/wuji_right/r_"+digit+"_") for n in names):
                        mj.mj_contactForce(self.model,self.data,i,self.wrench)
                        if self.face_grip:
                            if self.tab not in c.geom or not any(g in self.receiver_surfaces[k] for g in c.geom): continue
                            face=self.data.geom_xmat[self.tab].reshape(3,3)[:,2]
                            if abs(face@c.frame[:3])<.80: continue
                        guide_load[k]+=self.wrench[0]
                        self.required_normal[k]+=np.linalg.norm(self.wrench[1:3]/np.maximum(c.friction[:2],1.e-6))
                        if self.wrench[0]>0 and (self.digit_patch[k] is None or self.wrench[0]>self.digit_patch[k][0]):
                            finger_geom=c.geom2 if c.geom1 in self.tab_geoms else c.geom1
                            self.digit_patch[k]=(float(self.wrench[0]),finger_geom,-1,-1,c.pos.copy(),c.frame[:3].copy()*(-1 if c.geom1 in self.tab_geoms else 1))
                        self.guide_points[k]+=self.wrench[0]*c.pos
                        guide_normals[k]+=self.wrench[0]*c.frame[:3]*(-1 if c.geom1 in self.tab_geoms else 1)
            if any(n.startswith("g1_a/") for n in names) and any(n.startswith("g1_b/") for n in names):
                if -c.dist>self.cross_depth:
                    event=dict(time_s=float(self.data.time),bodies=names,depth_mm=float(-1000*c.dist),
                               geoms=[self.model.geom(g).name for g in c.geom])
                    if self.first_cross_contact is None: self.first_cross_contact=event
                    self.deepest_cross_contact=event
                self.cross_depth=max(self.cross_depth,-c.dist)
            bodies=self.model.geom_bodyid[c.geom]
            if (bodies[0] in self.reel_ids)!=(bodies[1] in self.reel_ids):
                if any(n.startswith("g1_b/wuji_right/") for n in names):
                    if -c.dist>self.guide_core_overlap:
                        self.guide_core_overlap=-c.dist
                        self.deepest_receiver_core=dict(time_s=float(self.data.time),depth_mm=-1000*c.dist,
                                                        bodies=names,geoms=[self.model.geom(g).name for g in c.geom])
                if not any(n.startswith("g1_b/wuji_left/") for n in names):
                    mj.mj_contactForce(self.model,self.data,i,self.wrench)
                    self.external+=self.wrench[0]
                    other=names[1] if bodies[0] in self.reel_ids else names[0]
                    if other.startswith(("snap_","free_lead_grip_tab","lead_guide_")):
                        self.spool_material_n+=self.wrench[0]
                    else:
                        self.spool_support_n+=self.wrench[0]
            handle_surface=c.geom1 in self.grip_surfaces or c.geom2 in self.grip_surfaces
            if self.pad not in c.geom and self.arm not in c.geom and not handle_surface: continue
            mj.mj_contactForce(self.model,self.data,i,self.wrench)
            if self.track_carrier_patches and handle_surface and self.wrench[0]>.01:
                k=1 if c.geom1 in self.grip_surfaces else 0
                if names[k].startswith("g1_b/wuji_left/"):
                    self.carrier_patches.append((names[k],c.pos.copy(),c.frame.reshape(3,3).copy(),
                        float(self.wrench[0]),np.maximum(0.,c.friction[:2]*self.wrench[0]-abs(self.wrench[1:3]))))
            if handle_surface and any(n.startswith("g1_b/wuji_left/l_middle_finger_") for n in names): self.middle_force+=max(0.,self.wrench[0])
            if self.pad in c.geom and self.arm in c.geom:
                skin+=self.wrench[0]
            if self.arm in c.geom and any(n.startswith("g1_a/wuji_left/") for n in names):
                self.support+=self.wrench[0]
                support_name=next(n for n in names if n.startswith("g1_a/wuji_left/"))
                self.support_loads[support_name]=self.support_loads.get(support_name,0.)+float(self.wrench[0])
                self.support_point+=self.wrench[0]*c.pos
                self.support_direction+=self.wrench[0]*(1. if c.geom2==self.arm else -1.)*c.frame[:3]
                if self.support_contact is None or self.wrench[0]>self.support_contact[0]:
                    name=next(n for n in names if n.startswith("g1_a/wuji_left/"))
                    self.support_contact=(float(self.wrench[0]),name,c.pos.copy())
            for k,digit in enumerate(("thumb","index_finger")):
                if self.pad in c.geom and any(n.startswith("g1_a/wuji_right/r_"+digit+"_") for n in names):
                    self.hand_force[k]+=self.wrench[0]
                if handle_surface and any(n.startswith("g1_b/wuji_left/l_"+digit+"_") for n in names):
                    self.grip_force[k]+=self.wrench[0]
                    self.handle_points[k]+=self.wrench[0]*c.pos
                    normals[k]+=self.wrench[0]*c.frame[:3]*(1 if c.geom1 in self.grip_surfaces else -1)
        self.opposed=bool(min(self.grip_force)>.05 and normals[0]@normals[1]<-.5*np.prod(np.linalg.norm(normals,axis=1)))
        self.handle_points/=np.maximum(self.grip_force[:,None],1e-8)
        self.handle_normals[:]=normals/np.maximum(np.linalg.norm(normals,axis=1)[:,None],1e-8)
        self.support_point/=max(1e-8,self.support)
        self.support_direction/=max(1e-8,np.linalg.norm(self.support_direction))
        self.skin=skin
        self.peak_middle_force=max(self.peak_middle_force,self.middle_force)
        self.peak_inner_clip_n=max(self.peak_inner_clip_n,self.inner_clip_n)
        self.peak_rest_force=max(self.peak_rest_force,self.rest_force)
        if self.track_delivery_orbit: self.rest_after_handoff=max(self.rest_after_handoff,self.rest_force)
        if self.measured_force is not None:
            self.measured_force+=.2*(self.contact_generalized[self.v]-self.measured_force)
        self.guide_peak=np.maximum(self.guide_peak,guide_load)
        self.guide_load[:]=guide_load
        self.guide_points/=np.maximum(guide_load[:,None],1.e-8)
        self.guide_normals[:]=guide_normals/np.maximum(np.linalg.norm(guide_normals,axis=1)[:,None],1.e-8)
        self.peak_tail_shelf_n=max(self.peak_tail_shelf_n,self.tail_shelf_n)
        self.guide_hold=self.guide_hold+self.model.opt.timestep if min(guide_load)>.02 else 0.
        self.guide_longest=max(self.guide_longest,self.guide_hold)
        self.guide_pinch=bool(self.guide_hold and guide_normals[0]@guide_normals[1]<-.5*np.prod(np.linalg.norm(guide_normals,axis=1)))
        self.pinch_streak=self.pinch_streak+self.model.opt.timestep if self.guide_pinch else 0.
        self.longest_pinch=max(self.longest_pinch,self.pinch_streak)
        self.max_skin=max(self.max_skin,skin)
        if self.physical_snap:
            arm=self.data.geom("manikin_forearm")
            if self.track_delivery_orbit:
                local_reel=arm.xmat.reshape(3,3).T@(self.data.body("bandage_spool").xpos-arm.xpos)
                angle=float(np.arctan2(local_reel[1],local_reel[0]))
                if self.previous_reel_angle is not None:
                    delta=angle-self.previous_reel_angle
                    self.reel_angle+=np.arctan2(np.sin(delta),np.cos(delta))
                if self.track_wrap:
                    if self.wrap_prev is not None:
                        delta_wrap=angle-self.wrap_prev
                        self.wrap_rotation+=np.arctan2(np.sin(delta_wrap),np.cos(delta_wrap))
                    self.wrap_prev=angle
                self.previous_reel_angle=angle
                self.peak_reel_turns=max(self.peak_reel_turns,abs(self.reel_angle)/(2*np.pi))
            rows=self.data.flexvert_xpos.reshape(-1,2,3)[::-1][:self.snap_row+1].mean(axis=1)
            local=(rows-arm.xpos)@arm.xmat.reshape(3,3)
            angles=np.unwrap(np.arctan2(local[:,1],local[:,0]))
            turns=abs(angles[-1]-angles[0])/(2*np.pi)
            self.max_material_turns=max(self.max_material_turns,turns)
            if .95<=turns<=1.05:
                socket=self.data.body("snap_socket")
                rel=socket.xmat.reshape(3,3).T@(self.data.geom("snap_head").xpos-socket.xpos)
                gap=float(np.linalg.norm(rel-[0.,0.,.002]))
                if self.closest_snap_after_turn is None or gap<self.closest_snap_after_turn: self.closest_snap_after_turn=gap
                lateral=np.linalg.norm(rel[:2])
                if lateral<.005 and rel[2]>.004: self.snap_approached=True
                seated=lateral<.001 and -.001<rel[2]<.003
                if seated and self.snap_approached and snap_press>.01 and not self.snap_engaged:
                    self.turns_at_snap=abs(self.wrap_rotation)/(2*np.pi)
                    self.snap_engaged=True
                fit=np.max(np.abs(np.linalg.norm(local[:,:2],axis=1)-self.model.geom_size[self.arm,0]))
                dressing_covered=True
                if self.dress_fit:
                    # Require support at both edges and the middle, with the pad still held on its marked wound.
                    section=self.data.flexvert_xpos.reshape(-1,2,3)[::-1][:self.snap_row+1]
                    samples=np.concatenate((section,section.mean(axis=1,keepdims=True)),axis=1)
                    arm_samples=(samples-arm.xpos)@arm.xmat.reshape(3,3)
                    axial=np.maximum(np.abs(arm_samples[:,:,2])-self.model.geom_size[self.arm,1],0.)
                    skin_distance=np.sqrt(np.sum(arm_samples[:,:,:2]**2,axis=2)+axial**2)-self.model.geom_size[self.arm,0]
                    pad=self.data.geom("dressing_pad_contact")
                    pad_size=self.model.geom_size[self.pad]
                    pad_frame=pad.xmat.reshape(3,3)
                    box=np.abs((samples-pad.xpos)@pad_frame)-pad_size
                    pad_distance=np.linalg.norm(np.maximum(box,0.),axis=2)+np.minimum(np.max(box,axis=2),0.)
                    gaps=np.minimum(skin_distance,pad_distance)
                    fit=np.max(abs(gaps))
                    wound=(arm.xpos+arm.xmat.reshape(3,3)@self.wound_local-pad.xpos)@pad_frame
                    dressing_covered=(np.all(abs(wound[:2])<=pad_size[:2]) and abs(abs(wound[2])-pad_size[2])<=.001
                                      and skin>.01 and np.min(gaps)>=-.001 and np.any(np.all(pad_distance<.005,axis=1)))
                clean=self.cloth_fixture_n<.005 and self.inner_clip_n<.005 and dressing_covered and self.snap_engaged and seated and not touches_band and fit<=.005 and not np.any(self.grip_force>.02)
                self.release_time=self.release_time+self.model.opt.timestep if clean else 0.
                self.longest_release=max(self.longest_release,self.release_time)
            else:
                self.release_time=0.
        if round(self.data.time/self.model.opt.timestep)%100==0:
            tip=self.data.flexvert_xpos[-2:].mean(axis=0)
            forearm=self.data.geom("manikin_forearm").xpos
            fingers=[self.data.body("g1_b/wuji_right/r_"+digit+"_tip_sensor_frame").xpos for digit in ("thumb","index_finger")]
            self.tail_trace.append(dict(time_s=float(self.data.time),tail_m=tip.tolist(),arm_center_m=forearm.tolist(),
                                        spool_m=self.data.body("bandage_spool").xpos.tolist(),
                                        receiving_fingers_m=np.asarray(fingers).tolist()))
        state.qpos[:]=self.data.qpos[self.q]
        state.qvel[:]=self.data.qvel[self.v]
        state.time=self.data.time
        mj.mj_forward(rigid,state)

    def report(self):
        return dict(thumb_fixed_lip_penetration_mm=1000*self.thumb_fixed_depth,peak_feed_torque_nm=self.peak_feed_torque if self.track_feed else None,peak_unserved_couple_nm=self.peak_couple_residual if self.track_carrier_patches else None,inner_clip=self.inner_clip,peak_inner_clip_n=self.peak_inner_clip_n,final_inner_clip_n=self.inner_clip_n,peak_carrier_middle_n=self.peak_middle_force,pickup_rest=self.pickup_rest,peak_pickup_rest_n=self.peak_rest_force,max_rest_after_handoff_n=self.rest_after_handoff,min_pinky_forearm_clearance_mm=1000*self.min_pinky_gap,snap_row=self.snap_row,dressing_aware_fit=self.dress_fit,unstretched_snap_spacing_m=self.snap_length,skin_circumference_m=self.skin_circumference,target_snap_spacing_m=self.target_strip_length,vertices=self.flex_vertices,inner_vertices_connected_to_axle=0 if self.precut else 2,tail_free=True,precut=self.precut,
                    physical_snap=self.physical_snap,peak_material_turns=self.max_material_turns if self.physical_snap else None,
                    closest_snap_after_turn_m=self.closest_snap_after_turn,
                    measured_reel_turns_after_handoff=float(self.reel_angle/(2*np.pi)),
                    peak_reel_turns_after_handoff=float(self.peak_reel_turns),
                    terminal_shelf_peak_n=self.peak_tail_shelf_n,
                    reel_turns_since_placement=abs(self.wrap_rotation)/(2*np.pi),turns_at_snap=self.turns_at_snap,measured_snap_engagement=self.snap_engaged,longest_released_fit_s=self.longest_release,
                    terminal_grip_tab=self.tab is not None,
                    maximum_skin_force_n=self.max_skin,warnings=self.data.warning.number.tolist(),
                    worst_cross_robot_penetration_mm=1000*self.cross_depth,
                    receiver_wrist_roll_penetration_mm=1000*self.receiver_wrist_roll_depth,
                    receiver_middle_press_index_penetration_mm=1000*self.receiver_middle_press_index_depth,
                    right_middle_pair_penetration_mm=1000*self.right_middle_pair_depth,
                    worst_a_self_penetration_mm=1000*self.a_self_depth,deepest_a_self=self.deepest_a_self,worst_b_self_penetration_mm=1000*self.b_self_depth,deepest_b_self=self.deepest_b_self,worst_same_robot_interhand_penetration_mm=1000*self.interhand_depth,worst_bedside_furniture_penetration_mm=1000*self.furniture_depth,deepest_furniture=self.deepest_furniture,
                    first_cross_contact=self.first_cross_contact,deepest_cross_contact=self.deepest_cross_contact,
                    tail_trace=self.tail_trace,
                    peak_receiving_digit_loads_n=self.guide_peak.tolist(),longest_two_digit_tail_load_s=self.guide_longest,
                    longest_opposing_tail_pinch_s=self.longest_pinch,
                    deepest_receiver_core=self.deepest_receiver_core,peak_receiving_hand_core_penetration_mm=1000*self.guide_core_overlap,
                    elapsed_s=self.data.time)
