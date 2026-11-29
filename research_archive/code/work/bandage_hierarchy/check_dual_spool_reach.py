"""Screen a fixed-base B-left wrist orbit with the existing two-G1 contact posture."""
import json
import mujoco
import numpy as np
import argparse
from scipy.spatial.transform import Rotation
from scipy.optimize import lsq_linear
from build_spool_payout import OUT, TARGET, SOURCE

parser = argparse.ArgumentParser()
parser.add_argument('--pose-clearance', action='store_true')
parser.add_argument('--axial-grasp', action='store_true', help='Preserve spool centre and axis, and keep B-right wrist at its support pose')
parser.add_argument('--bounded-waist', action='store_true', help='Coordinate waist and both arms with joint bounds inside the least-squares solve')
parser.add_argument('--lateral-stance', action='store_true', help='Screen lateral foot placements around the forward stance')
parser.add_argument('--yaw-stance', action='store_true', help='Screen six standing headings at the forward stance')
parser.add_argument('--backtrack', action='store_true', help='Reject steps that increase the nonlinear tracking and penetration cost')
parser.add_argument('--guide-compliance', action='store_true', help='Test a lower wrist orientation weight on the tail-guiding hand')
parser.add_argument('--radial-corridor', action='store_true', help='Allow the spool radius to range from 75 to 140 mm while tracking orbit angle')
parser.add_argument('--place-spool',action='store_true',help='Place the rigid spool at the grasp transform and audit its collisions at every sample')
parser.add_argument('--avoid-spool',action='store_true',help='Use the grasped spool contact Jacobian during orbit planning')
parser.add_argument('--proximal-support',action='store_true',help='Use the previously screened A-left palm support near the elbow')
parser.add_argument('--entry-sweep',action='store_true',help='Compare starting phases and traversal directions at the proximal support stance')
parser.add_argument('--joint-support',action='store_true',help='Optimize A waist and arms while tracking both initial A wrist poses')
parser.add_argument('--local-layout',action='store_true',help='Screen small lateral offsets near the proximal-support orbit')
parser.add_argument('--audit-sweep',action='store_true',help='Interpolate arm joints and check the near-one-turn candidate between waypoints')
parser.add_argument('--dense-orbit',action='store_true',help='Solve at 1.875 degree intervals on the candidate orbit')
args = parser.parse_args()
if args.axial_grasp and not args.pose_clearance:
    parser.error('--axial-grasp requires --pose-clearance')
if args.bounded_waist and not args.axial_grasp:
    parser.error('--bounded-waist requires --axial-grasp')
if (args.backtrack or args.guide_compliance) and not args.bounded_waist:
    parser.error('These orbit experiments require the bounded two-arm solver')
if args.radial_corridor and not args.axial_grasp:
    parser.error('--radial-corridor requires the axial grasp')
if args.place_spool and not args.axial_grasp:
    parser.error('--place-spool requires the axial grasp')
if args.avoid_spool and not args.place_spool:
    parser.error('--avoid-spool requires --place-spool')
m = mujoco.MjModel.from_xml_path(str(TARGET))
old = mujoco.MjModel.from_xml_path(str(SOURCE))
d = mujoco.MjData(m)
seed = np.load(OUT/'joint_b_pinchtab_rrt_path.npz')['qpos'][-1]
for j in range(old.njnt):
    name = old.joint(j).name
    if not name.startswith(('g1_a/', 'g1_b/')) and name not in ('training_elbow_hinge','bandage_spool_free'):
        continue
    adr = old.jnt_qposadr[j]
    width = 7 if old.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE else 1
    dest = m.joint(name).qposadr[0]
    d.qpos[dest:dest+width] = seed[adr:adr+width]
if args.proximal_support:
    support=np.load(OUT/'joint_a_left_near_elbow_support_palm_only_candidate.npz')
    for name in support['joint_names']:
        name=str(name)
        d.qpos[m.joint(name).qposadr[0]]=support['qpos'][old.joint(name).qposadr[0]]
mujoco.mj_forward(m,d)
wrist = m.body('g1_b/wuji_left/l_wrist').id
spool = d.body('bandage_spool')
offset = spool.xmat.reshape(3,3).T @ (d.xpos[wrist]-spool.xpos)
relative_rotation = spool.xmat.reshape(3,3).T @ d.xmat[wrist].reshape(3,3)
arm = d.body('training_forearm_dynamic')
axis = arm.xmat.reshape(3,3) @ np.array([.34,-.17,-.04])
axis /= np.linalg.norm(axis)
center = d.geom('manikin_forearm').xpos.copy()
joints = [j for j in range(m.njnt) if m.joint(j).name.startswith('g1_b/left_')
          and any(s in m.joint(j).name for s in ('shoulder','elbow','wrist'))]
assert len(joints)==7
other = m.body('g1_b/wuji_right/r_wrist').id
other_pos, other_rot = d.xpos[other].copy(), d.xmat[other].reshape(3,3).copy()
if args.axial_grasp:
    joints.extend(j for j in range(m.njnt) if m.joint(j).name.startswith('g1_b/right_')
                  and any(s in m.joint(j).name for s in ('shoulder','elbow','wrist')))
qa,va = m.jnt_qposadr[joints],m.jnt_dofadr[joints]
if args.bounded_waist:
    joints.extend(j for j in range(m.njnt) if m.joint(j).name.startswith('g1_b/waist_'))
    qa,va = m.jnt_qposadr[joints],m.jnt_dofadr[joints]
if args.joint_support and not args.bounded_waist:
    parser.error('--joint-support needs --bounded-waist')
support_targets={}
if args.joint_support:
    joints.extend(j for j in range(m.njnt) if m.joint(j).name.startswith('g1_a/') and any(
        token in m.joint(j).name for token in ('shoulder','elbow','waist_','wrist_roll_joint','wrist_pitch_joint','wrist_yaw_joint')))
    qa,va=m.jnt_qposadr[joints],m.jnt_dofadr[joints]
    for name in ('g1_a/wuji_left/l_wrist','g1_a/wuji_right/r_wrist'):
        bid=m.body(name).id
        support_targets[bid]=(d.xpos[bid].copy(),d.xmat[bid].reshape(3,3).copy())
neutral = d.qpos.copy()
samples = []
root = m.joint('g1_b/floating_base').qposadr[0]
approach = center[:2] - neutral[root:root+2]
approach /= np.linalg.norm(approach)
stances = [(sign, dist, 0.) for sign in (1,-1) for dist in (0.,.08,.16,.24)]
if args.lateral_stance:
    stances = [(-1,.16,side) for side in (-.20,-.12,-.06,.06,.12,.20)]
placements = [(sign,dist,side,0) for sign,dist,side in stances]
if args.yaw_stance:
    placements = [(-1,.16,0.,yaw) for yaw in (-90,-60,-30,30,60,90)]
routes=[(*p,0,1) for p in placements]
if args.entry_sweep:
    routes=[(1,0.,0.,0,start,direction) for start in (0,90,180,270) for direction in (-1,1)]
if args.local_layout:
    routes=[(1,dist,side,0,90,1) for dist in (-.04,.04) for side in (-.08,-.04,.04,.08)]
if args.audit_sweep:
    if not args.avoid_spool:
        parser.error('--audit-sweep requires --avoid-spool')
    routes=[(1,-.04,.04,0,90,1)]
sweep=[]
for orientation, shift, lateral, yaw, start, direction in routes:
    z = orientation*axis
    x = np.cross([0.,0.,1.], z)
    x /= np.linalg.norm(x)
    y = np.cross(z,x)
    rot = np.column_stack((x,y,z))
    wrist_offset = rot @ offset
    d.qpos[:] = neutral
    d.qpos[root:root+2] += approach*shift
    d.qpos[root:root+2] += np.array([-approach[1],approach[0]])*lateral
    if yaw:
        base_rotation=Rotation.from_quat(np.roll(neutral[root+3:root+7],-1))
        d.qpos[root+3:root+7]=np.roll((Rotation.from_euler('z',yaw,degrees=True)*base_rotation).as_quat(),1)
    previous=None
    for angle in np.deg2rad(start)+direction*np.linspace(0,2*np.pi,193 if args.dense_orbit else 49):
        target = center + .09*(x*np.cos(angle)+y*np.sin(angle)) + wrist_offset
        accepted_cost = np.inf
        accepted_q = d.qpos[qa].copy()
        trials = 0
        for _ in range(60):
            mujoco.mj_kinematics(m,d)
            mujoco.mj_comPos(m,d)
            err = target-d.xpos[wrist]
            if not args.pose_clearance and np.linalg.norm(err)<.001:
                break
            jac = np.zeros((3,m.nv))
            angular = np.zeros_like(jac)
            mujoco.mj_jacBody(m,d,jac,angular,wrist)
            J = jac[:,va]
            if args.pose_clearance:
                angular_error = Rotation.from_matrix(rot@relative_rotation@d.xmat[wrist].reshape(3,3).T).as_rotvec()
                J = np.vstack((J,.10*angular[:,va]))
                err = np.r_[err,.10*angular_error]
                if args.axial_grasp:
                    S = d.xmat[wrist].reshape(3,3)@relative_rotation.T
                    lever = S@offset
                    inferred = d.xpos[wrist]-lever
                    radial = x*np.cos(angle)+y*np.sin(angle)
                    desired_radius = np.clip(radial@(inferred-center),.075,.14) if args.radial_corridor else .09
                    spool_err = center+desired_radius*radial-inferred
                    spin = angular[:,va]
                    J = np.vstack((jac[:,va]-np.cross(spin.T,lever).T,
                                   .12*np.cross(spin.T,S[:,2]).T))
                    err = np.r_[spool_err,.12*(z-S[:,2])]
                    mujoco.mj_jacBody(m,d,jac,angular,other)
                    guide_weight = .025 if args.guide_compliance else .1
                    J = np.vstack((J,jac[:,va],guide_weight*angular[:,va]))
                    err = np.r_[err,other_pos-d.xpos[other],
                                guide_weight*Rotation.from_matrix(other_rot@d.xmat[other].reshape(3,3).T).as_rotvec()]
                if args.avoid_spool:
                    adr=m.joint('bandage_spool_free').qposadr[0]
                    d.qpos[adr:adr+3]=inferred
                    d.qpos[adr+3:adr+7]=np.roll(Rotation.from_matrix(S).as_quat(),1)
                    mujoco.mj_kinematics(m,d)
                    mujoco.mj_comPos(m,d)
                mujoco.mj_collision(m,d)
                for bid,(pos,orient) in support_targets.items():
                    mujoco.mj_jacBody(m,d,jac,angular,bid)
                    J=np.vstack((J,3*jac[:,va],.24*angular[:,va]))
                    err=np.r_[err,3*(pos-d.xpos[bid]),.24*Rotation.from_matrix(orient@d.xmat[bid].reshape(3,3).T).as_rotvec()]
                rows, gaps = [], []
                for c in d.contact:
                    if min(c.geom)<0 or c.dist>=0:
                        continue
                    bodies = m.geom_bodyid[c.geom]
                    names = [m.body(b).name for b in bodies]
                    spool_collision=args.avoid_spool and any(n in ('bandage_spool','payout_drum') for n in names) and any(
                        n.startswith(('training_','g1_a/','g1_b/')) and not n.startswith('g1_b/wuji_left/') for n in names)
                    if not spool_collision and not (any(n.startswith('g1_b/') for n in names) and
                            any(n.startswith(('training_','g1_a/')) for n in names)):
                        continue
                    if spool_collision:
                        bodies=[wrist if n in ('bandage_spool','payout_drum') else b for n,b in zip(names,bodies)]
                    j1,j2 = np.zeros_like(jac),np.zeros_like(jac)
                    mujoco.mj_jac(m,d,j1,None,c.pos,bodies[0])
                    mujoco.mj_jac(m,d,j2,None,c.pos,bodies[1])
                    row = c.frame[:3]@(j2-j1)[:,va]
                    if np.linalg.norm(row)>.0001:
                        rows.append(3*row)
                        gaps.append(3*(.001-c.dist))
                if rows:
                    J = np.vstack((J,rows))
                    err = np.r_[err,gaps]
            if args.bounded_waist:
                if args.backtrack:
                    cost = float(err@err)
                    if cost > accepted_cost:
                        trials += 1
                        if trials >= 8:
                            break
                        d.qpos[qa] = .5*(d.qpos[qa]+accepted_q)
                        continue
                    accepted_cost,accepted_q,trials = cost,d.qpos[qa].copy(),0
                lower, upper = m.jnt_range[joints].T-d.qpos[qa]
                step = lsq_linear(np.vstack((J,.02*np.eye(len(va)))),
                                  np.r_[err,np.zeros(len(va))],
                                  bounds=(np.maximum(lower,-.1),np.minimum(upper,.1)),
                                  method='bvls').x
                if np.max(np.abs(step)) < 1.e-5:
                    break
            else:
                step = np.linalg.solve(J.T@J+np.eye(len(va))*.0004,J.T@err)
            d.qpos[qa] = np.clip(d.qpos[qa]+np.clip(step,-.1,.1),*m.jnt_range[joints].T)
        if args.backtrack:
            d.qpos[qa] = accepted_q
        mujoco.mj_forward(m,d)
        R = (rot@relative_rotation).T@d.xmat[wrist].reshape(3,3)
        penetration = 0.
        worst_pair = []
        for c in d.contact:
            if min(c.geom)<0:
                continue
            names=[m.body(m.geom_bodyid[g]).name for g in c.geom]
            if any(n.startswith('g1_b/') for n in names) and any(
                    n.startswith(('g1_a/','training_')) for n in names):
                if -c.dist > penetration:
                    penetration,worst_pair = -c.dist,names
        S = d.xmat[wrist].reshape(3,3)@relative_rotation.T
        spool_vector=d.xpos[wrist]-S@offset-center
        spool_pen=0.
        spool_pair=[]
        if args.place_spool:
            adr=m.joint('bandage_spool_free').qposadr[0]
            saved=d.qpos[adr:adr+7].copy()
            d.qpos[adr:adr+3]=center+spool_vector
            d.qpos[adr+3:adr+7]=np.roll(Rotation.from_matrix(S).as_quat(),1)
            mujoco.mj_forward(m,d)
            for c in d.contact:
                if min(c.geom)<0: continue
                pair=[m.body(m.geom_bodyid[g]).name for g in c.geom]
                if any(n in ('bandage_spool','payout_drum') for n in pair) and any(
                    n.startswith(('training_','g1_a/','g1_b/')) and not n.startswith('g1_b/wuji_left/') for n in pair):
                    if -c.dist>spool_pen: spool_pen,spool_pair=-c.dist,pair
            d.qpos[adr:adr+7]=saved
            mujoco.mj_forward(m,d)
        radial=x*np.cos(angle)+y*np.sin(angle)
        projected=np.clip(radial@spool_vector,.075,.14)*radial
        if args.audit_sweep:
            end=d.qpos.copy()
            for fraction in (np.linspace(.05,1.,20) if previous is not None else [1.]):
                d.qpos[qa]=end[qa] if previous is None else previous[qa]+fraction*(end[qa]-previous[qa])
                mujoco.mj_kinematics(m,d)
                grip_rotation=d.xmat[wrist].reshape(3,3)@relative_rotation.T
                pos=d.xpos[wrist]-grip_rotation@offset
                d.qpos[adr:adr+7]=np.r_[pos,np.roll(Rotation.from_matrix(grip_rotation).as_quat(),1)]
                mujoco.mj_forward(m,d)
                depth=0.; pair=[]
                for c in d.contact:
                    if min(c.geom)<0 or c.dist>=-depth: continue
                    names=[m.body(m.geom_bodyid[g]).name for g in c.geom]
                    spool_cross=any(n in ('bandage_spool','payout_drum') for n in names) and any(
                        n.startswith(('training_','g1_a/','g1_b/')) and not n.startswith('g1_b/wuji_left/') for n in names)
                    robot_cross=any(n.startswith('g1_b/') for n in names) and any(n.startswith(('training_','g1_a/')) for n in names)
                    if spool_cross or robot_cross:
                        depth,pair=-c.dist,names
                v=pos-center
                sweep.append(dict(spool_angle=float(np.arctan2(y@v,x@v)),max_pen_mm=float(depth*1000),pair=pair,
                                  position_m=pos.tolist(),q_rad=d.qpos[qa].tolist()))
            d.qpos[:]=end
            mujoco.mj_forward(m,d)
            previous=end
        samples.append(dict(axis_sign=orientation,base_shift_m=shift,base_lateral_m=lateral,base_yaw_deg=yaw,angle_rad=float(angle),
                            entry_deg=start, direction=direction,
                            spool_polar_angle_rad=float(np.arctan2(y@spool_vector,x@spool_vector)),
                            spool_orbit_radius_mm=float(1000*np.hypot(x@spool_vector,y@spool_vector)),
                            spool_axial_offset_mm=float(1000*z@spool_vector),
                            placed_spool_penetration_mm=1000*spool_pen if args.place_spool else None,
                            placed_spool_worst_pair=spool_pair if args.place_spool else None,
                            spool_corridor_error_mm=float(1000*np.linalg.norm(spool_vector-projected)),
                            inferred_spool_error_mm=float(1000*np.linalg.norm(target-wrist_offset-d.xpos[wrist]+S@offset)),
                            spool_axis_error_deg=float(np.degrees(np.arccos(np.clip(z@S[:,2],-1,1)))),
                            other_wrist_drift_mm=float(1000*np.linalg.norm(other_pos-d.xpos[other])),
                            worst_pair=worst_pair,
                            support_wrist_errors_mm={m.body(b).name:float(1000*np.linalg.norm(pos-d.xpos[b])) for b,(pos,_) in support_targets.items()},
                            guide_rotation_error_deg=float(np.degrees(Rotation.from_matrix(other_rot@d.xmat[other].reshape(3,3).T).magnitude())),
                            wrist_rotation_error_deg=float(np.degrees(np.arccos(np.clip((np.trace(R)-1)/2,-1,1)))),
                            b_vs_a_or_manikin_penetration_mm=float(penetration*1000),
                            wrist_error_mm=float(np.linalg.norm(target-d.xpos[wrist])*1000)))
report=dict(scope='Position-only IK, fixed robot bases, spool posture assumed, no grasp or collision verification',
            samples=samples,initial_spool_to_wrist_offset_m=offset.tolist())
if args.pose_clearance:
    report['scope']='Fixed-base B-left arm pose IK with active contact separation, kinematic waypoints only'
filename = 'dual_spool_pose_clearance.json' if args.pose_clearance else 'dual_spool_orbit_reach.json'
if args.axial_grasp:
    filename = 'dual_spool_axial_two_arm_clearance.json'
if args.bounded_waist:
    filename = 'dual_spool_bounded_waist_clearance.json'
if args.lateral_stance:
    filename = filename.replace('.json','_lateral.json')
if args.yaw_stance:
    filename = filename.replace('.json','_yaw.json')
if args.backtrack:
    filename = filename.replace('.json','_backtrack.json')
if args.guide_compliance:
    filename = filename.replace('.json','_guide.json')
if args.radial_corridor:
    filename = filename.replace('.json','_corridor.json')
if args.place_spool:
    filename = filename.replace('.json','_placed.json')
if args.avoid_spool:
    filename = filename.replace('.json','_avoid.json')
if args.proximal_support:
    filename = filename.replace('.json','_proximal.json')
if args.entry_sweep:
    filename = filename.replace('.json','_entries.json')
if args.joint_support:
    filename = filename.replace('.json','_joint.json')
if args.local_layout:
    filename = filename.replace('.json','_local.json')
if args.audit_sweep:
    report['interpolation_samples']=sweep
    report['joint_names']=[m.joint(j).name for j in joints]
    filename=filename.replace('.json','_swept.json')
if args.dense_orbit:
    filename=filename.replace('.json','_dense.json')
(OUT/filename).write_text(json.dumps(report,indent=2)+'\n')
for sign, shift in sorted({(s['axis_sign'],s['base_shift_m']) for s in samples}):
    errors=[s['wrist_error_mm'] for s in samples if (s['axis_sign'],s['base_shift_m'])==(sign,shift)]
    print(sign, shift, max(errors),sum(e<=3 for e in errors),len(errors))
