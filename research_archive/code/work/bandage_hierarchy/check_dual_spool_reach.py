"""Screen a fixed-base B-left wrist orbit with the existing two-G1 contact posture."""
import json
import mujoco
import numpy as np
from build_spool_payout import OUT, TARGET, SOURCE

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
qa,va = m.jnt_qposadr[joints],m.jnt_dofadr[joints]
neutral = d.qpos.copy()
samples = []
root = m.joint('g1_b/floating_base').qposadr[0]
approach = center[:2] - neutral[root:root+2]
approach /= np.linalg.norm(approach)
for orientation, shift in ((sign, dist) for sign in (1,-1) for dist in (0.,.08,.16,.24)):
    z = orientation*axis
    x = np.cross([0.,0.,1.], z)
    x /= np.linalg.norm(x)
    y = np.cross(z,x)
    rot = np.column_stack((x,y,z))
    wrist_offset = rot @ offset
    d.qpos[:] = neutral
    d.qpos[root:root+2] += approach*shift
    for angle in np.linspace(0,2*np.pi,49):
        target = center + .09*(x*np.cos(angle)+y*np.sin(angle)) + wrist_offset
        for _ in range(60):
            mujoco.mj_kinematics(m,d)
            mujoco.mj_comPos(m,d)
            err = target-d.xpos[wrist]
            if np.linalg.norm(err)<.001:
                break
            jac = np.zeros((3,m.nv))
            mujoco.mj_jacBody(m,d,jac,None,wrist)
            J = jac[:,va]
            step = J.T@np.linalg.solve(J@J.T+np.eye(3)*.0004,err)
            d.qpos[qa] = np.clip(d.qpos[qa]+np.clip(step,-.1,.1),*m.jnt_range[joints].T)
        mujoco.mj_forward(m,d)
        R = (rot@relative_rotation).T@d.xmat[wrist].reshape(3,3)
        penetration = 0.
        for c in d.contact:
            if min(c.geom)<0:
                continue
            names=[m.body(m.geom_bodyid[g]).name for g in c.geom]
            if any(n.startswith('g1_b/') for n in names) and any(
                    n.startswith(('g1_a/','training_')) for n in names):
                penetration=max(penetration,-c.dist)
        samples.append(dict(axis_sign=orientation,base_shift_m=shift,angle_rad=float(angle),
                            wrist_rotation_error_deg=float(np.degrees(np.arccos(np.clip((np.trace(R)-1)/2,-1,1)))),
                            b_vs_a_or_manikin_penetration_mm=float(penetration*1000),
                            wrist_error_mm=float(np.linalg.norm(target-d.xpos[wrist])*1000)))
report=dict(scope='Position-only IK, fixed robot bases, spool posture assumed, no grasp or collision verification',
            samples=samples,initial_spool_to_wrist_offset_m=offset.tolist())
(OUT/'dual_spool_orbit_reach.json').write_text(json.dumps(report,indent=2)+'\n')
for sign, shift in sorted({(s['axis_sign'],s['base_shift_m']) for s in samples}):
    errors=[s['wrist_error_mm'] for s in samples if (s['axis_sign'],s['base_shift_m'])==(sign,shift)]
    print(sign, shift, max(errors),sum(e<=3 for e in errors),len(errors))
