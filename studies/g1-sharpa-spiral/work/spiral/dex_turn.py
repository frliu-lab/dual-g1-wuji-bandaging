"""One-pose feasibility check for a change of contact azimuth on a free roll.

This is an IK proposal on the recorded poses, not a simulation result. All
distances use the original cloth at that instant. The held roll and all finger
joint angles stay at their recorded or fitted values during this calculation.
"""
import argparse
import json

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

import hand_tool
import hand_shell

ARM = ('left_shoulder_pitch_joint', 'left_shoulder_roll_joint',
       'left_shoulder_yaw_joint', 'left_elbow_joint', 'left_wrist_roll_joint',
       'left_wrist_pitch_joint', 'left_wrist_yaw_joint')


def solve_turn(m, d, X, axis, degrees):
    """Return seven left-arm offsets in rad for a palm rotation about the roll.

    The input d.qpos must already include the current torso, arm and hand pose.
    The solve uses a private MjData. This function does not change d or check
    collision feasibility. Use assess() for an example with the collision test.
    """
    data = mj.MjData(m)
    data.qpos[:] = d.qpos
    mj.mj_kinematics(m, data)
    bid = m.body('left_wrist_yaw_link').id
    joints = [m.joint(name).id for name in ARM]
    qids, vids = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
    y0 = data.qpos[qids].copy()
    R = Rotation.from_rotvec(np.deg2rad(degrees)*axis).as_matrix()
    target_position = R @ (data.xpos[bid] - X) + X
    target_R = R @ data.xmat[bid].reshape(3, 3)
    J = np.empty((6, m.nv))

    def residual(q):
        data.qpos[qids] = q
        mj.mj_kinematics(m, data)
        dr = Rotation.from_matrix(data.xmat[bid].reshape(3, 3) @ target_R.T).as_rotvec()
        return np.r_[data.xpos[bid]-target_position, .14*dr, .00002*(q-y0)]

    def jac(q):
        residual(q)
        mj.mj_comPos(m, data)
        mj.mj_jacBody(m, data, J[:3], J[3:], bid)
        return np.vstack((J[:3, vids], .14*J[3:, vids], np.eye(7)*.00002))

    lo, hi = m.jnt_range[joints].T
    result = least_squares(residual, y0, jac=jac, bounds=(lo+.001, hi-.001),
                           ftol=1.e-10, xtol=1.e-10, gtol=1.e-12, max_nfev=100)
    if np.linalg.norm(result.fun[:6]) > 1.e-5:
        raise ValueError(f'Wrist target infeasible at {degrees} degrees')
    return result.x - y0


def assess(z, shape, sec=16., degrees=14., grid=10):
    from dex_fit import m, d, settools, physical, tips, label, check, lo, hi
    i = round(sec*25)
    if not 13.56 <= i/25 <= 22.:
        raise ValueError('Choose a time in 13.56–22.00 s')
    j, k = i*20, i*4
    X, axis = z['x'][j], z['axis'][j]
    q = shape[i].copy()
    d.qpos[:] = z['body_q'][j]
    settools(m, d, z['tool'][j])
    physical(q, X, axis)
    before = tips()[1].copy()
    dq = solve_turn(m, d, X, axis, degrees)
    q[29:36] += dq
    physical(q, X, axis)
    R = Rotation.from_rotvec(np.deg2rad(degrees)*axis).as_matrix()
    target = (before-X) @ R.T + X
    error = np.linalg.norm(target - tips()[1], axis=1).max()
    margin = np.minimum(q[29:36]-lo[29:36], hi[29:36]-q[29:36]).min()
    left = {b for b in range(m.nbody) if m.body(b).name.startswith('left_')}
    contacts = [(float(c.dist*1000), label(c.geom[0]), label(c.geom[1]))
                for c in d.contact if check(c) and any(m.geom_bodyid[g] in left for g in c.geom)]
    visible = [(float(gap*1000), name, target_name)
               for name, body, target_name, p, n, gap in hand_shell.closest(m,d,X,axis)
               if body in left]
    cloth = [(float(gap*1000), m.geom(g).name, row, col)
             for g,gap,row,col,_,_ in hand_tool.fabric(
                 m,d,z['web'][k],z['rows'][k],z['logkey'][j,2],'left',grid,True)]
    return dict(elapsed_s=i/25, angle_deg=degrees, left_arm_delta_rad=dq.tolist(),
                arm_joint_margin_rad=float(margin), max_pad_error_mm=float(1000*error),
                rigid_mm=min(contacts, default=None), shell_mm=min(visible, default=None),
                cloth_below_2mm=min(cloth, default=None))


if __name__ == '__main__':
    from dex_fit import D, work
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--time', nargs='+', type=float, default=[16.])
    parser.add_argument('--angle', nargs='+', type=float, default=[14.])
    parser.add_argument('--grid', type=int, default=10)
    args = parser.parse_args()
    with np.load(work/'main.npz') as data:
        z = {key:data[key] for key in ['x','axis','body_q','tool','web','rows','logkey']}
    shape = np.load(D/'second.npz')['q']
    for sec in args.time:
        for deg in args.angle:
            print(json.dumps(assess(z,shape,sec,deg,args.grid)))

