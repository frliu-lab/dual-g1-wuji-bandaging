"""Offline floating-base and foot-wrench audit, independent of the controller.

The 500 Hz record uses left then right forces and moments about foot_origins,
all in world axes. Each shoe has five point contacts. No independent spin
friction, tensile normal force or actuation of the floating root is assumed.
"""
from functools import lru_cache
import numpy as np
import mujoco as mj
from scipy.spatial import ConvexHull
from scipy.optimize import linprog
import wbc_model as wm


def margins(vertices, points):
    """Signed distance to the closest inward edge, in metres."""
    p = vertices[:, :2]
    edge = np.roll(p, -1, axis=0) - p
    normals = np.stack((-edge[:, 1], edge[:, 0]), axis=1)
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    if not np.all(np.sum((p.mean(0) - p) * normals, axis=1) > 0):
        raise ValueError('Expected a CCW support polygon')
    return np.min(points @ normals.T - np.sum(p * normals, axis=1), axis=1)


@lru_cache(maxsize=8)
def _cone(vertices, sides=16):
    # Rays at unit normal load, unit friction. Scaling the friction coefficient
    # by mu scales columns 0, 1 and 4. The last column is the yaw moment.
    theta = np.arange(sides) * (2 * np.pi / sides)
    tx, ty = np.tile([np.cos(theta), np.sin(theta)], len(vertices))
    x, y = np.repeat(np.asarray(vertices), sides, axis=0).T
    rays = np.stack([tx, ty, y, -x, x*ty-y*tx], axis=1)
    h = ConvexHull(rays).equations
    # Remove duplicate triangulations of coplanar facets. Keep full precision.
    h = h[np.unique(h.round(10), axis=0, return_index=True)[1]]
    # The remaining facets involve tangential load or yaw. CoP is tested
    # separately against all edges, with a strictly positive margin.
    h = h[np.linalg.norm(h[:, [0, 1, 4]], axis=1) > 1.e-9]
    return rays, h


def _friction(vertices, wrench):
    """Conservative friction requirement, including torque about the normal.

    Dividing by total Fz reduces each nonnegative conic combination of the
    contact rays to a convex combination. At fixed CoP each facet then gives
    a lower bound on mu. The friction polygon lies inside the circular cone.
    """
    key = tuple(map(tuple, vertices[:, :2]))
    rays, h = _cone(key)
    A, B = h[:, [0, 1, 4]].T, -h[:, [2, 3, 5]].T
    result = np.empty(len(wrench))
    for i in range(0, len(wrench), 512):
        w = wrench[i:i+512]
        den = w[:, [3, 4, 2]] @ B
        if np.any(den <= 0):
            raise ArithmeticError('CoP on or outside a wrench polytope facet')
        ratio = w[:, [0, 1, 5]] @ A
        ratio /= den
        result[i:i+len(w)] = ratio.max(axis=1, initial=0.)
    return result, rays


def _witness(vertices, w, rays, mu):
    # A second independent calculation at the sample with smallest reserve.
    # A nonnegative ray weight is the normal force allocated to that ray.
    cone = np.column_stack((rays[:, :2]*mu, np.ones(len(rays)),
                            rays[:, 2:4], rays[:, 4]*mu))
    sol = linprog(np.zeros(len(rays)), A_eq=cone.T, b_eq=w, bounds=(0, None),
                  method='highs')
    if not sol.success:
        return None
    forces = (cone[:, :3]*sol.x[:, None]).reshape(len(vertices), -1, 3).sum(1)
    fit = np.r_[forces.sum(0), np.cross(vertices, forces).sum(0)]
    if (np.max(np.abs(fit - w)) > 1.e-6 or
            np.any(np.linalg.norm(forces[:, :2], axis=1) > mu*forces[:, 2]+1.e-7)):
        return None
    return forces


def _foot(vertices, rotations, wrench, origins, ground_points, mu):
    # Work in the current foot axes. The five sphere bottoms lie on a plane
    # parallel to the local sole. Translate the reference for small stance tilts.
    delta = ground_points[:, 0]-origins-rotations @ vertices[0]
    f = wrench[:, :3]
    rotated = np.column_stack((f, wrench[:, 3:]-np.cross(delta, f)))
    local = np.einsum('tij,tki->tkj', rotations,
                      rotated.reshape(-1, 2, 3)).reshape(-1, 6)
    tilt = np.arccos(np.clip(rotations[:, 2, 2], -1., 1.))
    # If a sole tilts by alpha, this smaller local friction cone is still
    # contained in the prescribed vertical world friction cone.
    budget = np.tan(np.arctan(mu)-np.minimum(tilt, np.arctan(mu)))
    info = dict(min_vertical_N=float(f[:, 2].min()),
                max_vertical_N=float(f[:, 2].max()),
                peak_abs_yaw_Nm=float(abs(wrench[:, 5]).max()),
                min_cop_margin_mm=None, max_required_mu=None,
                min_mu_reserve=None, feasible=False)
    if (f[:, 2].min() <= 0 or local[:, 2].min() <= 0 or budget.min() <= 0):
        return info
    cop = local[:, [4, 3]]*[-1., 1.]/local[:, 2:3]
    margin = margins(vertices, cop)
    info.update(min_cop_margin_mm=float(margin.min()*1000),
                min_cop_index=int(margin.argmin()),
                peak_net_shear_ratio=float((np.linalg.norm(f[:, :2], axis=1)/f[:, 2]).max()))
    if margin.min() < 1.e-9:
        return info
    required, rays = _friction(vertices, local)
    reserve = budget-required
    k = int(reserve.argmin())
    info.update(max_required_mu=float(required.max()),
                min_mu_reserve=float(reserve[k]), limiting_index=k)
    if reserve[k] >= -1.e-9:
        # Leave 95% of the available reserve in the witness, when possible.
        witness_mu = required[k] + .05 * max(0., reserve[k])
        force = _witness(vertices, local[k], rays, witness_mu)
        if force is not None:
            world = force @ rotations[k].T
            moment = np.cross(ground_points[k]-origins[k], world).sum(axis=0)
            error = np.abs(np.r_[world.sum(0), moment]-wrench[k])
            info.update(limiting_point_forces_world_N=world.tolist(),
                        witness_local_mu=float(witness_mu),
                        witness_force_error_N=float(error[:3].max()),
                        witness_moment_error_Nm=float(error[3:].max()),
                        feasible=bool(error.max() < 1.e-6))
    return info


def audit(z, m=None):
    """Report checks over every recorded body sample. No simulation mutation."""
    if m is None:
        from bare import m
    q, v, motor, wrench = (np.asarray(z['body_'+key], dtype=float)
                           for key in ('q', 'v', 'motor', 'wrench'))
    n = len(q)
    if not (n > 0 and q.shape == (n, 80) and v.shape == (n, 79) and
            motor.shape == (n, 29) and wrench.shape == (n, 2, 6)):
        raise ValueError('Expected synchronized G1 / Sharpa body and wrench traces')
    initial = np.asarray(z['stance_q'] if 'stance_q' in z else q[0], dtype=float)
    if initial.shape != (80,):
        raise ValueError('Expected initial stance_q of shape (80,)')
    if not all(np.isfinite(x).all() for x in (q, v, motor, wrench, initial)):
        return {'pass': False, 'gates': {'finite': False}}
    mu = .8
    dq = wm.dv
    lower, upper = m.jnt_range[m.dof_jntid[6:]].T
    margin = np.minimum(q[:, 7:]-lower, upper-q[:, 7:]).min(axis=0)
    hand = np.setdiff1d(np.arange(6, m.nv), dq)
    fraction = np.abs(motor)/wm.torque_limits(m)
    peak, k = np.unravel_index(fraction.argmax(), fraction.shape)
    d = mj.MjData(m)
    ankles = [m.body(s+'_ankle_roll_link').id for s in ('left', 'right')]
    vertices = wm.local_soles(m)
    d.qpos[:] = initial
    mj.mj_kinematics(m, d)
    p0, o0 = wm.soles(m, d), wm.foot_origins(m, d)
    r0 = d.xmat[ankles].reshape(2, 3, 3)
    origins = np.empty((n, 2, 3))
    points = np.empty((n, 2, 5, 3))
    rotations = np.empty((n, 2, 3, 3))
    for i, row in enumerate(q):
        d.qpos[:] = row
        mj.mj_kinematics(m, d)
        origins[i] = wm.foot_origins(m, d)
        points[i] = wm.soles(m, d)
        rotations[i] = d.xmat[ankles].reshape(2, 3, 3)
    drift = np.linalg.norm(points-p0, axis=-1)
    offset = np.linalg.norm(origins-o0, axis=-1)
    cos = (np.einsum('tsij,sij->ts', rotations, r0)-1.)*.5
    angle = np.rad2deg(np.arccos(np.clip(cos, -1., 1.)))
    feet = [_foot(vertices[h], rotations[:, h], wrench[:, h],
                  origins[:, h], points[:, h], mu) for h in range(2)]
    for h, foot in enumerate(feet):
        foot.update(side=('left', 'right')[h],
                    max_origin_drift_mm=float(1000*offset[:, h].max()),
                    max_sole_drift_mm=float(1000*drift[:, h].max()),
                    max_rotation_deg=float(angle[:, h].max()))
    # Also check the combined ground-plane resultant against the full
    # two-foot standing support, using the initial static world footprint.
    plane = np.array([0., 0., p0[:, :, 2].mean()])
    initial_xy = p0.reshape(-1, 3)[:, :2]
    hull = initial_xy[ConvexHull(initial_xy).vertices]
    force = wrench[:, :, :3]
    total_m = (wrench[:, :, 3:]+np.cross(origins-plane, force)).sum(axis=1)
    total_z = force[:, :, 2].sum(axis=1)
    combined = None
    if total_z.min() > 0:
        cop = total_m[:, [1, 0]]*[-1., 1.]/total_z[:, None]
        combined = float(margins(hull, cop).min()*1000.)
    root_err = np.max(abs(np.linalg.norm(q[:, 3:7], axis=1)-1))
    gates = dict(joint_limits=margin.min() >= -1.e-8,
                 motor_limits=fraction.max() <= 1.+1.e-6,
                 root_quaternion=root_err < 1.e-6,
                 stance=max(offset.max(), drift.max()) < .0005 and angle.max() < .1,
                 support_margin=combined is not None and combined >= 1. and
                     all(f['min_cop_margin_mm'] is not None and
                         f['min_cop_margin_mm'] >= 1. for f in feet),
                 friction_and_torsion=all(f['feasible'] for f in feet))
    return dict(samples=n, mu=mu, friction_polygon_sides=16, feet=feet,
                initial_reference='stance_q' if 'stance_q' in z else 'first_sample',
                min_combined_cop_margin_mm=combined,
                min_body_margin_rad=float(margin[dq-6].min()),
                min_hand_margin_rad=float(margin[hand-6].min()),
                peak_body_speed_rad_s=float(abs(v[:, dq]).max()),
                peak_motor_fraction=float(fraction[peak, k]),
                peak_motor_index=int(peak),
                peak_motor=m.joint(m.dof_jntid[dq[k]]).name,
                max_root_norm_error=float(root_err),
                gates={k: bool(v) for k, v in gates.items()},
                **{'pass': bool(all(gates.values()))})

