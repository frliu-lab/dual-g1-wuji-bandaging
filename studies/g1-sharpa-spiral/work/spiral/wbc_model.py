"""Stance, actuation and finite sole geometry for the G1/Sharpa free base.

The existing scene carries one free root. No body is welded and no robot
joint is changed except by the explicit initial-state function below.
"""
from functools import lru_cache
import mujoco as mj
import numpy as np


# G1 vector order: L leg, R leg, waist, R arm, L arm. The two 22-DOF
# hands are addressed separately by finger_dynamics.
dv = np.r_[6:21, 50:57, 21:28]
dv.flags.writeable = False


def torque_limits(m, dv=dv):
    """Positive effort caps in Nm from the main G1 XML, indexed by DOF."""
    j = m.dof_jntid[dv]
    low, high = m.jnt_actfrcrange[j].T
    if np.any(low >= 0) or np.any(high <= 0):
        raise ValueError("Expected two-sided XML effort limits for each G1 motor")
    return np.minimum(-low, high)


def armatures(m):
    """Optional reflected-inertia estimates in dv order, in kg m^2.

    The retargeting asset has no body motor inertias. Hip, knee, waist
    yaw/roll, shoulder and elbow use the local Holosoma g1_29dof_spherehand
    values. For the remaining joints, assume .0103 for ankles and waist
    pitch and .003597 for wrists. Retain any explicit nonzero model value.
    """
    leg = [.0103, .0251, .0103, .0251, .0103, .0103]
    estimates = np.array(leg * 2 + [.0103] * 3 + [.003597] * 14)
    return np.where(m.dof_armature[dv] > 0., m.dof_armature[dv], estimates)


@lru_cache(maxsize=4)
def _feet(m):
    legs = ('left', 'right')
    ankle = np.array([m.body(side + '_ankle_roll_link').id for side in legs])
    # Counterclockwise order from the medial or lateral heel corner.
    spheres = np.array([[m.geom(f'{s}_ankle_roll_sphere_{i}_link').id
                         for i in (1, 2, 4, 5, 3)] for s in legs])
    child = m.geom_bodyid[spheres]
    if (np.any(m.body_parentid[child] != ankle[:, None]) or
            np.any(m.geom_type[spheres] != mj.mjtGeom.mjGEOM_SPHERE) or
            np.any(m.geom_pos[spheres] != 0)):
        raise ValueError("Unexpected G1 foot sphere layout")
    radius = m.geom_size[spheres, 0]
    height = radius - m.body_pos[child, 2]
    if not np.allclose(height, height[0, 0], atol=1e-8):
        raise ValueError("Inconsistent foot contact plane")
    return ankle, child, radius, float(height[0, 0])


def stance(m, d, knee=.38):
    """Initialize both legs at rest. Preserve the caller's arm and hand state.

    The table, torso and forearm coordinates match the upper-body study.
    The return value gives the stationary plane height for the chosen bend.
    Call only once, before the dynamic rollout.
    """
    if m.nv != 79 or m.nq != 80 or m.jnt_type[0] != mj.mjtJoint.mjJNT_FREE:
        raise ValueError("Expected one floating G1 and two Sharpa Wave hands")
    q = np.tile([-.5 * knee, 0., 0., knee, -.5 * knee, 0.], 2)
    limits = m.jnt_range[m.dof_jntid[6:18]]
    if not np.all((limits[:, 0] <= q) & (q <= limits[:, 1])):
        raise ValueError("Stance is outside leg joint limits")
    d.qpos[:7] = [0., 0., .79, 1., 0., 0., 0.]
    d.qpos[7:19] = q
    d.qpos[19:22] = 0.
    d.qvel[:21] = 0.
    mj.mj_kinematics(m, d)
    mj.mj_comPos(m, d)
    z = soles(m, d)[:, :, 2]
    if np.ptp(z) > 1.e-7:
        raise ValueError("Initial sole points are not coplanar")
    return float(z.mean())


def soles(m, d):
    """World support vertices, array (2,5,3) left then right, CCW in XY.

    Requires mj_kinematics. The five sphere bottoms per foot describe
    point support. The convex hull of the visual foot mesh is excluded.
    """
    _, child, radius, _ = _feet(m)
    p = d.xpos[child]
    p[:, :, 2] -= radius
    return p


def foot_origins(m, d):
    """World coordinates of each wrench reference, below its roll joint."""
    ankle, _, _, height = _feet(m)
    return d.xpos[ankle] - height * d.xmat[ankle, 2::3]


def local_soles(m):
    """Local support vertices relative to foot_origins, shape (2,5,3)."""
    child = _feet(m)[1]
    p = m.body_pos[child]
    p[:, :, 2] = 0.
    return p


def foot_jac(m, d, derivative=False):
    """Map qvel to [vL, omegaL, vR, omegaR] at foot_origins, in world axes.

    Call mj_kinematics and mj_comPos after each pose change. The optional
    time derivative also requires mj_comVel with the current qvel.
    """
    ankle = _feet(m)[0]
    origins = foot_origins(m, d)
    J = np.empty((12, m.nv))
    jacobian = mj.mj_jacDot if derivative else mj.mj_jac
    for i in (0, 1):
        k = 6 * i
        jacobian(m, d, J[k:k + 3], J[k + 3:k + 6], origins[i], ankle[i])
    return J

