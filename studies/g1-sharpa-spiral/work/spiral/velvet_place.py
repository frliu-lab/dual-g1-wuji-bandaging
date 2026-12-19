"""Smooth arm and finger targets before integration, preserving tripod pad centers."""
import numpy as np
from scipy.ndimage import gaussian_filter1d

def ease_plan(nom, clock, dt, width_ms, kinematics, *, center=23.5, start=29,
              radius=.21, joints=20):
    """kinematics returns three positions and optionally the 9 x joints Jacobian."""
    if not 0 <= width_ms <= 45:
        raise ValueError('invalid placement smoothing scale')
    if not width_ms:
        return
    if start not in (0,29) or joints not in (20,29) or radius<.105:
        raise ValueError('invalid tripod window')
    window = np.flatnonzero(np.abs(clock - center) <= radius+.21)
    if len(window) < 2:
        return
    sl = slice(start,start+joints)
    filtered = gaussian_filter1d(nom[window,sl], .001*width_ms/dt, axis=0, mode='nearest')
    u = np.clip((radius - abs(clock[window] - center))/.105, 0., 1.)
    weight = u**3 * (10 + u*(-15 + 6*u))
    for j in np.flatnonzero(weight > 0):
        q = nom[window[j]]
        goal = kinematics(q, False).copy()
        q[sl] += weight[j]*(filtered[j]-q[sl])
        for _ in range(5):
            current, jac = kinematics(q, True)
            error = (goal-current).ravel()
            if np.linalg.norm(error) < 1.e-9:
                break
            q[sl] += np.linalg.lstsq(jac, error, rcond=1.e-7)[0]
        else:
            raise ValueError('tripod projection did not converge')

