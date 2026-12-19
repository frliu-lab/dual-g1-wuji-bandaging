"""Ease the left arm and tripod reference before integration, preserving pad centers."""
import numpy as np
from scipy.ndimage import gaussian_filter1d

def ease_plan(nom, clock, dt, width_ms, kinematics):
    """kinematics returns three positions and optionally the 9 x 20 Jacobian."""
    if not 0 <= width_ms <= 45:
        raise ValueError('invalid placement smoothing scale')
    if not width_ms:
        return
    window = np.flatnonzero(np.abs(clock - 23.5) <= .42)
    if len(window) < 2:
        return
    sl = slice(29,49)
    filtered = gaussian_filter1d(nom[window,sl], .001*width_ms/dt, axis=0, mode='nearest')
    u = np.clip((.21 - abs(clock[window] - 23.5))/.105, 0., 1.)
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

