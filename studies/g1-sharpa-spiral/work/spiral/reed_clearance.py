"""Bias the nominal left wrist outwards while keeping all three planned contacts."""
import numpy as np
from scipy.interpolate import CubicSpline
from settle_plan import quintic


def prepare(nom, t, dt, ctrl, tripod, distance_gradient):
    mm = ctrl.wrist_space
    if not mm or t[-1] < 20.:
        return
    if not 0. < mm <= .65:
        raise ValueError('wrist clearance in mm')
    # Estimate a single normal near maximum torso proximity. Avoid injecting
    # triangle-by-triangle changes of the collision normal into the motor law.
    k = int(np.argmin(abs(t-20.664)))
    tripod(nom[k], True)
    grad = distance_gradient()
    weights = np.ones(20)
    weights[7:9] = 0.  # leave both thumb CMC angles alone
    grid = np.arange(0, len(t), round(.008/dt))
    i = grid[(t[grid] >= 20.) & (t[grid] <= 21.4)]
    if len(i) < 5:
        raise ValueError('incomplete shear reference')
    phase = t[i]
    offset = .001*mm*quintic((phase-20.12)/.35)*quintic((21.27-phase)/.40)
    corrections = np.zeros((len(i),20))
    for n in np.flatnonzero(offset):
        q = nom[i[n]].copy()
        original = tripod(q, False).copy()
        for _ in range(5):
            actual, J = tripod(q, True)
            error = np.r_[(original-actual).ravel(), offset[n]-grad@corrections[n]]
            if abs(error).max() < 1.e-11:
                break
            step = weights*np.linalg.lstsq(np.vstack((J, grad))*weights, error, rcond=1.e-8)[0]
            corrections[n] += step
            q[29:49] += step
        else:
            raise ValueError('wrist reference did not converge')
    if abs(corrections).max() > .012:
        raise ValueError('excessive wrist adjustment')
    inside = (t>=phase[0]) & (t<=phase[-1])
    nom[inside,29:49] += CubicSpline(phase, corrections, bc_type='clamped')(t[inside])
