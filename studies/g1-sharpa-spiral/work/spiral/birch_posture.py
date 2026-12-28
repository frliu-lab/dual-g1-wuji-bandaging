"""Coordinate the G1 trunk, legs and wrists during set-down and recovery."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

import cedar_posture as wrist
import willow_posture as prior
from cedar_posture import ramp


def posture(t, reach, sway, wrap=0., finish=0., flow=0., balance=0.,
            bridge=0., dip=0., follow=0., pickup=0.):
    """Local pelvis XYZ and roll, waist yaw, roll and pitch, in m and rad."""
    t = np.asarray(t)
    p = prior.posture(t, reach, sway, wrap, finish, flow, balance, bridge, dip)
    def pulse(start, apex, end):
        return ramp((t-start)/(apex-start))*ramp((end-t)/(end-apex))

    if pickup:
        # The first grasp loads the left hand at about 1.5 s. Shift
        # towards it, then across as the fingertips carry the reel inward.
        # Release this counter-roll exactly when the winding yaw begins.
        lead = np.deg2rad(pickup*(2.5*pulse(0., 1.55, 3.61)
                                  - 1.12*pulse(2.35, 3.45, 4.55)))
        p[:, 1] += .035*np.sin(lead)
        p[:, 2] += .035*(1.-np.cos(lead))
        p[:, 3] += lead
        p[:, 5] -= lead
    if not follow:
        return p

    # Ease the initial reversal and remove the half-second pause while
    # the hands separate. Blend in the new weight transfer in command space.
    old = (ramp((t-21.15)/1.75)*ramp((25.4-t)/1.95)
           - .5*ramp((t-21.)/.65)*ramp((22.70-t)/.98))
    transfer = pulse(21.15, 23.04, 25.4) - .36*pulse(21., 21.67, 22.75)
    # Follow the departing right arm. Waist yaw is zero on this last
    # interval, so counter-rotation preserves both shoulder frames exactly.
    withdraw = pulse(28.82, 29.85, 31.85)
    roll = np.deg2rad(follow*(3.8*sway*(transfer-old) - 1.32*withdraw))
    p[:, 1] += .035*(np.sin(p[:, 3]+roll)-np.sin(p[:, 3]))
    p[:, 2] += .035*(np.cos(p[:, 3])-np.cos(p[:, 3]+roll))
    p[:, 3] += roll
    p[:, 5] -= roll

    # Turn with the shears first, then lean into the two-handed set-down.
    # The pelvis retracts as the knees bend to keep shoulder reach bounded.
    lower = follow*pulse(21.48, 23.98, 25.4)
    pitch = np.deg2rad(2.6*lower)
    p[:, 0] -= .230*np.sin(pitch)
    p[:, 2] += .238*(1.-np.cos(pitch)) - .003*lower
    p[:, 4] -= np.deg2rad(1.35*follow*pulse(21.50, 22.90, 24.80))
    p[:, 6] += pitch
    return p


def prepare(drive, m, ctrl, arm_ids):
    """Plan in the same shoulder frame for tool pickup, cutting and set-down."""
    pickup = getattr(ctrl, 'body_pickup', 0.)
    if not ctrl.body_follow and not pickup:
        return prior.prepare(drive, m, ctrl, arm_ids)
    nominal = drive.nom
    wrist.prepare(drive, m, ctrl, arm_ids)
    dt = drive.dt
    t = np.arange(len(nominal))*dt-.12
    pose = posture(t, ctrl.body_reach, ctrl.body_sway, ctrl.body_wrap, ctrl.body_finish,
                   ctrl.body_flow, ctrl.body_balance, ctrl.body_bridge, ctrl.body_dip,
                   ctrl.body_follow, pickup)
    velocity = np.diff(pose, axis=0, prepend=pose[:1])/dt
    acc = np.diff(velocity, axis=0, append=velocity[-1:])/dt
    k = drive.controller.posture
    drive.controller.posture_ff = acc+1.85*k*velocity+k*k*pose

    # Keep the original winding and final press IK. Recompute both arms
    # through the tool return, matching nominal wrist pose at every knot.
    start, stop = (round((s+.12)/dt) for s in (15.66, 25.42))
    knots = np.arange(start, stop+1, round(.01/dt))
    targets = pose[knots].copy()
    targets[(t[knots] <= 15.70) | (t[knots] >= 25.4)] = 0.
    initial = drive.controller.initial
    shift = wrist.compensate(m, initial, arm_ids, nominal[knots], targets)
    if ctrl.body_smooth:
        seed = gaussian_filter1d(shift, ctrl.body_smooth*.1, axis=0)
        shift = wrist.compensate(m, initial, arm_ids, nominal[knots], targets, seeds=seed)
    use = slice(start, stop)
    drive.arm_shift[use] = CubicSpline(t[knots], shift, bc_type='clamped')(t[use])
    if ctrl.body_map:
        maps = wrist.transfer_map(m, initial, arm_ids, nominal[knots], shift, targets)
        extra = ctrl.body_map*CubicSpline(t[knots], maps, bc_type='clamped')(t[use])
        blank = np.zeros((start-drive.feedback_stop, 2, 7, 7))
        drive.feedback_map = np.concatenate([drive.feedback_map, blank, extra])
        drive.feedback_stop = stop
    drive.nom = nominal + drive.arm_shift
    drive.vel = np.diff(drive.nom, axis=0, prepend=drive.nom[:1])/dt
    drive.acc = np.diff(drive.vel, axis=0, append=drive.vel[-1:])/dt
