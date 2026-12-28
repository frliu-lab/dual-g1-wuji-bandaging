"""Continue weight transfer from winding through tool pickup and cutting."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
import cedar_posture as prior


def posture(t, reach, sway, wrap=0., finish=0., flow=0., balance=0., bridge=0., dip=0.):
    """Return pelvis translation and roll, then waist yaw, roll and pitch."""
    t = np.asarray(t)
    p = prior.posture(t,reach,sway,wrap,finish,flow,balance)
    if not bridge:
        return p

    def pulse(start, peak, end):
        return prior.ramp((t-start)/(peak-start))*prior.ramp((end-t)/(end-peak))

    # Unweight the left side as the right hand travels to the table.
    # Shift back as the closed fingers lift the tool, then follow it inward.
    load = (2.8*pulse(13.85,16.75,19.20) + .85*pulse(15.15,17.28,18.30)
            + 1.95*pulse(18.00,19.25,21.5))
    roll = np.deg2rad(-bridge*load)
    p[:,1] += .035*(np.sin(p[:,3]+roll)-np.sin(p[:,3]))
    p[:,2] += .035*(np.cos(p[:,3])-np.cos(p[:,3]+roll))
    p[:,3] += roll
    p[:,5] -= roll

    if dip:
        grasp = pulse(15.70,16.92,18.68)
        bring = pulse(17.72,19.34,21.35)
        pitch = np.deg2rad(dip*(2.45*grasp+1.35*bring))
        p[:,0] -= .230*np.sin(pitch)
        p[:,2] += .238*(1.-np.cos(pitch)) - dip*(.004*grasp+.002*bring)
        p[:,4] -= np.deg2rad(dip*(1.10*grasp+1.35*bring))
        p[:,6] += pitch
    return p


def prepare(drive,m,ctrl,arm_ids):
    """The same wrist-target and floating-base law at both time steps."""
    nominal = drive.nom
    prior.prepare(drive,m,ctrl,arm_ids)
    dt = drive.dt
    t = np.arange(len(nominal))*dt-.12
    pose = posture(t,ctrl.body_reach,ctrl.body_sway,ctrl.body_wrap,ctrl.body_finish,
                   ctrl.body_flow,ctrl.body_balance,ctrl.body_bridge,ctrl.body_dip)
    v = np.diff(pose,axis=0,prepend=pose[:1])/dt
    a = np.diff(v,axis=0,append=v[-1:])/dt
    k = drive.controller.posture
    drive.controller.posture_ff = a+1.85*k*v+k*k*pose
    if not ctrl.body_dip:
        return

    # A pure lumbar counter-rotation needs no arm correction. When the
    # trunk also bends, solve each wrist in the altered shoulder frame.
    start,stop = (round((s+.12)/dt) for s in (15.66,21.40))
    knots = np.arange(start,stop+1,round(.01/dt))
    targets = pose[knots].copy()
    targets[(t[knots]<=15.70)|(t[knots]>=21.35)] = 0.
    initial = drive.controller.initial
    shift = prior.compensate(m,initial,arm_ids,nominal[knots],targets)
    if ctrl.body_smooth:
        seed = gaussian_filter1d(shift,ctrl.body_smooth*.1,axis=0)
        shift = prior.compensate(m,initial,arm_ids,nominal[knots],targets,seeds=seed)
    use = slice(start,stop)
    drive.arm_shift[use] = CubicSpline(t[knots],shift,bc_type='clamped')(t[use])
    if ctrl.body_map:
        maps = prior.transfer_map(m,initial,arm_ids,nominal[knots],shift,targets)
        extra = ctrl.body_map*CubicSpline(t[knots],maps,bc_type='clamped')(t[use])
        blank = np.zeros((start-drive.feedback_stop,2,7,7))
        drive.feedback_map = np.concatenate([drive.feedback_map,blank,extra])
        drive.feedback_stop = stop
    drive.nom = nominal + drive.arm_shift
    drive.vel = np.diff(drive.nom,axis=0,prepend=drive.nom[:1])/dt
    drive.acc = np.diff(drive.vel,axis=0,append=drive.vel[-1:])/dt
