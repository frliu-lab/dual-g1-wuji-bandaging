"""Full-contact release audit relative to the accepted shared handoff.

Keep the previous cold dynamics replay and all its gates. Its right little
finger channel contains the worst ratio across *every* positive-load patch
at each step. Count even a single saturated sample at first or last contact.
Only the angular jerk calculation uses smoothing.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

if __package__:
    from . import shared_audit as previous
    from .transfer_replay import _input
else:
    import shared_audit as previous
    from transfer_replay import _input


BASELINE = Path(__file__).resolve().parents[2]/'outputs'/'msh'/'shared'
LIMITS = dict(previous.LIMITS, full_r5_saturated_steps=0, velocity_filter_sigma_s=.020,
              require_lower_right_index_slip=True, require_lower_whole_hand_jerk=True)


def motion(v, hz, events):
    """Compare the same 44 hand DOFs and bandwidth as shared_review.

    Compute derivatives on the uninterrupted trace, then split into phases.
    Unloading includes redistribution and opening until the right arm retreats.
    The two solo windows start once the opposite hand has withdrawn.
    """
    if v.ndim != 2 or v.shape[1] != 90 or not np.isfinite(v).all():
        raise ValueError('Expected the two 42-DOF limbs and a 6-DOF roll')
    hands = v[:, np.r_[20:42,62:84]]
    filtered = gaussian_filter1d(hands, LIMITS['velocity_filter_sigma_s']*hz,
                                 axis=0, mode='nearest')
    jerk = np.gradient(np.gradient(filtered, 1./hz, axis=0), 1./hz, axis=0)
    idx = {k:round(s*hz) for k,s in events.items()}
    spans = dict(whole=(0,len(v)), closing=(0,idx['lift']),
                 unloading=(idx['reshift'],idx['rewithdraw']),
                 right_solo=(idx['solo'],idx['return']),
                 left_solo=(idx['final'],len(v)))
    out = {}
    for phase,(lo,hi) in spans.items():
        if not 0 <= lo < hi <= len(v):
            raise ValueError('Missing motion window '+phase)
        out[phase] = dict(steps=hi-lo, start_s=lo/hz, last_s=(hi-1)/hz)
        for side,col in [('both',slice(None)), ('right',slice(22)), ('left',slice(22,44))]:
            u, j = hands[lo:hi,col], jerk[lo:hi,col]
            out[phase][side] = dict(peak_speed_rad_s=float(abs(u).max()),
                                    rms_speed_rad_s=float(np.sqrt(np.mean(u*u))),
                                    peak_jerk_rad_s3=float(abs(j).max()),
                                    rms_jerk_rad_s3=float(np.sqrt(np.mean(j*j))))
    return out


def _summary(z, report, hz):
    """Use replayed friction and slip for both versions, with a separate log check."""
    n = report['steps']
    if (abs(report['dt_s']-1./hz)>1.e-12 or
            not np.allclose(_input(z,'t',(n,)), np.arange(n)/hz, atol=1.e-9, rtol=0.)):
        raise ValueError('Mismatched trace clock')
    r5 = {}
    for name,key in [('whole','all'), ('closing','closing'), ('lift','lift'),
                     ('receive','receive'), ('unloading','donor')]:
        window = report['shared'][key]
        r5[name] = dict(contact_steps=window['contact_steps'], peak_cone=window['peak_cone'],
                        saturated_steps=window['saturated_steps'], slip_mm=window['slip_mm'],
                        duration_ms=window['saturated_steps']*1000./hz)
    # Unloaded steps are encoded as zero. A high logged ratio with missing
    # normal force cannot be hidden by masking the log with its own pressure.
    logged = _input(z,'cone_ratio',(n,2,6))[:,0,4]
    sat = int(np.count_nonzero(logged >= LIMITS['saturated_at']))
    index_mm = report['whole_trace_surface_slip_mm'][0][1]
    return dict(r5=r5, logged_saturated_steps=sat, right_index_slip_mm=index_mm,
                motion=motion(_input(z,'v',(n,90)), hz, report['events_s']))


def baseline(hz):
    """Compare to the verified same-clock reference, never a selected best run."""
    doc = json.loads((BASELINE/'verified_shared.json').read_text(encoding='utf-8'))
    rows = [r for r in doc['trials'] if r['hz']==hz]
    if (doc['failures'] or len(rows)!=1 or rows[0]['failures'] or rows[0]['audit']['failures']
            or doc['limits']['saturated_at'] != LIMITS['saturated_at']):
        raise ValueError('No compatible verified baseline at '+str(hz)+' Hz')
    row = rows[0]
    with (BASELINE/f'accepted_{hz}.npz').open('rb') as f:
        digest = hashlib.file_digest(f,'sha256').hexdigest()
        if digest != row['events']['trace_sha256']:
            raise ValueError('Changed shared reference trace')
        f.seek(0)
        with np.load(f, allow_pickle=False) as z:
            result = _summary(z, row['audit'], hz)
            # Cross-check the comparison quantity against the archived raw speeds.
            index = _input(z,'slip_speed',(len(z['t']),2,6))[:,0,1]
            if abs(result['right_index_slip_mm']-index.sum()*1000./hz) >= .001:
                raise ValueError('Reference right index slip disagrees with raw data')
    return result, digest


def failures(current, ref):
    checks = dict(
        right_little_full_replay=current['r5']['whole']['saturated_steps']==0,
        right_little_full_log=current['logged_saturated_steps']==0,
        right_index_slip_lower=current['right_index_slip_mm'] < ref['right_index_slip_mm'],
        whole_hand_jerk_lower=(current['motion']['whole']['both']['rms_jerk_rad_s3'] <
                               ref['motion']['whole']['both']['rms_jerk_rad_s3']))
    return [key for key,ok in checks.items() if not ok]


def audit(m,z):
    hz = round(1./m.opt.timestep)
    if hz not in (2000,4000) or abs(m.opt.timestep-1./hz)>1.e-12:
        raise ValueError('Expected a 0.50 or 0.25 ms solver step')
    report = previous.audit(m,z)
    current = _summary(z,report,hz)
    ref, digest = baseline(hz)
    report['soft'] = dict(hz=hz, baseline_sha256=digest, baseline=ref, current=current,
                          logged_saturated_steps=current['logged_saturated_steps'])
    report['failures'].extend(failures(current,ref))
    return report
