"""Ten-digit friction accounting for the free-roll handoff.

At each native tick a digit's ratio is the worst six-dimensional cone
utilization across its loaded patches. The weight is the digit's total
compressive load at that tick. Thus load_Ns measures load carried by a
digit while any of its patches saturates. It is not a slip distance or
the sum of just the saturated patches' loads.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import alternate_audit as native
    from . import shared_audit as shared
    from . import soft_audit as soft
    from .transfer_replay import _input
else:
    import alternate_audit as native
    import shared_audit as shared
    import soft_audit as soft
    from transfer_replay import _input


BASELINE = Path(__file__).resolve().parents[2]/'outputs'/'msh'/'soft'
LIMITS = dict(soft.LIMITS, all_digit_saturated_steps=0, lower_lift_peak=True,
              lower_closing_jerk=True)
SIDES = ('right', 'left')
DIGITS = ('thumb', 'index', 'middle', 'ring', 'little')
# Each start time is included. The next start time is excluded. The last
# phase includes the very last integration sample.
PHASES = ('closing', 'lift', 'shared_hold', 'transfer_to_right', 'left_open',
          'left_retreat', 'right_hold', 'left_return', 'regripped',
          'transfer_to_left', 'right_open', 'right_retreat', 'left_hold')


def window(raw, cone, hz):
    """Report digit-time and wall-clock time separately, including weak loads."""
    raw, cone = np.asarray(raw), np.asarray(cone)
    if (hz not in (2000, 4000) or raw.ndim != 3 or raw.shape[1:] != (2, 6)
            or not len(raw) or raw.shape != cone.shape or not np.isfinite(raw).all()
            or not np.isfinite(cone).all() or raw.min() < 0. or cone.min() < 0.
            or cone.max() > 1. + LIMITS['cone_tolerance']):
        raise ValueError('Invalid native contact channels or clock')
    f, c = raw[:, :, :5], cone[:, :, :5]
    # The palm is a separate channel. No load cutoff is used for the ten digits.
    contact = f > 0.
    saturated = c >= LIMITS['saturated_at']
    count = saturated.sum(axis=0)
    longest = np.array([[shared._longest(saturated[:, h, k]) for k in range(5)]
                        for h in range(2)])
    impulse = np.sum(f, where=saturated, axis=0)/hz
    ms = 1000./hz
    any_digit = saturated.any(axis=(1, 2))
    return dict(steps=len(f), contact_steps=contact.sum(axis=0).tolist(),
                saturated_steps=count.tolist(), duration_ms=(count*ms).tolist(),
                weak_saturated_steps=(saturated & (f < LIMITS['contact_N'])).sum(axis=0).tolist(),
                unloaded_ratio_steps=int(np.count_nonzero(~contact & (c > 0.))),
                load_Ns=impulse.tolist(), longest_ms=(longest*ms).tolist(),
                peak_cone=c.max(axis=0).tolist(), finger_ms=float(count.sum()*ms),
                any_ms=float(any_digit.sum()*ms), total_load_Ns=float(impulse.sum()),
                max_run_ms=float(longest.max()*ms),
                longest_any_ms=float(shared._longest(any_digit)*ms))


def metrics(raw, cone, hz, events_s, motion):
    """Partition all samples, including every contact transition, exactly once."""
    bounds = [0, *(round(hz*events_s[k]) for k in native.EVENTS), len(raw)]
    if len(PHASES) != len(bounds)-1 or min(np.diff(bounds)) <= 0:
        raise ValueError('Missing or overlapping balance phases')
    phases = {}
    for key, lo, hi in zip(PHASES, bounds, bounds[1:]):
        phases[key] = dict(first_step=lo, last_step=hi-1,
                           **window(raw[lo:hi], cone[lo:hi], hz))
    result = dict(whole=window(raw, cone, hz), phases=phases)
    result['lift_peak'] = phases['lift']['peak_cone'][0][4]
    result['rms_jerk_rad_s3'] = {
        phase: {hand: motion[phase][hand]['rms_jerk_rad_s3'] for hand in ('both', *SIDES)}
        for phase in ('closing', 'whole')}
    return result


def baseline(hz):
    """Load the matching verified soft trace and check it against its report."""
    doc = json.loads((BASELINE/'verified_soft.json').read_text(encoding='utf-8'))
    rows = [r for r in doc['trials'] if r['hz'] == hz]
    if (len(rows) != 1 or doc['failures'] or rows[0]['failures']
            or rows[0]['audit']['failures']
            or doc['limits']['saturated_at'] != LIMITS['saturated_at']
            or doc['limits']['velocity_filter_sigma_s'] != LIMITS['velocity_filter_sigma_s']):
        raise ValueError('No compatible verified soft baseline')
    row = rows[0]
    report = row['audit']
    with (BASELINE/f'accepted_{hz}.npz').open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if digest != row['events']['trace_sha256']:
            raise ValueError('Changed soft reference trace')
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as z:
            n = report['steps']
            t = _input(z, 't', (n,))
            events = native._events(t, 1./hz, z)
            if (not np.allclose(t, np.arange(n)/hz, rtol=0., atol=1.e-9)
                    or not np.isclose(report['dt_s'], 1./hz, rtol=0., atol=1.e-12)
                    or report['hand_order'] != list(SIDES)
                    or report['channels'] != [*DIGITS, 'palm']
                    or any(not np.isclose(t[i], report['events_s'][k], rtol=0., atol=1.e-9)
                           for k, i in events.items())):
                raise ValueError('Mismatched soft clock, events or channel order')
            motion = soft.motion(_input(z, 'v', (n, 90)), hz, report['events_s'])
            result = metrics(_input(z, 'raw', (n, 2, 6)),
                             _input(z, 'cone_ratio', (n, 2, 6)), hz, report['events_s'], motion)
    verified = report['soft']['current']
    lift = verified['r5']['lift']['peak_cone']
    if (result['whole']['unloaded_ratio_steps'] or result['whole']['saturated_steps'][0][4]
            or not np.isclose(lift, result['lift_peak'], rtol=0.,
                              atol=LIMITS['cone_replay_tolerance'])
            or any(not np.isclose(verified['motion'][phase][side]['rms_jerk_rad_s3'], value,
                                  rtol=1.e-8, atol=1.e-10)
                   for phase, values in result['rms_jerk_rad_s3'].items()
                   for side, value in values.items())):
        raise ValueError('Inconsistent verified soft baseline')
    # The soft archive retains a cold replay R5 peak, but only the native
    # logged ratios for other digit distributions. Distinguish the two.
    result['logged_lift_peak'] = result['lift_peak']
    result['lift_peak'] = lift
    return result, digest


def compare(current, baseline):
    """Return improvements independently of the strict ten-finger decision."""
    cur, ref = current['whole'], baseline['whole']
    log = current['logged_whole']
    def lower(key):
        return cur[key] < ref[key] and log[key] < ref[key]

    checks = dict(
        right_little_lift_peak_lower=(current['lift_peak'] < baseline['lift_peak']
                                     and current['logged_lift_peak'] < baseline['logged_lift_peak']),
        closing_jerk_lower=(current['rms_jerk_rad_s3']['closing']['both'] <
                            baseline['rms_jerk_rad_s3']['closing']['both']),
        total_finger_time_lower=lower('finger_ms'),
        weighted_saturation_lower=lower('total_load_Ns'))
    strict = []
    for source, record in [('replay', cur), ('log', log)]:
        if record['unloaded_ratio_steps']:
            strict.append('unloaded_ratio_'+source)
        for h, k in np.argwhere(np.asarray(record['saturated_steps']) > 0):
            strict.append(f'{SIDES[h]}_{DIGITS[k]}_saturation_{source}')
    changes = {k: float(cur[k]-ref[k]) for k in ('finger_ms', 'any_ms', 'max_run_ms',
                                                   'total_load_Ns')}
    phases = {}
    for name, now in current['phases'].items():
        before = baseline['phases'][name]
        phases[name] = {k: float(now[k]-before[k]) for k in changes}
    failures = [key for key, ok in checks.items() if not ok]
    return dict(comparison=dict(delta=changes, phase_delta=phases,
                                improved={k:bool(v) for k,v in checks.items()}),
                strict_failures=strict, improvement_failures=failures,
                all_ten_clear=not strict, stage_improved=not failures)


def _inherited(m, z, hz, logged):
    """Compose the existing gates using one cold replay with native channels."""
    report, t, events, raw, speed, cone = native.audit(m, z, include_native=True)
    report['shared'] = shared.metrics(t, events, raw, speed, cone)
    report['failures'].extend(shared.check(report['shared'], t, events, logged, cone))
    for side in SIDES:
        span = report[side]['free_span']
        if (span is None or max(span['peak_cone']) > LIMITS['little_cone']
                or min(span['min_normal_N']) < LIMITS['contact_N']):
            report['failures'].append(side+'_all_digit_independent_reserve')
    current = soft._summary(z, report, hz)
    ref, digest = soft.baseline(hz)
    report['soft'] = dict(hz=hz, baseline_sha256=digest, baseline=ref, current=current,
                          logged_saturated_steps=current['logged_saturated_steps'])
    report['failures'].extend(soft.failures(current, ref))
    return report, raw, cone


def audit(m, z):
    hz = round(1./m.opt.timestep)
    if hz not in (2000, 4000) or abs(m.opt.timestep-1./hz) > 1.e-12:
        raise ValueError('Expected a 0.50 or 0.25 ms solver step')
    shape = (len(z['t']), 2, 6)
    logged = _input(z, 'cone_ratio', shape)
    logged_whole = window(_input(z, 'raw', shape), logged, hz)
    report, raw, cone = _inherited(m, z, hz, logged)
    current = metrics(raw, cone, hz, report['events_s'], report['soft']['current']['motion'])
    current['logged_whole'] = logged_whole
    lift = current['phases']['lift']
    current['logged_lift_peak'] = float(logged[lift['first_step']:lift['last_step']+1, 0, 4].max())
    ref, digest = baseline(hz)
    result = compare(current, ref)
    result['inherited_failures'] = list(report['failures'])
    result['stage_improved'] = result['stage_improved'] and not report['failures']
    report['balance'] = dict(hz=hz, baseline_sha256=digest, hand_order=list(SIDES),
                             digits=list(DIGITS), current=current, baseline=ref,
                             baseline_source='verified_soft_log', current_source='cold_replay',
                             **result)
    report['failures'].extend(result['improvement_failures'])
    report['failures'].extend(result['strict_failures'])
    return report
