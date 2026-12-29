"""Native-clock friction audit of the right little finger during two handoffs.

The replay computes loads, slip and 6D contact ratios independently of the log.
Each channel sums normal loads and takes the maximum ratio and surface speed
over its contacts. Weak contact is reported separately, never clipped away.
"""
import numpy as np

if __package__:
    from . import alternate_audit as previous
    from .transfer_replay import _input
else:
    import alternate_audit as previous
    from transfer_replay import _input


LIMITS = dict(previous.LIMITS, saturated_at=1.-1.e-6, after_reshift_s=.2,
              cone_replay_tolerance=.001, full_exposure_s=.1)


def _longest(mask):
    """Longest run of true samples. Non-contiguous windows must keep their gaps."""
    edges = np.diff(np.r_[0,mask,0])
    return int((np.flatnonzero(edges==-1)-np.flatnonzero(edges==1)).max(initial=0))


def metrics(t,e,raw,speed,cone):
    """All intervals are half open. Counts multiply by dt to give exposure."""
    dt = float(t[1]-t[0])
    idx = np.arange(len(t))
    normal, velocity, ratio = (a[:,0,4] for a in (raw,speed,cone))
    touch = normal>0.
    loaded = normal>=LIMITS['contact_N']
    saturated = ratio>=LIMITS['saturated_at']
    both = (raw.max(axis=2)>0.).all(axis=1)
    hits = np.flatnonzero(touch)
    back = np.flatnonzero((idx>=e['return']) & (raw[:,1].max(1)>0.))
    start = int(back[0]) if back.size else len(t)
    stop = e['reshift'] + round(LIMITS['after_reshift_s']/dt)

    def window(mask):
        seen = idx[mask]
        on = mask & touch
        strong = mask & loaded
        def peak(selection):
            return float(ratio[selection].max()) if selection.any() else None
        return dict(steps=len(seen), contact_steps=int(on.sum()),
                    start_s=float(t[seen[0]]) if seen.size else None,
                    last_s=float(t[seen[-1]]) if seen.size else None,
                    peak_cone=peak(on), loaded_peak_cone=peak(strong),
                    saturated_steps=int((on & saturated).sum()),
                    loaded_saturated_steps=int((strong & saturated).sum()),
                    weak_saturated_steps=int((on & ~loaded & saturated).sum()),
                    weak_steps=int((on & ~loaded).sum()),
                    loaded_steps=int(strong.sum()),
                    min_normal_N=float(normal[mask].min()) if seen.size else None,
                    longest_gap_s=_longest(mask & ~touch)*dt,
                    longest_underload_s=_longest(mask & ~loaded)*dt,
                    slip_mm=float(velocity[mask].sum()*dt*1000.))

    return dict(first_touch_s=float(t[hits[0]]) if hits.size else None,
                last_touch_s=float(t[hits[-1]]) if hits.size else None,
                all=window(idx>=0), bimanual=window(both),
                closing=window(idx<e['lift']),
                lift=window((idx>=e['lift']) & (idx<e['hold'])),
                first_transfer=window((idx>=e['hold']) & (idx<e['return'])),
                approach=window((idx>=e['return']) & (idx<start)),
                receive=window((idx>=start) & (idx<stop)),
                carry=window((idx>=e['lift']) & (idx<stop)),
                donor=window(idx>=e['reshift']),
                release_tail=window(idx>=stop))


def check(met,t,e,logged,cone):
    """Gate the complete lift, first handoff, independent hold and left return."""
    error = abs(logged-cone)
    met['max_cone_replay_error'] = float(error.max())
    met['little_cone_replay_error'] = float(error[:,0,4].max())
    carry = met['carry']
    a = e['lift']
    b = e['reshift'] + round(LIMITS['after_reshift_s']/(t[1]-t[0]))
    met['logged_carry_saturated_steps'] = int((logged[a:b,0,4]>=LIMITS['saturated_at']).sum())
    met['full_exposure_s'] = met['all']['saturated_steps']*float(t[1]-t[0])
    checks = dict(
        bounded_closing_and_release=met['full_exposure_s']<=LIMITS['full_exposure_s'],
        cone_replay=met['max_cone_replay_error']<=LIMITS['cone_replay_tolerance'],
        left_return_window=b<=len(t) and met['receive']['steps']>0,
        right_little_engaged=carry['loaded_steps']==carry['steps'],
        right_little_margin=not carry['saturated_steps'] and not met['logged_carry_saturated_steps'])
    return [k for k,ok in checks.items() if not ok]


def audit(m,z):
    """Retain the previous audit gates and run a single independent solve per step."""
    logged = _input(z,'cone_ratio',(len(z['t']),2,6))
    if logged.min()<0. or logged.max()>1.+LIMITS['cone_tolerance']:
        raise ValueError('Invalid logged friction usage')
    report,t,e,raw,speed,cone = previous.audit(m,z,include_native=True)
    report['shared'] = metrics(t,e,raw,speed,cone)
    report['failures'].extend(check(report['shared'],t,e,logged,cone))
    for side in ('right','left'):
        span=report[side]['free_span']
        if span is None or max(span['peak_cone'])>LIMITS['little_cone'] or min(span['min_normal_N'])<LIMITS['contact_N']:
            report['failures'].append(side+'_all_digit_independent_reserve')
    return report
