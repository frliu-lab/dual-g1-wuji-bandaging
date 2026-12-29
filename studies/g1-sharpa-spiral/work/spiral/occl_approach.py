"""Velocity compensation on the 500 Hz receiving-pad feedback clock."""
import math


def approach_gap(old_mm, recent_mm, preview_ms):
    """Use the past 4 ms to anticipate a fast or slow closing finger.

    The position controller was tuned for 82.5 mm/s normal approach.
    Reference it to the same nominal speed after a short preview.
    Restrict extrapolation to 40 micrometres even during transients.
    """
    if not (0. <= preview_ms <= 6.) or not all(map(math.isfinite,(old_mm,recent_mm))):
        raise ValueError('invalid approach prediction')
    excess_mm_per_ms=(old_mm-recent_mm)/4.-.0825
    return recent_mm-max(-.040,min(.040,preview_ms*excess_mm_per_ms))


def thumb_braking(t, speed_mm_s, donor_s, lead_ms=0.):
    """Reduce relative normal speed at the predicted thumb contact.

    A compact C3 curve, with zero displacement at the centre and a
    bounded excursion on both sides. Never apply without donor support.
    """
    if not 0. <= speed_mm_s <= 15.:
        raise ValueError('thumb speed')
    if not 0. <= lead_ms <= 25.:raise ValueError('lead')
    phase=(t-6.38+.001*lead_ms)/.028
    if abs(phase)>=1.:return 0.
    w=max(0.,min(1.,donor_s/.08))
    return 1.e-3*speed_mm_s*.028*phase*(1.-phase**2)**4*w*w*(3.-2.*w)


def yield_to_roll(t, late_error_mm, fraction):
    """Ease the receiving index as the donor continues to squeeze."""
    if not 0. <= fraction <= 3.:raise ValueError('yield')
    x=max(0.,min(1.,(t-6.297)/.009))
    y=max(0.,min(1.,(6.342-t)/.024))
    return fraction*late_error_mm*.001*x*x*(3.-2.*x)*y*y*(3.-2.*y)
