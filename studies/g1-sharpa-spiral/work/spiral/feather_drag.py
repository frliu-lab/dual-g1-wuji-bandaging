"""500 Hz left-index drag diagnostic for nip_sim winding logs.

h is pad-centre position projected onto the moving reel axis. Summed |Δh|
includes rolling and compliant pad motion, and misses sub-sample reversals.
It is a contact-motion proxy, not the full-rate friction slip_log.
"""
import json
import sys

import numpy as np


def drag(z):
    """Read one np.load archive. Event times are seconds from video start."""
    sl = slice(2800, 6780)  # same [5.60, 13.56) winding window as axis_check
    t = z["t"][sl]
    h = z["h"][sl, 4] * 1000.
    f = z["fn"][sl, 4]
    factor = z["factor"][sl, 4, 0]
    grip = z["grip"][sl, 1]
    if (t.shape != (3980,) or not np.allclose(t, np.arange(3980)/500, atol=1e-9, rtol=0)
            or not np.isfinite([h, f, factor, grip]).all()
            or min(f.min(), grip.min(), factor.min()) < 0 or factor.max() > 1):
        raise ValueError("Invalid 500 Hz winding log")

    # Never bridge a gap in contact. Report ambiguous boundary motion separately.
    dx = np.abs(np.diff(h))
    low = np.minimum(f[:-1], f[1:])
    hit = low > 0
    weak = hit & (low <= .5)
    boundary = (f[:-1] > 0) ^ (f[1:] > 0)
    free = grip == 0
    opened = hit & (free[:-1] | free[1:])
    gaps = np.flatnonzero(np.diff(np.r_[False, free, False])).reshape(-1, 2)
    if len(gaps) != 2 or free[0] or free[-1]:
        raise ValueError("Expected two complete left-hand release/approach cycles")

    # Split each zero-command interval halfway, independent of observed contact.
    # Include the two intervals touching a command change, exactly once each.
    events = []
    for a, b in gaps:
        mid = (a + b) // 2
        for phase, i, j in (("release", a-1, mid), ("approach", mid, b)):
            idx = np.flatnonzero(opened[i:j]) + i
            events.append(dict(phase=phase, contact_ms=int(2*idx.size),
                               start_s=float((2800 + idx[0])/500) if idx.size else None,
                               end_s=float((2801 + idx[-1])/500) if idx.size else None,
                               path_mm=float(dx[idx].sum()),
                               weak_mm=float(dx[idx][weak[idx]].sum())))
    return dict(proxy="500 Hz absolute axial pad-centre motion, both endpoints fn > 0; not true slip",
                contact_path_mm=float(dx[hit].sum()),
                weak_path_mm=float(dx[weak].sum()),
                saturated_path_mm=float(dx[hit & (factor[1:] < .999)].sum()),
                boundary_path_mm=float(dx[boundary].sum()),
                open_path_mm=float(dx[opened].sum()),
                release_mm=sum(e["path_mm"] for e in events[::2]),
                approach_mm=sum(e["path_mm"] for e in events[1::2]),
                events=events)


if __name__ == "__main__":
    for path in sys.argv[1:]:
        with np.load(path) as z:
            print(json.dumps({path: drag(z)}, allow_nan=False))

