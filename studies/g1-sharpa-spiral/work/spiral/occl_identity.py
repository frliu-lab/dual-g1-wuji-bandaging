"""Temporal support for weak single-camera hand detections."""

import numpy as np


def has_support(votes_uv, nearby_uv, radius_px=36.0):
    """Check a preclustered left-hand group against nearby image evidence.

    The caller has already checked full-hand spatial/metric agreement and
    handedness. A pair cannot outvote a single erroneous crop. For one
    or two crops, require temporal evidence for their *stored mean*, not
    just for whichever crop happened to be selected as representative.
    The 36 px bound is the tracker's existing singleton gate at 720p.
    Nearby detections must be real image observations from other frames.
    """
    votes = np.asarray(votes_uv, dtype=float)
    nearby = np.asarray(nearby_uv, dtype=float)
    if votes.ndim != 3 or votes.shape[1:] != (21, 2):
        raise ValueError("Expected a batch of 21 image landmarks per vote")
    if nearby.ndim != 3 or nearby.shape[1:] != (21, 2):
        raise ValueError("Expected a batch of nearby image landmarks")
    if not np.isfinite(radius_px) or radius_px < 0:
        raise ValueError("Invalid temporal consistency radius")
    if not len(votes) or not np.isfinite(votes).all():
        return False
    if len(votes) >= 3:
        return True
    neighbors = nearby[np.isfinite(nearby).all(axis=(1, 2))]
    delta = neighbors - votes.mean(axis=0)
    squared_rms = np.sum(delta * delta, axis=-1).mean(axis=-1)
    return bool(np.any(squared_rms <= radius_px**2))
