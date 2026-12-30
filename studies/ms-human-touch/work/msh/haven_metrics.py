"""Native, same-clock comparisons with the verified Ripple handoff.

Compare high-frequency content on actual muscle excitations. Compare motion
on the same velocity smoothing scale as the preceding replay audits. Integrate
the tangential speed of each individual digit before choosing the maximum.
"""

import hashlib
import json

import numpy as np

if __package__:
    from . import ripple_metrics as ripple
else:
    import ripple_metrics as ripple

BASELINE = ripple.BASELINE.parent / "ripple"
CUTOFF_HZ = ripple.CUTOFF_HZ
PAD_S = ripple.PAD_S
ORDER = ripple.ORDER
MOTORS = ripple.MOTORS
RATES = ripple.RATES
ring = ripple.ring
highpass = ripple.highpass
jerk_failures = ripple.jerk_failures
RING_FIELDS = ripple.CHECKS["ring"]
RING_CEILING_N = 0.11
CHECKS = {
    "whole": (
        "excitation_hf_rms",
        "jerk_both_rms",
        "jerk_right_rms",
        "jerk_left_rms",
        "small_reversals_count",
        "small_reversals_retraced_sum",
        "sum_digit_slip_mm",
        "max_digit_slip_mm",
    )
}
LIMITS = {
    **{k: v for k, v in ripple.LIMITS.items() if k != "strict_decrease_vs_silk"},
    "strict_decrease_vs_ripple": {
        "2000": CHECKS["whole"],
        "4000": CHECKS["whole"][:-2],
    },
    "ring_ceiling_N": RING_CEILING_N,
    "unloading_recontacts": 0,
    "small_reversal_step_range": "1e-5 < max(abs(du0),abs(du1)) <= .01, opposite signs",
}


def reversals(u):
    """Adjacent same-channel changes of opposite sign within this time window.

    The larger step must be above 1e-5 and at most .01. Record both
    count and the smaller, retraced part of each pair. This is a native
    tick statistic, not a cycle estimate or a cross-rate comparison.
    """
    d = np.diff(u, axis=0)
    level = np.maximum(abs(d[:-1]), abs(d[1:]))
    mask = (d[:-1] * d[1:] < 0) & (level > 1.0e-5) & (level <= 0.01)
    return int(mask.sum()), float(np.minimum(abs(d[:-1]), abs(d[1:]))[mask].sum())


def metrics(z, hz):
    score = ripple.metrics(z, hz)
    w = score["whole"]
    v = np.asarray(z["slip_speed"])
    if v.shape != (w["steps"], 2, 6) or not np.isfinite(v).all() or np.any(v < 0.0):
        raise ValueError("Invalid per-contact slip speeds")
    totals = v[:, :, :5].sum(axis=0) * 1000.0 / hz
    w["digit_slip_mm"] = totals.tolist()
    w["sum_digit_slip_mm"] = float(totals.sum())
    w["small_reversals_count"], w["small_reversals_retraced_sum"] = reversals(
        z["ctrl"][:, MOTORS]
    )
    w["max_digit_slip_mm"] = float(totals.max())
    return score


def failures(current, baseline):
    """Haven targets smoother motion while retaining native release bounds."""
    failed = []
    w = current["whole"]
    hz = w["hz"]
    if hz not in RATES or any(
        data[phase]["hz"] != hz
        for data in (current, baseline)
        for phase in ("whole", "unloading")
    ):
        return ["clock"]
    for field in LIMITS["strict_decrease_vs_ripple"][str(hz)]:
        a, b = w[field], baseline["whole"][field]
        if not (np.isfinite(a) and np.isfinite(b) and 0 <= a < b):
            failed.append("whole_" + field)
    for field in RING_FIELDS:
        if not 0.0 < current["ring"][field] < RING_CEILING_N:
            failed.append("ring_" + field)
    if (
        current["ring"]["recontacts"]
        or current["ring"]["positive_steps_20ms"] != current["ring"]["steps_20ms"]
    ):
        failed.append("ring_contact_interruptions")
    if w["recontacts"] or current["unloading"]["recontacts"]:
        failed.append("unloading_recontacts")
    return failed


def cross_check(score, audit, hz):
    ripple.cross_check(score, audit, hz)
    w = score["whole"]
    logged = np.asarray(w["digit_slip_mm"])
    replay = np.asarray(audit["whole_trace_surface_slip_mm"])
    if (
        logged.shape != (2, 5)
        or replay.shape != (2, 6)
        or np.any(logged < 0.0)
        or not np.isfinite(logged).all()
        or w["max_digit_slip_mm"] != logged.max()
        or not np.allclose(logged, replay[:, :5], rtol=0.0, atol=1.0e-6)
        or not np.allclose(
            logged.max(axis=1), audit["max_slip_mm"], rtol=0.0, atol=1.0e-6
        )
    ):
        raise ValueError("Per-digit slip disagrees with contact replay")


def reference(hz):
    doc = json.loads((BASELINE / "verified_ripple.json").read_text(encoding="utf-8"))
    if (
        doc["failures"]
        or sorted(t["hz"] for t in doc["trials"]) != list(RATES)
        or hz not in RATES
        or doc["assumptions"]["active_motor_indices"] != MOTORS.tolist()
        or any(
            doc["limits"][k] != LIMITS[k]
            for k in (
                "saturated_at",
                "velocity_filter_sigma_s",
                "excitation_highpass_Hz",
                "excitation_filter_order",
                "excitation_even_padding_s",
                "ring_window_s",
            )
        )
    ):
        raise ValueError("Incompatible Ripple reference")
    for name, key in (
        ("ripple_review.json", "review_sha256"),
        ("integration.json", "integration_sha256"),
        ("grasp.npz", "grasp_sha256"),
    ):
        if ripple.digest(BASELINE / name) != doc[key]:
            raise ValueError("Changed Ripple reference " + name)
    t = next(x for x in doc["trials"] if x["hz"] == hz)
    a = t["audit"]
    r = a["ripple"]
    if (
        t["failures"]
        or a["failures"]
        or r["failures"]
        or r["hz"] != hz
        or ripple.failures(r["current"], r["baseline"])
        or jerk_failures(r["current"], r["unloading_jerk_limits"])
        or not a["balance"]["all_ten_clear"]
    ):
        raise ValueError("Unverified Ripple reference")
    return t


def jerk_limits(hz):
    """Use the same unloading RMS ceilings as in the verified prior stage."""
    return reference(hz)["audit"]["ripple"]["unloading_jerk_limits"]


def baseline(hz):
    t = reference(hz)
    a = t["audit"]
    with (BASELINE / f"accepted_{hz}.npz").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != t["events"]["trace_sha256"]:
            raise ValueError("Changed Ripple trace")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as z:
            scores = metrics(z, hz)
    cross_check(scores, a, hz)
    for phase, fields in a["ripple"]["current"].items():
        for field, value in fields.items():
            if not np.allclose(scores[phase][field], value, rtol=1.0e-10, atol=1.0e-12):
                raise ValueError("Changed Ripple metric " + phase + " " + field)
    return scores, digest
