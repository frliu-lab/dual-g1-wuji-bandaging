"""Same-clock Vale improvements over the verified Glade recordings.

Use the same native samples, release definitions and filters as Glade.
Only the selected comparisons are required to decrease. An improvement on
one clock or channel cannot conceal a regression on another required metric.
"""

import hashlib
import json

import numpy as np

if __package__:
    from . import glade_metrics as glade
else:
    import glade_metrics as glade

BASELINE = glade.BASELINE.parent / "glade"
CENTER = glade.CENTER
CUTOFF_HZ = glade.CUTOFF_HZ
PAD_S = glade.PAD_S
ORDER = glade.ORDER
MOTORS = glade.MOTORS
RATES = glade.RATES
RING_FIELDS = glade.RING_FIELDS
RING_CEILING_N = glade.RING_CEILING_N
ring = glade.ring
reversals = glade.reversals
highpass = glade.highpass
highpass_summary = glade.highpass_summary
metrics = glade.metrics
cross_check = glade.cross_check
jerk_failures = glade.jerk_failures
_COMMON = ("roll_horizontal_max_offset_mm", "sum_digit_slip_mm")
CHECKS = {"whole": (*_COMMON, "jerk_left_rms", "small_reversals_count")}
LIMITS = {
    **{k: v for k, v in glade.LIMITS.items() if k != "strict_decrease_vs_haven"},
    "strict_decrease_vs_glade": {
        "2000": (*_COMMON, "jerk_left_rms"),
        "4000": (*_COMMON, "small_reversals_count"),
    },
}


def failures(current, baseline):
    """Require same-clock improvements and retain the established force and slip limits."""
    failed = []
    w = current["whole"]
    hz = w["hz"]
    if hz not in RATES or any(
        data[phase]["hz"] != hz
        for data in (current, baseline)
        for phase in ("whole", "unloading")
    ):
        return ["clock"]
    for field in LIMITS["strict_decrease_vs_glade"][str(hz)]:
        a, b = w[field], baseline["whole"][field]
        if not (np.isfinite(a) and np.isfinite(b) and 0 <= a < b):
            failed.append("whole_" + field)
    if not 0.0 <= w["max_digit_slip_mm"] <= LIMITS["slip_mm"]:
        failed.append("whole_max_digit_slip_mm")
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


def cold_failures(audit, prior):
    """Score independently replayed surface slip for each digit and the total."""

    def totals(a):
        matrix = np.asarray(a["whole_trace_surface_slip_mm"])
        if (
            matrix.shape != (2, 6)
            or not np.isfinite(matrix).all()
            or np.any(matrix < 0.0)
        ):
            raise ValueError("Invalid replayed slip distances")
        return matrix[:, :5]

    replay = totals(audit)
    failed = []
    if replay.max() > LIMITS["slip_mm"]:
        failed.append("cold_max_digit_slip_mm")
    if not replay.sum() < totals(prior).sum():
        failed.append("cold_sum_digit_slip_mm")
    return failed


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def reference(hz):
    doc = json.loads((BASELINE / "verified_glade.json").read_text(encoding="utf-8"))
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
                "ring_ceiling_N",
                "slip_mm",
                "roll_center_m",
                "excitation_rms_window_s",
                "small_reversal_step_range",
                "penetration_mm",
            )
        )
    ):
        raise ValueError("Incompatible Glade reference")
    for name, key in (
        ("glade_review.json", "review_sha256"),
        ("integration.json", "integration_sha256"),
        ("grasp.npz", "grasp_sha256"),
    ):
        if _sha(BASELINE / name) != doc[key]:
            raise ValueError("Changed Glade reference " + name)
    t = next(x for x in doc["trials"] if x["hz"] == hz)
    a = t["audit"]
    r = a["glade"]
    if (
        t["failures"]
        or a["failures"]
        or r["failures"]
        or r["hz"] != hz
        or glade.failures(r["current"], r["baseline"])
        or jerk_failures(r["current"], r["unloading_jerk_limits"])
        or not a["balance"]["all_ten_clear"]
    ):
        raise ValueError("Unverified Glade reference")
    return t


def jerk_limits(hz):
    """Use the same unloading RMS ceilings as in the verified prior stage."""
    return reference(hz)["audit"]["glade"]["unloading_jerk_limits"]


def baseline(hz):
    t = reference(hz)
    a = t["audit"]
    with (BASELINE / f"accepted_{hz}.npz").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != t["events"]["trace_sha256"]:
            raise ValueError("Changed Glade trace")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as z:
            scores = metrics(z, hz)
    cross_check(scores, a, hz)
    saved = a["glade"]["current"]
    if scores.keys() != saved.keys() or any(
        scores[k].keys() != saved[k].keys() for k in saved
    ):
        raise ValueError("Different native metrics from Glade recording")
    for phase, fields in saved.items():
        for field, value in fields.items():
            if not np.allclose(scores[phase][field], value, rtol=1.0e-10, atol=1.0e-12):
                raise ValueError("Changed Glade metric " + phase + " " + field)
    return scores, digest
