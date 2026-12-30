"""Compare Glade with same-clock native Haven recordings.

Absolute high-pass percentiles pool every motor and every tick. Windowed
RMS uses all channels in each complete 100 ms interval, including the last.
"""

import hashlib
import json
from collections import ChainMap

import numpy as np

if __package__:
    from . import haven_metrics as haven
else:
    import haven_metrics as haven

BASELINE = haven.BASELINE.parent / "haven"
CUTOFF_HZ = haven.CUTOFF_HZ
PAD_S = haven.PAD_S
ORDER = haven.ORDER
MOTORS = haven.MOTORS
RATES = haven.RATES
ring = haven.ring
reversals = haven.reversals
highpass = haven.highpass
jerk_failures = haven.jerk_failures
RING_FIELDS = haven.RING_FIELDS
RING_CEILING_N = haven.RING_CEILING_N

# Fixed world target, also checked against the scene's lift_plan.CENTER.
CENTER = np.array([0.404, 0.0, 1.0])
CHECKS = {
    "whole": (
        "jerk_both_rms",
        "sum_digit_slip_mm",
        "excitation_hf_rms",
        "roll_horizontal_max_offset_mm",
        "excitation_highpass_50Hz_abs_p95",
    )
}
LIMITS = {
    **{k: v for k, v in haven.LIMITS.items() if k != "strict_decrease_vs_ripple"},
    "strict_decrease_vs_haven": {
        "2000": CHECKS["whole"],
        "4000": CHECKS["whole"][:3],
    },
    "roll_center_m": CENTER.tolist(),
    "excitation_rms_window_s": 0.1,
}


def highpass_summary(hf, hz):
    """All complete windows, including those that cross contact boundaries."""
    b = np.asarray(hf, dtype=float)
    width = hz // 10
    if (
        hz not in RATES
        or b.ndim != 2
        or len(b) < width
        or b.shape[1] != len(MOTORS)
        or not np.isfinite(b).all()
    ):
        raise ValueError("Expected at least 100 ms of native 76-channel high-pass data")
    per_tick = np.einsum("ij,ij->i", b, b) / len(MOTORS)
    avg = np.convolve(per_tick, np.full(width, 1.0 / width), mode="valid")
    first = int(avg.argmax())
    return {
        "excitation_highpass_50Hz_abs_p95": float(
            np.percentile(np.abs(b), 95, method="linear", overwrite_input=True)
        ),
        "excitation_highpass_50Hz_max_100ms_rms": float(np.sqrt(avg[first])),
        "excitation_highpass_50Hz_max_100ms_first_step": first,
        "excitation_highpass_50Hz_max_100ms_last_step": first + width - 1,
    }


def metrics(z, hz):
    # Avoid decompressing the complete control matrix at each inherited check.
    ctrl = z["ctrl"]
    score = haven.metrics(ChainMap({"ctrl": ctrl}, z), hz)
    w = score["whole"]
    q = z["q"]
    if q.shape != (w["steps"], 91) or not np.isfinite(q).all():
        raise ValueError("Expected a complete native configuration record")
    offsets = np.linalg.norm(q[:, -7:-5] - CENTER[:2], axis=1) * 1000.0
    w["roll_horizontal_max_offset_mm"] = float(offsets.max())
    w["roll_horizontal_max_offset_step"] = int(offsets.argmax())
    w.update(highpass_summary(highpass(ctrl, hz), hz))
    return score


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
    for field in LIMITS["strict_decrease_vs_haven"][str(hz)]:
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


def cross_check(score, audit, hz):
    haven.cross_check(score, audit, hz)
    w = score["whole"]
    first = w["excitation_highpass_50Hz_max_100ms_first_step"]
    last = w["excitation_highpass_50Hz_max_100ms_last_step"]
    if (
        w["hz"] != hz
        or not 0 <= first <= last < w["steps"]
        or last - first + 1 != hz // 10
        or not 0 <= w["roll_horizontal_max_offset_step"] < w["steps"]
        or not np.isfinite(w["roll_horizontal_max_offset_mm"])
        or w["roll_horizontal_max_offset_mm"] < 0.0
        or not 0.0
        <= w["excitation_highpass_50Hz_abs_p95"]
        <= w["excitation_hf_peak"] + 1.0e-12
        or not 0.0
        <= w["excitation_highpass_50Hz_max_100ms_rms"]
        <= w["excitation_hf_peak"] + 1.0e-12
    ):
        raise ValueError("Invalid horizontal offset, percentile or rolling RMS")
    if not np.isclose(
        w["sum_digit_slip_mm"], np.sum(w["digit_slip_mm"]), rtol=1.0e-12, atol=1.0e-12
    ):
        raise ValueError("Inconsistent ten-finger slip total")


def reference(hz):
    doc = json.loads((BASELINE / "verified_haven.json").read_text(encoding="utf-8"))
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
            )
        )
    ):
        raise ValueError("Incompatible Haven reference")
    for name, key in (
        ("haven_review.json", "review_sha256"),
        ("integration.json", "integration_sha256"),
        ("grasp.npz", "grasp_sha256"),
    ):
        if haven.ripple.digest(BASELINE / name) != doc[key]:
            raise ValueError("Changed Haven reference " + name)
    t = next(x for x in doc["trials"] if x["hz"] == hz)
    a = t["audit"]
    r = a["haven"]
    if (
        t["failures"]
        or a["failures"]
        or r["failures"]
        or r["hz"] != hz
        or haven.failures(r["current"], r["baseline"])
        or jerk_failures(r["current"], r["unloading_jerk_limits"])
        or not a["balance"]["all_ten_clear"]
    ):
        raise ValueError("Unverified Haven reference")
    return t


def jerk_limits(hz):
    """Use the same unloading RMS ceilings as in the verified prior stage."""
    return reference(hz)["audit"]["haven"]["unloading_jerk_limits"]


def baseline(hz):
    t = reference(hz)
    a = t["audit"]
    with (BASELINE / f"accepted_{hz}.npz").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != t["events"]["trace_sha256"]:
            raise ValueError("Changed Haven trace")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as z:
            scores = metrics(z, hz)
    cross_check(scores, a, hz)
    for phase, fields in a["haven"]["current"].items():
        for field, value in fields.items():
            if not np.allclose(scores[phase][field], value, rtol=1.0e-10, atol=1.0e-12):
                raise ValueError("Changed Haven metric " + phase + " " + field)
    return scores, digest
