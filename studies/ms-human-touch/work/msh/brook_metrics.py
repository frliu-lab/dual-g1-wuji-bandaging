"""Same-clock Brook improvements over the verified Vale recordings.

Use the same native samples, release definitions and filters as Vale.
Only the selected comparisons are required to decrease. An improvement on
one clock or channel cannot conceal a regression on another required metric.
"""

import hashlib
import json

import numpy as np

if __package__:
    from . import vale_metrics as vale
else:
    import vale_metrics as vale

BASELINE = vale.BASELINE.parent / "vale"
CENTER = vale.CENTER
CUTOFF_HZ = vale.CUTOFF_HZ
PAD_S = vale.PAD_S
ORDER = vale.ORDER
MOTORS = vale.MOTORS
RATES = vale.RATES
RING_FIELDS = vale.RING_FIELDS
RING_CEILING_N = vale.RING_CEILING_N
ring = vale.ring
reversals = vale.reversals
highpass = vale.highpass
highpass_summary = vale.highpass_summary
metrics = vale.metrics
cross_check = vale.cross_check
jerk_failures = vale.jerk_failures
_COMMON = ("roll_horizontal_max_offset_mm", "sum_digit_slip_mm")
CHECKS = {"whole": (*_COMMON, "jerk_left_rms", "excitation_hf_rms")}
LIMITS = {
    **{k: v for k, v in vale.LIMITS.items() if k != "strict_decrease_vs_glade"},
    "strict_decrease_vs_vale": {
        "2000": (*_COMMON, "jerk_left_rms"),
        "4000": (*_COMMON, "excitation_hf_rms"),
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
    for field in LIMITS["strict_decrease_vs_vale"][str(hz)]:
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


cold_failures = vale.cold_failures


def _check_identity(row, trial, shift):
    if (
        row["hz"] != trial["hz"]
        or row["steps"] != trial["audit"]["steps"]
        or row["trace_sha256"] != trial["events"]["trace_sha256"]
        or {str(k): v for k, v in row["local_x_shift_mm"].items()}
        != {str(k): v for k, v in shift.items()}
    ):
        raise ValueError("Different recording or skin alignment")


def validate_clearance(gap, trial, shift):
    """Validate the solved pair minima and the complete aligned replay."""
    _check_identity(gap, trial, shift)
    replay = gap["control_replay"]
    if (
        any(replay[k] != gap[k] for k in ("hz", "steps", "trace_sha256"))
        or replay["resets"]
        or replay["direct_hand_or_roll_torque"]
        or any(
            not 0.0 <= replay[k] <= 1.0e-9
            for k in (
                "max_abs_qpos_error",
                "max_abs_qvel_error",
                "max_abs_activation_error",
            )
        )
    ):
        raise ValueError("Invalid aligned control replay")
    for side, count in (("right", 90), ("left", 90), ("between", 225)):
        info = gap[side]
        if (
            info["pairs"] != count
            or not 0 <= info["step"] < gap["steps"]
            or not 0.0 < info["capsule_gap_mm"]
            or not 0.0 < info["mujoco_gap_mm"]
            or not abs(info["capsule_gap_mm"] - info["mujoco_gap_mm"]) <= 1.0e-5
        ):
            raise ValueError("Invalid aligned clearance for " + side)


def validate_contact(contact, trial, shift):
    """Check all ten independent cone counts and the replayed contact record."""
    _check_identity(contact, trial, shift)
    saturated = np.asarray(contact["saturated_steps"])
    if (
        contact["failures"]
        or contact["unintended_pairs"]
        or contact["solved_steps"] != contact["steps"]
        or contact["joint_overshoot_rad"] != 0.0
        or not 0.0 <= contact["penetration_mm"] <= LIMITS["penetration_mm"]
        or saturated.shape != (2, 5)
        or saturated.any()
        or not np.allclose(
            contact["whole_trace_surface_slip_mm"],
            trial["audit"]["whole_trace_surface_slip_mm"],
            rtol=0.0,
            atol=1.0e-6,
        )
    ):
        raise ValueError("Invalid aligned contact record")


def aligned_reference(trial, shift):
    def read(label):
        rows = json.loads((BASELINE / f"vale_{label}.json").read_text(encoding="utf-8"))
        if sorted(r["hz"] for r in rows) != list(RATES):
            raise ValueError("Missing aligned Vale pair")
        return next(r for r in rows if r["hz"] == trial["hz"])

    gap, contact = read("clearance"), read("contact")
    validate_clearance(gap, trial, shift)
    validate_contact(contact, trial, shift)
    return gap, contact


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def reference(hz):
    doc = json.loads((BASELINE / "verified_vale.json").read_text(encoding="utf-8"))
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
        raise ValueError("Incompatible Vale reference")
    for name, key in (
        ("vale_review.json", "review_sha256"),
        ("integration.json", "integration_sha256"),
        ("grasp.npz", "grasp_sha256"),
    ):
        if _sha(BASELINE / name) != doc[key]:
            raise ValueError("Changed Vale reference " + name)
    t = next(x for x in doc["trials"] if x["hz"] == hz)
    a = t["audit"]
    r = a["vale"]
    if (
        t["failures"]
        or a["failures"]
        or r["failures"]
        or r["hz"] != hz
        or vale.failures(r["current"], r["baseline"])
        or jerk_failures(r["current"], r["unloading_jerk_limits"])
        or not a["balance"]["all_ten_clear"]
    ):
        raise ValueError("Unverified Vale reference")
    return t


def jerk_limits(hz):
    """Use the same unloading RMS ceilings as in the verified prior stage."""
    return reference(hz)["audit"]["vale"]["unloading_jerk_limits"]


def baseline(hz):
    t = reference(hz)
    a = t["audit"]
    with (BASELINE / f"accepted_{hz}.npz").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != t["events"]["trace_sha256"]:
            raise ValueError("Changed Vale trace")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as z:
            scores = metrics(z, hz)
    cross_check(scores, a, hz)
    saved = a["vale"]["current"]
    if scores.keys() != saved.keys() or any(
        scores[k].keys() != saved[k].keys() for k in saved
    ):
        raise ValueError("Different native metrics from Vale recording")
    for phase, fields in saved.items():
        for field, value in fields.items():
            if not np.allclose(scores[phase][field], value, rtol=1.0e-10, atol=1.0e-12):
                raise ValueError("Changed Vale metric " + phase + " " + field)
    return scores, digest
