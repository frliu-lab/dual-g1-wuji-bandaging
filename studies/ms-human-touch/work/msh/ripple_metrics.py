"""Raw normal load on the right ring finger and unfiltered command transitions.

Samples are pre-step. Separation is defined by loss of compression and is not
the same as the first positive geometric gap. The 20 ms window is measured
backward from the end of the final loaded sample, including that sample.
"""

import hashlib
import json

import numpy as np

if __package__:
    from . import silk_metrics as silk
else:
    import silk_metrics as silk

MOTORS = silk.MOTORS
BASELINE = silk.BASELINE.parent / "silk"
RATES = silk.RATES
CUTOFF_HZ = silk.CUTOFF_HZ
PAD_S = silk.PAD_S
ORDER = silk.ORDER
highpass = silk.highpass
CHECKS = {
    "whole": ("excitation_peak_change",),
    "unloading": ("excitation_peak_change",),
    "ring": ("last_N", "mean_20ms_N", "peak_20ms_N"),
}
LIMITS = {
    **silk.review.gate.LIMITS,
    "excitation_highpass_Hz": CUTOFF_HZ,
    "excitation_filter_order": ORDER,
    "excitation_even_padding_s": PAD_S,
    "strict_decrease_vs_silk": CHECKS,
    "ring_window_s": 0.020,
    "excitation_count_thresholds": [0.1, 0.25, 0.5],
    "unloading_jerk_ceiling": "Balance (pre-Silk) RMS on the same clock, both and right",
}


def ring(force, hz, start, stop):
    """Use the last positive sample without discarding weak contacts."""
    f = np.asarray(force)
    width = hz // 50
    if (
        hz not in RATES
        or f.ndim != 1
        or not 0 < start < stop < len(f)
        or not np.isfinite(f).all()
        or (f < 0.0).any()
    ):
        raise ValueError("Invalid ring-finger load or timebase")
    positive = np.flatnonzero(f > 0.0)
    if not len(positive) or not f[start] > 0:
        raise ValueError("No ring-finger engagement at start of final transfer")
    last = int(positive[-1])
    sep = last + 1
    lo = sep - width
    if lo < start or sep > stop:
        raise ValueError("Expected a complete terminal contact window during unloading")
    w = f[lo:sep]
    # Earlier gaps cannot be hidden by a lone terminal positive sample.
    # Match the independent bout counter: a first-ever touchdown exactly
    # on the phase boundary is a touchdown but not a return of pressure.
    jumps = (
        np.flatnonzero((f[start:stop] > 0.0) & (f[start - 1 : stop - 1] == 0.0)) + start
    )
    jumps = jumps[jumps > positive[0]]
    return {
        "last_step": last,
        "last_s": last / hz,
        "separation_step": sep,
        "separation_s": sep / hz,
        "first_step_20ms": lo,
        "steps_20ms": width,
        "positive_steps_20ms": int((w > 0).sum()),
        "last_N": float(w[-1]),
        "mean_20ms_N": float(w.mean()),
        "peak_20ms_N": float(w.max()),
        "impulse_20ms_Ns": float(w.sum() / hz),
        "recontacts": len(jumps),
        "recontact_steps": jumps.tolist(),
        "delay_from_transfer_s": (sep - start) / hz,
        "peak_since_transfer_N": float(f[start:sep].max()),
    }


def _jumps(ctrl, hz, lo, hi):
    """Count transitions by the later tick, both time-deduplicated and per motor."""
    delta = np.abs(np.diff(ctrl[max(lo - 1, 0) : hi], axis=0))
    result = {"hz": hz, "excitation_peak_rate_per_s": float(delta.max() * hz)}
    for level in LIMITS["excitation_count_thresholds"]:
        key = str(level).replace(".", "_")
        over = delta > level
        result["excitation_jump_steps_gt_" + key] = int(over.any(axis=1).sum())
        result["excitation_jumps_gt_" + key] = int(over.sum())
    return result


def metrics(z, hz):
    """Score a complete trial on its own clock, retaining Silk's motion metrics."""
    score = silk.metrics(z, hz)
    u = z["ctrl"][:, MOTORS]
    for key in ("whole", "unloading"):
        w = score[key]
        w.update(_jumps(u, hz, w["first_step"], w["last_step"] + 1))
    # Keep the unknown pre-record state out of the inter-tick counts. For a
    # controller initialized at zero this is the additional startup step.
    score["whole"]["initial_peak_from_zero"] = float(np.abs(u[0]).max())
    r = score["unloading"]
    score["ring"] = ring(z["raw"][:, 0, 3], hz, r["first_step"], r["last_step"] + 1)
    return score


def failures(current, baseline):
    """Test new goals independently. Earlier active safety gates run separately."""
    failed = []
    for phase, fields in CHECKS.items():
        for field in fields:
            x, y = current[phase][field], baseline[phase][field]
            if not (np.isfinite(x) and np.isfinite(y) and 0.0 <= x < y):
                failed.append(f"{phase}_{field}")
    if current["whole"]["hz"] not in RATES or any(
        data[phase]["hz"] != current["whole"]["hz"]
        for data in (current, baseline)
        for phase in ("whole", "unloading")
    ):
        failed.append("clock")
    if (
        current["ring"]["recontacts"]
        or current["ring"]["positive_steps_20ms"] != current["ring"]["steps_20ms"]
    ):
        failed.append("ring_contact_interruptions")
    if current["whole"]["recontacts"]:
        failed.append("unloading_recontacts")
    return failed


def cross_check(result, audit, hz):
    silk.cross_check(result, audit, hz)
    r = result["ring"]
    first = r["first_step_20ms"]
    last = r["last_step"]
    if (
        r["steps_20ms"] != hz // 50
        or first != last + 1 - hz // 50
        or r["separation_step"] != last + 1
        or r["last_s"] != last / hz
        or r["separation_s"] != (last + 1) / hz
        or first < result["unloading"]["first_step"]
        or last > result["unloading"]["last_step"]
        or not np.isclose(
            r["mean_20ms_N"] * 0.020, r["impulse_20ms_Ns"], rtol=1e-12, atol=1e-14
        )
        or not 0.0 < r["last_N"] <= r["peak_20ms_N"]
        or not 0.0 < r["mean_20ms_N"] <= r["peak_20ms_N"] + 1e-12
    ):
        raise ValueError("Unverified final force window")
    if audit["channels"] != [
        "thumb",
        "index",
        "middle",
        "ring",
        "little",
        "palm",
    ] or audit["hand_order"] != ["right", "left"]:
        raise ValueError("Unexpected contact channel order")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def reference(hz):
    doc = json.loads((BASELINE / "verified_silk.json").read_text(encoding="utf-8"))
    if (
        doc["failures"]
        or sorted(t["hz"] for t in doc["trials"]) != list(RATES)
        or doc["assumptions"]["active_motor_indices"] != MOTORS.tolist()
        or any(
            doc["limits"][k] != LIMITS[k]
            for k in (
                "saturated_at",
                "velocity_filter_sigma_s",
                "excitation_highpass_Hz",
                "excitation_filter_order",
                "excitation_even_padding_s",
            )
        )
    ):
        raise ValueError("Incompatible Silk reference")
    for name, key in (
        ("silk_review.json", "review_sha256"),
        ("integration.json", "integration_sha256"),
        ("grasp.npz", "grasp_sha256"),
    ):
        if digest(BASELINE / name) != doc[key]:
            raise ValueError("Changed Silk reference " + name)
    trial = next(t for t in doc["trials"] if t["hz"] == hz)
    a = trial["audit"]
    report = a["silk"]
    if (
        trial["failures"]
        or a["failures"]
        or report["failures"]
        or report["hz"] != hz
        or silk.failures(report["current"], report["baseline"])
        or not a["balance"]["all_ten_clear"]
    ):
        raise ValueError("Unverified Silk trial")
    return trial


def baseline(hz):
    """Recompute without using the archived scores as a proxy for raw signals."""
    trial = reference(hz)
    audit = trial["audit"]
    with (BASELINE / f"accepted_{hz}.npz").open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        if trial["events"]["trace_sha256"] != checksum:
            raise ValueError("Changed Silk recording")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as z:
            scores = metrics(z, hz)
    cross_check(scores, audit, hz)
    for phase, fields in audit["silk"]["current"].items():
        for k, v in fields.items():
            if not np.isclose(scores[phase][k], v, rtol=1e-10, atol=1e-12):
                raise ValueError("Inconsistent reference " + phase + " " + k)
    return scores, checksum


def jerk_limits(hz):
    """Keep the lower RMS range gained in Silk, allowing small variations."""
    prior = reference(hz)["audit"]["silk"]["baseline"]["unloading"]
    return {k: prior[k] for k in ("jerk_right_rms", "jerk_both_rms")}


def jerk_failures(current, limits):
    return [
        "unloading_" + k
        for k, limit in limits.items()
        if not 0.0 <= current["unloading"][k] <= limit
    ]
