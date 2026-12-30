"""Compare native muscle excitation chatter and final handover jerk.

The 76 command channels are the hand actuators in the original MS-Human-700
model. Statistics include inactive muscles, all simulation ticks and the last
sample. High-pass and jerk filters see the whole trace before phase selection.
"""

import hashlib
import json

import numpy as np
from scipy.signal import butter, sosfiltfilt

if __package__:
    from . import balance_review as review
else:
    import balance_review as review


MOTORS = np.r_[43:81, 124:162]
BASELINE = review.DIR
RATES = review.RATES
CUTOFF_HZ = 50.0
ORDER = 4
PAD_S = 0.1
CHECKS = {
    "whole": ("excitation_tv", "excitation_hf_rms"),
    "unloading": (
        "jerk_both_rms",
        "jerk_right_rms",
        "excitation_tv",
        "excitation_hf_rms",
    ),
}
LIMITS = dict(
    review.gate.LIMITS,
    excitation_highpass_Hz=CUTOFF_HZ,
    excitation_filter_order=ORDER,
    excitation_even_padding_s=PAD_S,
    strict_decrease_vs_balance=CHECKS,
)


def highpass(ctrl, hz):
    """Zero-phase Butterworth high-pass response on the 76 actual excitations."""
    x = np.asarray(ctrl, dtype=float)
    if hz not in RATES or x.ndim != 2 or x.shape[1] != 162 or len(x) <= PAD_S * hz:
        raise ValueError("Expected a native-clock (n,162) command record")
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite muscle command")
    sos = butter(ORDER, CUTOFF_HZ, fs=hz, btype="highpass", output="sos")
    return sosfiltfilt(
        sos, x[:, MOTORS], axis=0, padtype="even", padlen=round(PAD_S * hz)
    )


def _window(u, hf, motion, lo, hi, recontacts):
    # Count a command transition in the window containing the later tick.
    delta = np.abs(np.diff(u[max(0, lo - 1) : hi], axis=0))
    tv = delta.sum(axis=0)
    i, j = np.unravel_index(np.argmax(delta), delta.shape)
    band = hf[lo:hi]
    item = {
        "first_step": int(lo),
        "last_step": int(hi - 1),
        "steps": int(hi - lo),
        "excitation_tv": float(tv.max()),
        "excitation_tv_motor": int(MOTORS[tv.argmax()]),
        "excitation_peak_change": float(delta[i, j]),
        "excitation_change_step": int(max(1, lo) + i),
        "excitation_change_motor": int(MOTORS[j]),
        "excitation_hf_rms": float(np.sqrt(np.mean(band * band))),
        "excitation_hf_peak": float(np.abs(band).max()),
        "recontacts": int(recontacts),
    }
    for side in ("both", "right", "left"):
        item[f"jerk_{side}_rms"] = motion[side]["rms_jerk_rad_s3"]
        item[f"jerk_{side}_peak"] = motion[side]["peak_jerk_rad_s3"]
    return item


def metrics(z, hz):
    """Summarize a complete recording. Recontacts count only unloading fingers."""
    t = np.asarray(z["t"])
    n = len(t)
    if hz not in RATES or t.shape != (n,) or not np.array_equal(t, np.arange(n) / hz):
        raise ValueError("Expected both native timebase and sample order")
    e = review.gate.native._events(t, 1.0 / hz, z)
    if any(abs(float(z[k + "_start"]) - i / hz) > 1.0e-9 for k, i in e.items()):
        raise ValueError("Off-clock event")
    raw = review.gate._input(z, "raw", (n, 2, 6))
    if raw.min() < 0:
        raise ValueError("Invalid normal load")
    recontacts = []
    for side, (lo, hi) in enumerate(
        ((e["reshift"], e["rewithdraw"]), (e["shift"], e["withdraw"]))
    ):
        count = sum(
            len(review._contacts(raw[:, side, k], hz, lo, hi)["unloading_recontacts"])
            for k in range(5)
        )
        recontacts.append(count)
    v = review.gate._input(z, "v", (n, 90))
    motion = review.gate.soft.motion(v, hz, {k: i / hz for k, i in e.items()})
    ctrl = review.gate._input(z, "ctrl", (n, 162))
    if np.any(ctrl[:, np.setdiff1d(np.arange(162), MOTORS)]):
        raise ValueError("Unexpected actuator command")
    hf = highpass(ctrl, hz)
    u = ctrl[:, MOTORS]
    return {
        "whole": _window(u, hf, motion["whole"], 0, n, sum(recontacts)),
        "unloading": _window(
            u, hf, motion["unloading"], e["reshift"], e["rewithdraw"], recontacts[0]
        ),
    }


def failures(current, baseline):
    """Require all six same-clock reductions, with no weighting between metrics."""
    failed = []
    for phase, fields in CHECKS.items():
        for key in fields:
            a, b = current[phase][key], baseline[phase][key]
            if not (np.isfinite(a) and np.isfinite(b) and 0 <= a < b):
                failed.append(f"{phase}_{key}")
    return failed


def baseline(hz):
    """Read the paired reference and recompute its scores from the verified trace."""
    doc = json.loads((BASELINE / "verified_balance.json").read_text(encoding="utf-8"))
    if (
        doc["failures"]
        or sorted(x["hz"] for x in doc["trials"]) != list(RATES)
        or any(
            doc["limits"][k] != LIMITS[k]
            for k in ("saturated_at", "velocity_filter_sigma_s")
        )
    ):
        raise ValueError("Incompatible Balance reference")
    row = next(x for x in doc["trials"] if x["hz"] == hz)
    audit = row["audit"]
    b = audit["balance"]
    verdict = review.gate.compare(b["current"], b["baseline"])
    if (
        row["failures"]
        or audit["failures"]
        or b["hz"] != hz
        or not verdict["all_ten_clear"]
        or not verdict["stage_improved"]
    ):
        raise ValueError("Unverified Balance reference")
    with (BASELINE / f"accepted_{hz}.npz").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != row["events"]["trace_sha256"]:
            raise ValueError("Changed Balance reference")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as z:
            result = metrics(z, hz)
    cross_check(result, audit, hz)
    return result, digest


def cross_check(result, audit, hz):
    """Require identical native intervals and independent hand jerk summaries."""
    steps = audit["steps"]
    events = audit["events_s"]
    expected = {
        "whole": (0, steps),
        "unloading": tuple(round(events[k] * hz) for k in ("reshift", "rewithdraw")),
    }
    for phase, (lo, hi) in expected.items():
        r = result[phase]
        m = audit["soft"]["current"]["motion"][phase]
        if (r["first_step"], r["last_step"] + 1, r["steps"]) != (lo, hi, hi - lo):
            raise ValueError("Unverified phase timings")
        for side in ("both", "left", "right"):
            for stat in ("rms", "peak"):
                if not np.isclose(
                    r[f"jerk_{side}_{stat}"],
                    m[side][stat + "_jerk_rad_s3"],
                    rtol=1.0e-10,
                    atol=1.0e-12,
                ):
                    raise ValueError("Jerk differs from the original audit")
