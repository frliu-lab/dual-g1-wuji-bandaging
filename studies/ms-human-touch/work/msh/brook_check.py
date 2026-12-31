"""Verify native Brook motion, cumulative slip, high-pass content and release.

Run with no arguments for fresh simulations. MSH_TRACE_DIR selects an existing
candidate_{2000,4000}.npz pair. In either mode the cold contact solver and
open-loop dynamics replay start from freshly rebuilt models.
"""

import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import json
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import balance_check
import balance_review
import brook_metrics as measure
import mujoco as mj
import numpy as np
import scipy
from alternate import scene
from alternate_fit import build
from balance import DAMPING, DT_CONTROL
from balance_check import _candidate, _sha, _write
from brook_metrics import BASELINE, LIMITS, MOTORS, RATES
from lift_plan import CENTER
from ripple_check import geometry
from silk_check import _check_replay, _integrate, _source


def verify(hz, tmp, source):
    if not np.array_equal(CENTER, measure.CENTER):
        raise ValueError("Roll reference differs from the grasp plan")
    if source is None:
        from brook import run

        with np.load(tmp / "grasp.npz", allow_pickle=False) as plan:
            model, z = run(hz, p=dict(plan))
        if abs(model.opt.timestep - 1.0 / hz) > 1.0e-12:
            raise ValueError("Wrong controller timestep")
        source = tmp
        np.savez(_candidate(source, hz), **z)
        del model, z

    # Verify the exact candidate with the original cold replay and all
    # previous acceptance criteria. Score the compressed output of that gate.
    row = balance_check.verify(hz, tmp, source)
    audit = row["audit"]
    before, digest = measure.baseline(hz)
    checked = tmp / f"checked_{hz}.npz"
    with np.load(checked, allow_pickle=False) as z:
        from brook import verify_commands
        from vale import verify_commands as prior_envelope

        ctrl = z["ctrl"]
        envelope = verify_commands(ctrl, hz)
        if verify_commands is not prior_envelope:
            prior_envelope(ctrl, hz)
        del ctrl
        now = measure.metrics(z, hz)
    measure.cross_check(now, audit, hz)
    failed = measure.failures(now, before)
    with np.load(tmp / "grasp.npz", allow_pickle=False) as plan:
        model, *_ = scene(hz, dict(plan))
    if not np.array_equal(model.geom("bandage").pos, np.zeros(3)):
        raise ValueError(
            "Free roll origin must coincide with the cylindrical surface center"
        )
    geom = {
        "baseline": geometry(model, BASELINE / f"accepted_{hz}.npz", before, hz),
        "current": geometry(model, checked, now, hz),
    }
    for key in measure.RING_FIELDS:
        field = "cold_" + key
        if not 0.0 < geom["current"][field] < measure.RING_CEILING_N:
            failed.append(field)
    prior = measure.reference(hz)["audit"]
    failed.extend(measure.cold_failures(audit, prior))
    limits = measure.jerk_limits(hz)
    failed.extend(measure.jerk_failures(now, limits))
    print(
        hz,
        "right ring",
        now["ring"],
        "whole",
        {k: now["whole"][k] for k in measure.CHECKS["whole"]},
        "failed",
        failed,
        flush=True,
    )
    if failed:
        raise ValueError((hz, "Brook acceptance", failed))
    audit["brook"] = {
        "hz": hz,
        "baseline_sha256": digest,
        "baseline": before,
        "current": now,
        "failures": failed,
        "geometry": geom,
        "unloading_jerk_limits": limits,
        "slew_envelope": envelope,
    }
    return row


def _review(tmp, doc):
    # balance_review calls its pending candidate 'balance' and compares it
    # against Soft. Run all of those checks, then report Brook versus Vale.
    report = balance_review.review(tmp, pending=doc)
    previous = json.loads((BASELINE / "verified_vale.json").read_text(encoding="utf-8"))
    path = BASELINE / "vale_review.json"
    if _sha(path) != previous["review_sha256"]:
        raise ValueError("Changed Vale diagnostics")
    old = json.loads(path.read_text(encoding="utf-8"))
    report["brook"] = report.pop("balance")
    report["brook_clock_delta"] = report.pop("balance_clock_delta")
    del report["soft"], report["soft_clock_delta"]
    report["vale"] = old["vale"]
    report["vale_clock_delta"] = old["vale_clock_delta"]
    report["comparison"] = "Brook minus Vale at the same physics frequency."
    report["change"] = {}
    for row in doc["trials"]:
        k = str(row["hz"])
        b = row["audit"]["brook"]
        if measure.failures(b["current"], b["baseline"]):
            raise ValueError("Unverified smoothness comparison")
        for label, score, digest in (
            ("vale", b["baseline"], b["baseline_sha256"]),
            ("brook", b["current"], row["events"]["trace_sha256"]),
        ):
            side = report[label][k]
            ring = side["digits"]["right_ring"]
            if (
                side["trace_sha256"] != digest
                or ring["bouts"][-1]["last_step"] != score["ring"]["last_step"]
                or ring["unloading_recontacts"] != score["ring"]["recontact_steps"]
                or side["scores"]["unload_recontacts"] != score["whole"]["recontacts"]
                or not np.isclose(
                    side["scores"]["max_digit_slip_mm"],
                    score["whole"]["max_digit_slip_mm"],
                    rtol=1.0e-10,
                    atol=1.0e-12,
                )
                or not np.isclose(
                    side["scores"]["whole_jerk_rad_s3"],
                    score["whole"]["jerk_both_rms"],
                    rtol=1.0e-10,
                    atol=1.0e-12,
                )
            ):
                raise ValueError("Unverified contact or jerk statistics")
            for window, key in (("whole", "whole"), ("unloading", "right_unloading")):
                excitation = side["phases"][key]["excitation"]
                value = score[window]
                if value["excitation_peak_change"] != excitation[
                    "peak_change"
                ] or not np.isclose(
                    value["excitation_tv"],
                    excitation["max_channel_total_variation"],
                    rtol=1.0e-10,
                    atol=1.0e-12,
                ):
                    raise ValueError("Independent excitation measurements disagree")
            side["smoothness"] = score
        change = balance_review.difference(report["vale"][k], report["brook"][k])
        change["smoothness"] = {
            phase: {
                field: b["current"][phase][field] - b["baseline"][phase][field]
                for field in fields
            }
            for phase, fields in measure.CHECKS.items()
        }
        report["change"][k] = change
    return report


def main():
    from brook import DIR

    source = _source()
    DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=DIR) as folder:
        tmp = Path(folder)
        np.savez(tmp / "grasp.npz", **build(scale=1.4, reach=-0.024))
        with ProcessPoolExecutor(max_workers=len(RATES)) as pool:
            jobs = [pool.submit(verify, hz, tmp, source) for hz in RATES]
            rows = [job.result() for job in jobs]
            replays = [pool.submit(_integrate, hz, tmp) for hz in RATES]
            doc = {
                "failures": [],
                "mujoco": mj.__version__,
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "daqp": version("daqp"),
                "clarabel": version("clarabel"),
                "source": "candidate_replay" if source else "controller_run",
                "grasp_sha256": _sha(tmp / "grasp.npz"),
                "limits": LIMITS,
                "trials": rows,
                "assumptions": {
                    "roll_mass_kg": 0.11,
                    "roll_diameter_mm": 48.0,
                    "width_mm": 200.0,
                    "initial_y_offset_mm": 0.0,
                    "sliding_mu": 0.8,
                    "spin_m": 0.004,
                    "rolling_m": 0.003,
                    "controller_s": DT_CONTROL,
                    "middle_ring_mcp_pip_dip_damping_Nms_rad": DAMPING,
                    "active_motor_indices": MOTORS.tolist(),
                    "unloading": "[reshift, rewithdraw)",
                    "sum_digit_slip_mm": "Sum the ten integrated digit slip distances. Strictly lower in both the log and the independently resolved contacts at each frequency.",
                    "max_digit_slip_mm": "Largest cumulative distance of any single digit, excluding palm sensors.",
                    "roll_horizontal_max_offset_mm": "Maximum length of the horizontal offset of the free roll center from lift_plan.CENTER across all native samples.",
                    "jerk_left_rms": "RMS over all left digit joints and native ticks after the same velocity smoothing as Vale. Strict decrease at 2000 Hz.",
                    "small_reversals_count": "Adjacent opposite-sign changes on the same excitation channel. Magnitude range defined in limits.",
                    "excitation_highpass_50Hz_abs_p95": "95th percentile with linear interpolation over the pooled absolute high-pass samples of all 76 channels.",
                    "excitation_highpass_50Hz_max_100ms_rms": "Maximum RMS over all complete 100 ms windows across all 76 channels. One native tick per shift.",
                    "ring": "All positive normal loads on the right ring finger count. Last 20 ms before the first zero after the final loaded sample. Signed gaps in mm are separate from force.",
                    "excitation_peak_change": "Largest absolute change of an actual muscle command between two native ticks, without filtering. Counts use strict >, per actuator and per tick.",
                    "excitation_hf_rms": "Butterworth SOS forward/backward on full native trace, "
                    "then window RMS over all 76 muscle channels. Strict decrease for the full trial at 4000 Hz.",
                    "excitation_tv": "Maximum over channels of summed absolute command changes. "
                    "Boundary changes count in the later step.",
                },
            }
            diagnostics = _review(tmp, doc)
            results = [job.result() for job in replays]
        for row, result in zip(rows, results):
            _check_replay(row, result)
        _write(
            tmp / "integration.json",
            {"mujoco": mj.__version__, "tolerance": 1.0e-9, "trials": results},
        )
        _write(tmp / "brook_review.json", diagnostics)
        doc["review_sha256"] = _sha(tmp / "brook_review.json")
        doc["integration_sha256"] = _sha(tmp / "integration.json")
        _write(tmp / "verified_brook.json", doc)
        # Publish the manifest last, after every clock and score clears.
        for hz in RATES:
            (tmp / f"checked_{hz}.npz").replace(DIR / f"accepted_{hz}.npz")
        for name in (
            "grasp.npz",
            "integration.json",
            "brook_review.json",
            "verified_brook.json",
        ):
            (tmp / name).replace(DIR / name)
        print("Verified both clocks", DIR / "verified_brook.json", flush=True)


if __name__ == "__main__":
    main()
