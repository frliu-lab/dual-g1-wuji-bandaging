"""Require contact replay, softer ring-finger release and continuous reintegration.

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
import mujoco as mj
import numpy as np
import ripple_metrics as measure
import scipy
from alternate import scene
from alternate_fit import build
from balance import DAMPING, DT_CONTROL
from balance_check import _candidate, _sha, _write
from ripple_metrics import BASELINE, LIMITS, MOTORS, RATES
from sense import Touch
from silk_check import _check_replay, _integrate, _source


def geometry(m, path, scores, hz):
    """Independently resolve the final 20 ms of load and next 100 ms of clearance.

    Compute minimum signed geometric distance over all three ring-finger
    contact shapes, including ticks when the solver has no active constraint.
    """
    roll = m.geom("bandage").id
    channels = Touch(m, roll, m.opt.timestep).channel_by_geom
    skins = {g for g, ch in channels.items() if ch == (0, 3)}
    if len(skins) != 3 or abs(m.opt.timestep - 1.0 / hz) > 1.0e-12:
        raise ValueError("Wrong ring-finger model or solver clock")
    r = scores["ring"]
    start = r["first_step_20ms"]
    sep = r["separation_step"]
    stop = sep + hz // 10 + 1
    window = slice(start, stop)
    with np.load(path, allow_pickle=False) as z:
        if stop > len(z["t"]):
            raise ValueError("Incomplete post-release history")
        q, v, ctrl, act, applied = (
            z[k][window] for k in ("q", "v", "ctrl", "act", "applied")
        )
        raw = z["raw"][window, 0, 3]
    d = mj.MjData(m)
    wrench = np.zeros(6)
    force = np.zeros(stop - start)
    gaps = np.zeros_like(force)
    for j, i in enumerate(range(start, stop)):
        d.time = i / hz
        d.qpos[:] = q[j]
        d.qvel[:] = v[j]
        d.ctrl[:] = ctrl[j]
        d.act[:] = act[j]
        d.qfrc_applied[:] = applied[j]
        d.qacc_warmstart.fill(0.0)
        mj.mj_forward(m, d)
        gaps[j] = 1e3 * min(mj.mj_geomDistance(m, d, g, roll, 2.0, None) for g in skins)
        for cid, c in enumerate(d.contact):
            if c.efc_address >= 0 and (
                (c.geom1 == roll and c.geom2 in skins)
                or (c.geom2 == roll and c.geom1 in skins)
            ):
                mj.mj_contactForce(m, d, cid, wrench)
                force[j] += max(0.0, wrench[0])
    width = sep - start
    err = float(np.abs(force - raw).max())
    positive = np.flatnonzero(gaps[width:] > 0.0)
    if (
        not err < 1.0e-6
        or not np.isfinite(gaps).all()
        or not len(positive)
        or not np.all(force[:width] > 0.0)
        or np.any(force[width:] > 0.0)
    ):
        raise ValueError("Unverified right ring-finger release")
    loaded = force[:width]
    return {
        "cold_last_N": float(loaded[-1]),
        "cold_mean_20ms_N": float(loaded.mean()),
        "cold_peak_20ms_N": float(loaded.max()),
        "cold_max_err_N": err,
        "last_gap_mm": float(gaps[width - 1]),
        "separation_gap_mm": float(gaps[width]),
        "after_20ms_gap_mm": float(gaps[width + hz // 50]),
        "after_100ms_gap_mm": float(gaps[-1]),
        "positive_gap_step": sep + int(positive[0]),
        "positive_gap_s": (sep + int(positive[0])) / hz,
    }


def verify(hz, tmp, source):
    if source is None:
        from ripple import run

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
        from ripple import verify_commands

        envelope = verify_commands(z["ctrl"], hz)
        now = measure.metrics(z, hz)
    measure.cross_check(now, audit, hz)
    failed = measure.failures(now, before)
    with np.load(tmp / "grasp.npz", allow_pickle=False) as plan:
        model, *_ = scene(hz, dict(plan))
    geom = {
        "baseline": geometry(model, BASELINE / f"accepted_{hz}.npz", before, hz),
        "current": geometry(model, checked, now, hz),
    }
    for key in measure.CHECKS["ring"]:
        field = "cold_" + key
        if not geom["current"][field] < geom["baseline"][field]:
            failed.append(field)
    limits = measure.jerk_limits(hz)
    failed.extend(measure.jerk_failures(now, limits))
    print(
        hz,
        "right ring",
        now["ring"],
        "excitation peaks",
        [now[w]["excitation_peak_change"] for w in ("whole", "unloading")],
        "failed",
        failed,
        flush=True,
    )
    if failed:
        raise ValueError((hz, "Ripple acceptance", failed))
    audit["ripple"] = {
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
    # against Soft. Run all of those checks, then report Ripple versus Silk.
    report = balance_review.review(tmp, pending=doc)
    previous = json.loads((BASELINE / "verified_silk.json").read_text(encoding="utf-8"))
    path = BASELINE / "silk_review.json"
    if _sha(path) != previous["review_sha256"]:
        raise ValueError("Changed Silk diagnostics")
    old = json.loads(path.read_text(encoding="utf-8"))
    report["ripple"] = report.pop("balance")
    report["ripple_clock_delta"] = report.pop("balance_clock_delta")
    del report["soft"], report["soft_clock_delta"]
    report["silk"] = old["silk"]
    report["silk_clock_delta"] = old["silk_clock_delta"]
    report["comparison"] = "Ripple minus Silk at the same physics frequency."
    report["change"] = {}
    for row in doc["trials"]:
        k = str(row["hz"])
        b = row["audit"]["ripple"]
        if measure.failures(b["current"], b["baseline"]):
            raise ValueError("Unverified smoothness comparison")
        for label, score, digest in (
            ("silk", b["baseline"], b["baseline_sha256"]),
            ("ripple", b["current"], row["events"]["trace_sha256"]),
        ):
            side = report[label][k]
            ring = side["digits"]["right_ring"]
            if (
                side["trace_sha256"] != digest
                or ring["bouts"][-1]["last_step"] != score["ring"]["last_step"]
                or ring["unloading_recontacts"] != score["ring"]["recontact_steps"]
                or side["scores"]["unload_recontacts"] != score["whole"]["recontacts"]
            ):
                raise ValueError("Unverified release statistics")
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
        change = balance_review.difference(report["silk"][k], report["ripple"][k])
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
    from ripple import DIR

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
                    "ring": "All positive normal loads on the right ring finger count. Last 20 ms before the first zero after the final loaded sample. Signed gaps in mm are separate from force.",
                    "excitation_peak_change": "Largest absolute change of an actual muscle command between two native ticks, without filtering. Counts use strict >, per actuator and per tick.",
                    "excitation_hf_rms": "Butterworth SOS forward/backward on full native trace, "
                    "then window RMS over all 76 muscle channels.",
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
        _write(tmp / "ripple_review.json", diagnostics)
        doc["review_sha256"] = _sha(tmp / "ripple_review.json")
        doc["integration_sha256"] = _sha(tmp / "integration.json")
        _write(tmp / "verified_ripple.json", doc)
        # Publish the manifest last, after every clock and score clears.
        for hz in RATES:
            (tmp / f"checked_{hz}.npz").replace(DIR / f"accepted_{hz}.npz")
        for name in (
            "grasp.npz",
            "integration.json",
            "ripple_review.json",
            "verified_ripple.json",
        ):
            (tmp / name).replace(DIR / name)
        print("Verified both clocks", DIR / "verified_ripple.json", flush=True)


if __name__ == "__main__":
    main()
