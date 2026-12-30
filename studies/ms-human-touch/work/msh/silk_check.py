"""Require contact replay, smoother unloading and continuous reintegration.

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
import balance_integration
import balance_review
import mujoco as mj
import numpy as np
import scipy
import silk_metrics as measure
from alternate_fit import build
from balance import DAMPING, DT_CONTROL
from balance_check import _candidate, _sha, _write
from silk_metrics import BASELINE, LIMITS, MOTORS, RATES


def _source():
    value = os.environ.get("MSH_TRACE_DIR")
    if value is None:
        return None
    if not value.strip():
        raise ValueError("Empty MSH_TRACE_DIR")
    source = Path(value).expanduser().resolve(strict=True)
    for hz in RATES:
        path = _candidate(source, hz)
        if not path.is_file():
            raise FileNotFoundError(path)
    return source


def verify(hz, tmp, source):
    if source is None:
        from silk import run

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
        now = measure.metrics(z, hz)
    measure.cross_check(now, audit, hz)
    failed = measure.failures(now, before)
    print(
        hz,
        "unloading",
        now["unloading"],
        "whole",
        now["whole"],
        "failed",
        failed,
        flush=True,
    )
    if failed:
        raise ValueError((hz, "Silk acceptance", failed))
    audit["silk"] = {
        "hz": hz,
        "baseline_sha256": digest,
        "baseline": before,
        "current": now,
        "failures": failed,
    }
    return row


def _integrate(hz, tmp):
    # This worker process has its own module instance. Select the fresh
    # staged grasp for the original Balance controls-only verifier.
    old = balance_integration.DIR
    try:
        balance_integration.DIR = tmp
        return balance_integration.replay(hz, tmp / f"checked_{hz}.npz")
    finally:
        balance_integration.DIR = old


def _check_replay(row, result):
    if (
        result["hz"] != row["hz"]
        or result["steps"] != row["audit"]["steps"]
        or result["trace_sha256"] != row["events"]["trace_sha256"]
        or result["direct_hand_or_roll_torque"]
        or result["resets"]
        or not all(
            0 <= result[k] <= 1.0e-9
            for k in (
                "max_abs_qpos_error",
                "max_abs_qvel_error",
                "max_abs_activation_error",
            )
        )
    ):
        raise ValueError("Controls-only replay failed or recording changed")


def _review(tmp, doc):
    # balance_review calls its pending candidate 'balance' and compares it
    # against Soft. Run all of those checks, then report Silk versus Balance.
    report = balance_review.review(tmp, pending=doc)
    previous = json.loads(
        (BASELINE / "verified_balance.json").read_text(encoding="utf-8")
    )
    path = BASELINE / "balance_review.json"
    if _sha(path) != previous["review_sha256"]:
        raise ValueError("Changed Balance diagnostics")
    old = json.loads(path.read_text(encoding="utf-8"))
    report["silk"] = report.pop("balance")
    report["silk_clock_delta"] = report.pop("balance_clock_delta")
    del report["soft"], report["soft_clock_delta"]
    report["balance"] = old["balance"]
    report["balance_clock_delta"] = old["balance_clock_delta"]
    report["comparison"] = "Silk minus Balance at the same physics frequency."
    report["change"] = {}
    for row in doc["trials"]:
        k = str(row["hz"])
        b = row["audit"]["silk"]
        if measure.failures(b["current"], b["baseline"]):
            raise ValueError("Unverified smoothness comparison")
        for label, score, digest in (
            ("balance", b["baseline"], b["baseline_sha256"]),
            ("silk", b["current"], row["events"]["trace_sha256"]),
        ):
            side = report[label][k]
            if (
                side["trace_sha256"] != digest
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
        change = balance_review.difference(report["balance"][k], report["silk"][k])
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
    from silk import DIR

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
        _write(tmp / "silk_review.json", diagnostics)
        doc["review_sha256"] = _sha(tmp / "silk_review.json")
        doc["integration_sha256"] = _sha(tmp / "integration.json")
        _write(tmp / "verified_silk.json", doc)
        # Publish the manifest last, after every clock and score clears.
        for hz in RATES:
            (tmp / f"checked_{hz}.npz").replace(DIR / f"accepted_{hz}.npz")
        for name in (
            "grasp.npz",
            "integration.json",
            "silk_review.json",
            "verified_silk.json",
        ):
            (tmp / name).replace(DIR / name)
        print("Verified both clocks", DIR / "verified_silk.json", flush=True)


if __name__ == "__main__":
    main()
