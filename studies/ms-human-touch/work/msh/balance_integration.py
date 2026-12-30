"""Replay both records from initial conditions using muscle excitations and arm torques alone."""

import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import mujoco as mj
import numpy as np
from alternate import ARM, DT_CONTROL, scene
from balance import DIR
from balance_projection import motors


def replay(hz, path):
    with np.load(DIR / "grasp.npz", allow_pickle=False) as f:
        model, data, _, _ = scene(hz, dict(f))
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as f:
            t, q, v, a, u, tau = [
                f[k] for k in ("t", "q", "v", "act", "ctrl", "applied")
            ]
    if not np.array_equal(t, np.arange(len(t)) / hz):
        raise ValueError("Nonuniform clock")
    if np.any(tau[:, np.setdiff1d(np.arange(model.nv), ARM)]):
        raise ValueError("Direct hand or roll torque")
    if np.any(u[:, np.setdiff1d(np.arange(model.nu), motors)]):
        raise ValueError("Unexpected actuator")
    if not all(np.isfinite(x).all() for x in (q, v, a, u, tau)):
        raise ValueError("Nonfinite record")
    stride = round(hz * DT_CONTROL)
    peaks = np.zeros(3)
    for k in range(len(t)):
        err = np.array(
            [
                np.max(abs(data.qpos - q[k])),
                np.max(abs(data.qvel - v[k])),
                np.max(abs(data.act - a[k])),
            ]
        )
        np.maximum(peaks, err, out=peaks)
        if peaks.max() > 1.0e-9 or data.warning.number.any():
            raise ValueError((hz, k, peaks))
        if k % stride == 0:
            mj.mj_forward(model, data)
        data.ctrl[:] = u[k]
        data.qfrc_applied[:] = tau[k]
        mj.mj_step(model, data)
    if data.warning.number.any() or abs(data.time - len(t) / hz) > 1.0e-8:
        raise ValueError("Integration warning or duration error")
    return dict(
        hz=hz,
        steps=len(t),
        trace_sha256=digest,
        max_abs_qpos_error=peaks[0],
        max_abs_qvel_error=peaks[1],
        max_abs_activation_error=peaks[2],
        direct_hand_or_roll_torque=False,
        resets=0,
    )


def main():
    manifest = json.loads((DIR / "verified_balance.json").read_text(encoding="utf-8"))
    if manifest["failures"] or {v["hz"] for v in manifest["trials"]} != {2000, 4000}:
        raise ValueError("Incomplete audit")
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs = [
            pool.submit(replay, hz, DIR / f"accepted_{hz}.npz") for hz in (2000, 4000)
        ]
        results = [job.result() for job in jobs]
    for obj in results:
        trial = next(v for v in manifest["trials"] if v["hz"] == obj["hz"])
        if trial["events"]["trace_sha256"] != obj["trace_sha256"]:
            raise ValueError("Recording changed")
    data = dict(mujoco=mj.__version__, tolerance=1.0e-9, trials=results)
    (DIR / "integration.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(data)


if __name__ == "__main__":
    main()
