"""Recompute the ten contact histories from the aligned model."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from balance_audit import audit
from balance_check import _sha
from vale import DIR
from vale_metrics import cross_check
from vale_skin import SHIFT_MM, aligned_scene


def check(trial):
    hz = trial["hz"]
    path = DIR / f"accepted_{hz}.npz"
    digest = _sha(path)
    if digest != trial["events"]["trace_sha256"]:
        raise ValueError("Changed motion")
    with np.load(DIR / "grasp.npz") as g:
        m, *_ = aligned_scene(hz, dict(g))
    with np.load(path) as f:
        report = audit(m, dict(f))
    info = report["balance"]
    if (
        report["failures"]
        or not info["all_ten_clear"]
        or not info["stage_improved"]
        or report["unintended_pairs"]
        or report["joint_overshoot_rad"] > 0
    ):
        raise ValueError((hz, "aligned contact check", report["failures"]))
    cross_check(trial["audit"]["vale"]["current"], report, hz)
    out = {
        key: report[key]
        for key in (
            "steps",
            "solved_steps",
            "checked_loaded_contacts",
            "max_full_cone_usage",
            "penetration_mm",
            "unintended_pairs",
            "joint_overshoot_rad",
            "whole_trace_surface_slip_mm",
            "max_slip_mm",
            "whole_trace_peak_cone",
            "max_constraint_force_error_N",
            "failures",
        )
    }
    out.update(
        hz=hz,
        trace_sha256=digest,
        local_x_shift_mm=SHIFT_MM,
        saturated_steps=info["current"]["whole"]["saturated_steps"],
    )
    return out


if __name__ == "__main__":
    manifest = json.loads((DIR / "verified_vale.json").read_text(encoding="utf-8"))
    if manifest["failures"] or sorted(t["hz"] for t in manifest["trials"]) != [
        2000,
        4000,
    ]:
        raise ValueError("Invalid manifest")
    with ProcessPoolExecutor(max_workers=2) as pool:
        result = list(pool.map(check, manifest["trials"]))
    (DIR / "vale_contact.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
