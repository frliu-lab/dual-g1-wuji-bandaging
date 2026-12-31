"""Recompute the ten contact histories from the aligned model."""

from concurrent.futures import ProcessPoolExecutor

import brook_metrics as measure
import numpy as np
from balance_audit import audit
from balance_check import _sha
from brook_clearance import trials, write_report


def check(trial):
    from brook import DIR
    from vale_skin import SHIFT_MM, aligned_scene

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
    measure.cross_check(trial["audit"]["brook"]["current"], report, hz)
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
    measure.validate_contact(out, trial, SHIFT_MM)
    ref = measure.reference(hz)
    _, prior = measure.aligned_reference(ref, SHIFT_MM)
    errors = measure.cold_failures(out, prior)
    if errors:
        raise ValueError((hz, "aligned slip", errors))
    return out


def main():
    from brook import DIR

    verified = trials(DIR)
    with ProcessPoolExecutor(max_workers=2) as pool:
        result = list(pool.map(check, verified))
    write_report(DIR / "brook_contact.json", result)


if __name__ == "__main__":
    main()
