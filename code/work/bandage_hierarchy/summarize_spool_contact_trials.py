"""Summarize measured sweep and clasp errors without joining independent trials."""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / "outputs/wuji_multiagent/bandage_v0"


def sweep(path):
    rows = json.loads(path.read_text())["interpolation_samples"]
    angles = np.unwrap([row["spool_angle"] for row in rows])
    worst = max(rows, key=lambda row: row["max_pen_mm"])
    return dict(file=path.name, samples=len(rows), turns=(angles[-1]-angles[0])/(2*np.pi),
                includes_b_self_collision="_self" in path.stem,
                max_abs_axial_error_mm=max((abs(row["axial_error_mm"]) for row in rows
                    if "axial_error_mm" in row), default=None),
                peak_penetration_mm=worst["max_pen_mm"], worst_pair=worst["pair"],
                peak_middle_spool_penetration_mm=max((row["spool_middle_pen_mm"] for row in rows
                    if "spool_middle_pen_mm" in row), default=None),
                guide_wrist_peak_error_mm=max(row["guide_wrist_error_mm"] for row in rows))


def clasp(path):
    report = json.loads(path.read_text())
    return {key: report[key] for key in ("closest_overlap", "ideal_clasp_engaged_s",
            "free_hold_max_abs_radial_gap_mm", "free_hold_max_winding_error_turns",
            "peak_finger_fabric_force_n", "warnings")} | {"file": path.name}


def coupled(path):
    report = json.loads(path.read_text())
    keys = ("source", "maximum_material_turns_before_release", "peak_rigid_penetration_mm",
            "worst_pair", "closest_wrapped_seam", "engaged_s", "free_hold_radial_error_mm",
            "first_20mm_tracking_error_s", "max_spool_tracking_error_mm", "opposed_handle_contact_s",
            "initial_grasp_registration_error_mm", "static_gravity_wrench_screen","warnings",
            "peak_b_self_penetration_mm", "spool_right_middle_penetration_mm",
            "stand_release_s", "opposed_after_stand_release_s", "free_hold_winding_error_turns",
            "spool_turns_before_first_20mm_slip","material_turns_before_first_20mm_slip")
    result = {key: report[key] for key in keys if key in report}
    result["file"] = path.name
    result["scope"] = report["scope"]
    result["corrected_manikin_elbow"] = "_elbowfix" in path.stem
    if "_holdonly" in path.stem:
        result.pop("free_hold_radial_error_mm", None)
        result.pop("free_hold_winding_error_turns", None)
        result["scope"] = "Stationary grip screen"
    return result


if __name__ == "__main__":
    summary = dict(scope="Kinematic sweeps, finger/mandrel tests and coupled dual-G1 cloth diagnostics",
                   sweeps=[sweep(path) for path in sorted(OUT.glob("dual_spool*handclear*.json"))],
                   clasp_trials=[clasp(path) for path in sorted(OUT.glob("spool_orbit*loaded*bench.json"))],
                   coupled_trials=[coupled(path) for path in sorted(OUT.glob("dual_spool_integrated_cloth_replay*.json"))])
    (OUT / "spool_and_clasp_contact_trials.json").write_text(json.dumps(summary, indent=2)+"\n")
