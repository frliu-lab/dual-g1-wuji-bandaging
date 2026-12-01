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
    return {key: report[key] for key in ("closest_overlap", "ideal_clasp_engaged_s","physical_snap_pressed_s",
            "closest_snap_after_wrap","snap_peak_button_force_n","ideal_seam_constraints_active",
            "free_hold_max_abs_radial_gap_mm", "free_hold_max_winding_error_turns",
            "peak_finger_fabric_force_n", "warnings") if key in report} | {"file": path.name}


def coupled(path):
    report = json.loads(path.read_text())
    keys = ("source", "maximum_material_turns_before_release", "peak_rigid_penetration_mm",
            "worst_pair", "closest_wrapped_seam", "engaged_s", "free_hold_radial_error_mm",
            "first_20mm_tracking_error_s", "max_spool_tracking_error_mm", "opposed_handle_contact_s",
            "initial_grasp_registration_error_mm", "static_gravity_wrench_screen","warnings",
            "peak_b_self_penetration_mm", "spool_right_middle_penetration_mm",
            "stand_release_s", "opposed_after_stand_release_s", "free_hold_winding_error_turns",
            "spool_turns_before_first_20mm_slip","material_turns_before_first_20mm_slip",
            "loaded_support_before_grasp_loss_s","longest_unassisted_clasped_fit_s",
            "completed_rollout","numerical_failure_s","arm_saturated_s","peak_motor_tracking_error_rad",
            "release_observation_s","tail_fixtures_released","active_seam_guidance_s",
            "actual_cloth_fixture_release_s","distal_button_control_s","requested_release_observation_s",
            "net_turns_during_opposed_handle_contact_before_slip","preloss_peak_rigid_penetration_mm","preloss_middle_penetration_mm",
            "snap_closest_after_wrap","snap_peak_right_hand_press_n","snap_seated_at_end","ideal_seam_constraints_active",
            "stop_initial_hand_penetration_mm","stop_peak_hand_penetration_mm","stop_peak_normal_n",
            "support_initial_penetration_mm","support_preloss_penetration_mm","support_worst",
            "support_other_penetration_mm","support_peak_single_contact_n",
            "longest_continuous_opposed_arc_turns","net_opposed_arc_all_turns",
            "receiving_source","receiving_pad_contact_s","receiving_opposed_contact_s","longest_loaded_support_dressing_and_carry_s",
            "longest_simultaneous_dual_grip_s","receiving_transfer_ready","worst_b_self_contact",
            "initial_dressing_to_skin_gap_mm","longest_loaded_dressing_on_wound_during_carry_s")
    result = {key: report[key] for key in keys if key in report}
    result["file"] = path.name
    result["scope"] = report["scope"]
    label=report.get("full_configuration_label",path.stem)
    result["corrected_manikin_elbow"] = "_elbowfix" in label
    if "_holdonly" in label:
        result.pop("free_hold_radial_error_mm", None)
        result.pop("free_hold_winding_error_turns", None)
        result["scope"] = "Stationary grip screen"
    if "requested_release_observation_s" in report and "snap_seated_at_end" in report:
        result["five_second_end_to_end_checks"]={
            "rollout_completed":bool(report.get("completed_rollout") and not any(report["warnings"])),
            "one_turn_with_opposed_grip":report.get("net_turns_during_opposed_handle_contact_before_slip",0.)>=1.,
            "cloth_wrapped_before_grasp_loss":report.get("material_turns_before_first_20mm_slip",0.)>=.95,
            "no_spool_middle_penetration":report["spool_right_middle_penetration_mm"]<=1.e-6,
            "no_tested_external_rigid_penetration":report["peak_rigid_penetration_mm"]<=1.e-6,
            "no_tested_b_self_penetration":report["peak_b_self_penetration_mm"]<=1.e-6,
            "no_unintended_support_penetration":report.get("support_other_penetration_mm",0.)<=1.e-6,
            "four_hands_made_task_contact":all(t>0. for t in report["hand_object_contact_s"].values()),
            "support_dressing_and_carry_loaded_together":(report["longest_loaded_support_dressing_and_carry_s"]>=.1-1.e-8
                if "longest_loaded_support_dressing_and_carry_s" in report else None),
            "supported_dressing_on_wound_while_carrying":(report["longest_loaded_dressing_on_wound_during_carry_s"]>=.1-1.e-8
                if "longest_loaded_dressing_on_wound_during_carry_s" in report else None),
            "pressed_mechanical_snap":report["engaged_s"] is not None and report["snap_peak_right_hand_press_n"]>.01
                                      and not any(report["ideal_seam_constraints_active"]),
            "released_and_retained_for_five_seconds":bool(report["tail_fixtures_released"] and report["snap_seated_at_end"]
                                            and report.get("longest_unassisted_clasped_fit_s",0.)>=5.-1.e-8)}
        result["passed_five_second_end_to_end"]=all(result["five_second_end_to_end_checks"].values())
    return result


def prewrapped(path):
    record=json.loads(path.read_text())
    keys=("press","profile","initial_axial_offset_mm","longitudinal_rest_shortening","open_jaws","captured_under_pressure",
          "retained_unassisted_s","window_s","peak_button_force_n","free_hold_radial_error_mm","free_hold_winding_error_turns",
          "fixture_active_at_end","withdraw_contact_samples","warnings")
    result={key:record[key] for key in keys}
    result["file"]=path.name
    result["passed_local_fit"]=bool(record["press"] and record["captured_under_pressure"] and
        record["window_s"]>=5. and record["retained_unassisted_s"]>=record["window_s"]-1.e-8 and
        not any(record["fixture_active_at_end"]) and not record["withdraw_contact_samples"] and not any(record["warnings"]) and
        record["free_hold_radial_error_mm"]<=5. and record["free_hold_winding_error_turns"]<=.05)
    return result


if __name__ == "__main__":
    summary = dict(scope="Kinematic sweeps, finger/mandrel tests and coupled dual-G1 cloth diagnostics",
                   sweeps=[sweep(path) for path in sorted(OUT.glob("dual_spool*handclear*.json"))],
                   clasp_trials=[clasp(path) for path in sorted(OUT.glob("spool_orbit*loaded*bench.json"))],
                   prewrapped_local_fit=[prewrapped(path) for path in sorted(OUT.glob("prewrapped_snap_profile*.json"))
                                         if "_strain" in path.stem],
                   coupled_trials=[coupled(path) for path in sorted(OUT.glob("dual_spool_integrated_cloth_replay*.json"))])
    (OUT / "spool_and_clasp_contact_trials.json").write_text(json.dumps(summary, indent=2)+"\n")
