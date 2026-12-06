"""Archive contact and clearance results from the bedside handover sweep."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

root=Path(__file__).resolve().parents[2]
raw=root/"outputs/wuji_multiagent/bandage_v0"
media=root/"research_archive/media/bandage_v0"
rows=[]
parser=argparse.ArgumentParser()
parser.add_argument("--contact-follow",action="store_true",help="Archive the new tactile feedback and integrated snap trials only")
parser.add_argument("--pinch-handoff",action="store_true",help="Archive trials with receiver controller handoff")
parser.add_argument('--extend-parts',action='store_true',help='Keep previously published raw trials and append new trials in separate ZIPs')
args=parser.parse_args()
follow=args.contact_follow
prefix="bedside_pinch_handoff" if args.pinch_handoff else ("bedside_contact_follow" if follow else "bedside_handover")
with ZipFile(media/(prefix+"_evidence.zip"),"w",ZIP_DEFLATED) as bundle:
    for path in sorted(raw.glob("loaded_delivery_trial_*.json")):
        report=json.loads(path.read_bytes())
        config=report.get("configuration_suffix","")
        if "_swept" not in config: continue
        if args.pinch_handoff and "_pinchhandoff" not in config: continue
        if follow and not any(k in config for k in ("_supportfollow","_padforcefollow","_tailforcefollow","_predictlead","_bedsidewrap")): continue
        init=report["conditional_grip_initialization"]
        row=dict(source=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                 config=config,stance=init.get("bedside_result"),initial_grasp=init.get("stage_result"))
        if init.get("entry_selection") is not None: row["entry_selection"]=init["entry_selection"]
        if init.get("initial_presentation") is not None: row["initial_presentation"]=init["initial_presentation"]
        if init.get("park_arm_fit") is not None: row["park_arm_fit"]=init["park_arm_fit"]
        if init.get("support_fit") is not None: row["support_fit"]=init["support_fit"]
        if init.get("support_stance_fit") is not None: row["support_stance_fit"]=init["support_stance_fit"]
        if init.get("prototype_drum_mass_kg") is not None: row["prototype_drum_mass_kg"]=init["prototype_drum_mass_kg"]
        if init.get("palm_stop_geometry"): row["palm_stop_geometry"]=init["palm_stop_geometry"]
        for t in report["trials"]:
            for k in ("pinch_repair_started_s","pinch_repair_stage","tray_lift_attempts","tray_lift_started_s","tray_lift_clock","measured_tail_lift_mm","initial_lift_fixture_n","worst_slip_components","first_limit_violation","end_s","longest_four_hand_contact_s","peak_slip_during_reception_mm","maximum_episode_spool_slip_mm",
                      "longest_press_while_holding_reel_s","longest_measured_press_s","solver_failure","solver_retries",
                      "loaded_reception_s","loaded_reception_with_pressure_s","bedside_handoff_gate_opened","commanded_wrap_angle_rad",
                      "bedside_handoff_s","initial_lead_placement_gap_m","minimum_lead_placement_gap_m","minimum_loaded_lead_gap_m","terminal_delivered_to_forearm","transfer_path",
                      "closure_press_armed","release_started_s","pressure_acquired_s","first_press_loss","pressure_fault_duration_s","pressure_gap_after_first_press_s","pressure_gap_after_pickup_s","peak_spool_slip_before_withdrawal_mm"):
                row[k]=t.get(k)
            f=t["flexible_plant"]
            for metric in ("peak_feed_torque_nm","peak_unserved_couple_nm","thumb_fixed_lip_penetration_mm","receiver_wrist_roll_penetration_mm","receiver_middle_press_index_penetration_mm","right_middle_pair_penetration_mm"):
                if f.get(metric) is not None: row[metric]=f[metric]
            row["pregrasp_reference_fraction"]=t.get("pregrasp_reference_fraction")
            row["deepest_furniture"]=f.get("deepest_furniture")
            row["deepest_receiver_core"]=f.get("deepest_receiver_core")
            for metric in ("maximum_lift_reference_fraction","loaded_tail_clear_s","opposed_geometric_clear_s","index_guide_penetration_mm"):
                if t.get(metric) is not None:
                    row[metric]=t[metric]
            if t.get("index_edge_started_s") is not None:
                row["index_edge_started_s"]=t["index_edge_started_s"]
                row["index_edge_seated"]=t["index_edge_seated"]
            for metric in ("web_crossed_tray","web_tray_top_penetration_mm","thumb_tray_penetration_mm","longest_loaded_lift_with_clearance_s","clear_lead_transfer_started_s","peak_lift_spool_slip_mm","peak_lift_handle_slip_mm","thumb_rail_penetration_mm"):
                row[metric]=t.get(metric)
            row["peak_handle_slip_during_reception_mm"]=t.get("peak_handle_slip_during_reception_mm")
            row["maximum_episode_handle_slip_mm"]=t.get("maximum_episode_handle_slip_mm")
            row["worst_a_self_penetration_mm"]=f.get("worst_a_self_penetration_mm")
            for k in ("inner_clip","peak_inner_clip_n","final_inner_clip_n"): row[k]=f.get(k)
            for k in ("peak_carrier_middle_n","pickup_rest","peak_pickup_rest_n","max_rest_after_handoff_n","worst_b_self_penetration_mm","deepest_b_self","min_pinky_forearm_clearance_mm","worst_same_robot_interhand_penetration_mm","worst_bedside_furniture_penetration_mm","worst_cross_robot_penetration_mm","longest_two_digit_tail_load_s","longest_opposing_tail_pinch_s",
                      "peak_receiving_hand_core_penetration_mm","warnings","physical_snap","peak_material_turns","closest_snap_after_turn_m",
                      "measured_snap_engagement","longest_released_fit_s","terminal_shelf_peak_n","first_cross_contact","deepest_cross_contact",
                      "turns_at_snap","reel_turns_since_placement","dressing_aware_fit","snap_row","unstretched_snap_spacing_m","skin_circumference_m","target_snap_spacing_m","inner_vertices_connected_to_axle","measured_reel_turns_after_handoff","peak_reel_turns_after_handoff"):
                row[k]=f.get(k)
            measured=t.get("loaded_reception_s",0)
            overlap=t.get("loaded_reception_with_pressure_s",0)
            row["fraction_of_loaded_reception_with_pressure"]=overlap/measured if measured and overlap is not None else None
            row["pressure_during_all_measured_reception"]=bool(
                measured and overlap is not None and abs(measured-overlap)<1e-8)
            row["reception_under_5mm_with_continuous_pressure_and_clearance"]=bool(
                row["pressure_during_all_measured_reception"] and
                (f.get("longest_opposing_tail_pinch_s") or 0)>0 and
                t.get("peak_slip_during_reception_mm") is not None and
                t["peak_slip_during_reception_mm"]<=5 and
                t.get("peak_handle_slip_during_reception_mm") is not None and t["peak_handle_slip_during_reception_mm"]<=5 and
                f.get("peak_receiving_hand_core_penetration_mm")==0 and
                f.get("worst_cross_robot_penetration_mm")==0)
            pin_audit=t.get("pin_audit") or {}
            if pin_audit:
                row["pin_audit"]={k:v for k,v in pin_audit.items() if "sweep" not in k}
                for stage in ("initial_sweep","grasp_sweep"):
                    if stage in pin_audit:
                        row["pin_audit"][stage+"_peak_interference_mm"]=max(
                            (pair[2] for step in pin_audit[stage] for pair in step["contacts"]),default=0.)
            pin_removed=(pin_audit.get("initial_centerline_threaded") and pin_audit.get("verified_top_exit_s") is not None) if "_traceunthread" in config else (pin_audit.get("initial_threaded") and pin_audit.get("lifted_clear_under_grasp_s") is not None)
            row["loaded_handoff_and_lift_pass"]=bool(
                ("_outboardeyelet" not in config or (len(pin_audit.get("initial_sweep",[]))==21 and
                 all(not point["contacts"] for point in pin_audit["initial_sweep"]))) and
                ("_parkingeyelet" not in config or pin_removed) and
                row["reception_under_5mm_with_continuous_pressure_and_clearance"] and
                t.get("web_crossed_tray") is False and
                all(t.get(k) is not None and t[k]<=5. for k in ("peak_lift_spool_slip_mm","peak_lift_handle_slip_mm")) and t.get("thumb_rail_penetration_mm")==0 and
                (t.get("longest_loaded_lift_with_clearance_s") or 0)>=.08 and (t.get("loaded_tail_clear_s") or 0)>=.08 and (t.get("opposed_geometric_clear_s") or 0)>=.08 and
                round(t.get("longest_four_hand_contact_s") or 0,9)>.080 and t.get("bedside_handoff_gate_opened") and
                t.get("peak_handle_slip_during_reception_mm") is not None and t["peak_handle_slip_during_reception_mm"]<=5 and
                t.get("pressure_acquired_s") is not None and t.get("pressure_gap_after_first_press_s")==0 and
                t.get("pressure_gap_after_pickup_s")==0 and
                all(f.get(k)==0 for k in ("worst_a_self_penetration_mm","worst_b_self_penetration_mm","worst_same_robot_interhand_penetration_mm","worst_bedside_furniture_penetration_mm")) and not any(f.get("warnings",[])))
            row["complete_episode_pass"]=bool(
                row["loaded_handoff_and_lift_pass"] and
                t.get("peak_spool_slip_before_withdrawal_mm") is not None and t["peak_spool_slip_before_withdrawal_mm"]<=5 and
                t.get("terminal_delivered_to_forearm") and t.get("closure_press_armed") and t.get("release_started_s") is not None and
                f.get("min_pinky_forearm_clearance_mm") is not None and f["min_pinky_forearm_clearance_mm"]>=0 and
                (not f.get("pickup_rest") or (f.get("max_rest_after_handoff_n") is not None and f["max_rest_after_handoff_n"]<.005)) and
                f.get("dressing_aware_fit") and f.get("inner_vertices_connected_to_axle")==0 and f.get("peak_receiving_hand_core_penetration_mm")==0 and
                f.get("worst_b_self_penetration_mm")==0 and f.get("worst_same_robot_interhand_penetration_mm")==0 and f.get("worst_bedside_furniture_penetration_mm")==0 and
                f.get("worst_a_self_penetration_mm")==0 and
                1.<=(f.get("turns_at_snap") or 0)<=1.05 and f.get("measured_snap_engagement") and
                (f.get("longest_released_fit_s") or 0)>=1.75 and not any(f.get("warnings",[])) and not t.get("solver_failure"))
        rows.append(row)
        bundle.write(path,"runs/"+path.name)
    for name in ("precontact_dressing_seed.json","precontact_controller_seed.json"):
        bundle.write(raw/name,"seeds/"+name)
    for name in ("bandage_hierarchy/check_dressing_delivery.py","bandage_hierarchy/replay_dual_spool_cloth.py",
                 "bandage_hierarchy/loaded_delivery_plant.py","bandage_hierarchy/check_snap_coupon.py","bandage_hierarchy/build_spool_payout.py","bandage_hierarchy/wound_surface.py","bandage_hierarchy/replay_fitted_bedside.ps1","bandage_hierarchy/archive_bedside_handover.py","bandage_hierarchy/bedside_transfer_path.py","bandage_hierarchy/contact_transfer_path.py","bandage_hierarchy/screen_contact_transfer.py","wuji_multiagent/joint_wbc.py"):
        bundle.write(root/"work"/name,"work/"+name)
    if args.pinch_handoff:
        bundle.write(root/"work/bandage_hierarchy/support_stance.py","work/bandage_hierarchy/support_stance.py")
        bundle.write(root/"work/bandage_hierarchy/plan_opposed_tab.py","work/bandage_hierarchy/plan_opposed_tab.py")
        for name in ("pickup_guide_witness.npz","pickup_guide_relief_check.json","pickup_tray_witness.npz","pickup_tray_material_check.json",
                     "same_side_loaded_contact.npz","same_side_loaded_contact_opposition.json",
                     "before_finger_entry.npz","before_finger_entry_opposition.json"):
            if (raw/name).is_file(): bundle.write(raw/name,"path_screen/"+name)
        for evidence in [*sorted(raw.glob("ledge*preshape.npz")), *sorted(raw.glob("ledge*preshape*_opposition.json")),
                         *sorted(raw.glob("notched_*entry.npz")), *sorted(raw.glob("notched_*entry*_opposition.json")),
                         *sorted(raw.glob("interlock_pressure_entry*.npz")), *sorted(raw.glob("interlock_pressure_entry*_opposition.json")),
                         raw/"forearm_support_645.npz"]:
            if evidence.is_file(): bundle.write(evidence,"path_screen/"+evidence.name)
        checkpoint=raw/"measured_padded_handoff.npz"
        if checkpoint.is_file(): bundle.write(checkpoint,"path_screen/"+checkpoint.name)
        for evidence in sorted(raw.glob("measured_padded_handoff_paths_*_r*.json")):
            bundle.write(evidence,"path_screen/"+evidence.name)
    def paired_passes(metric):
        passing_pairs={}
        for row in rows:
            if not row.get(metric): continue
            for step in ("500us","250us"):
                token="_"+step+"_"
                if token in row["config"]:
                    key=row["config"].replace(token,"_{step}_",1)
                    passing_pairs.setdefault(key,{})[step]=row["source"]
        return [pair for pair in passing_pairs.values() if len(pair)==2]
    reproduced=paired_passes("complete_episode_pass")
    text=json.dumps(dict(scope="Single-episode simulated approach and lead reception. Near-wound runs start from a separately recorded unloaded dressing state. Full acceptance requires contact, winding, mechanical closure and free release in the same run at both 0.5 and 0.25 ms.",accepted_full_wrap=bool(reproduced),reproduced_full_wrap_pairs=reproduced,reproduced_loaded_handoff_and_lift_pairs=paired_passes("loaded_handoff_and_lift_pass"),trials=rows),indent=2)
    bundle.writestr("summary.json",text)
    (media/(prefix+"_results.json")).write_text(text,encoding="utf8")
with ZipFile(media/(prefix+"_evidence.zip")) as bundle:
    assert bundle.testzip() is None
    if args.pinch_handoff:
        common=[f for f in bundle.infolist() if not f.filename.startswith("runs/")]
        runs=[f for f in bundle.infolist() if f.filename.startswith("runs/")]
        published=set()
        existing=sorted((path for path in media.glob(prefix+"_part*.zip") if path.stem[len(prefix+"_part"):].isdigit()),key=lambda path:int(path.stem[len(prefix+"_part"):])) if args.extend_parts else []
        for old in existing:
            with ZipFile(old) as previous:
                assert previous.testzip() is None
                for name in previous.namelist():
                    if name.startswith("runs/"):
                        assert previous.read(name)==bundle.read(name)
                        published.add(name)
        groups=[[]]
        size=0
        for entry in runs:
            if entry.filename in published: continue
            if size+entry.compress_size>2100000 and groups[-1]:
                groups.append([])
                size=0
            groups[-1].append(entry)
            size+=entry.compress_size
        for index,group in enumerate(groups,len(existing)+1):
            if not group: continue
            name=media/(prefix+f"_part{index:02d}.zip")
            with ZipFile(name,"w",ZIP_DEFLATED) as part:
                for f in [*common,*group]:
                    part.writestr(f.filename,bundle.read(f))
            with ZipFile(name) as part:
                assert part.testzip() is None
                published.update(k for k in part.namelist() if k.startswith("runs/"))
        assert published=={f.filename for f in runs}
print(len(rows))
