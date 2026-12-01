"""Collect receiving-pose and free-reel checks for the late handoff experiments."""
import json
from pathlib import Path


def summarize(directory):
    results=[]
    for p in sorted(directory.glob("dual_spool_receiving_grasp_screen*_sensor*.json")):
        record=json.loads(p.read_text())
        candidates=[(s["path_fraction"],c) for s in record["samples"] for c in s["candidates"]]
        poses=[]
        for fraction,c in candidates:
            if not c["static_candidate"]: continue
            trials=c["isolated_receiving_hand_gravity_trials"]
            best=max(trials,key=lambda t:t["opposed_within_5mm_s"])
            approaches=c.get("local_finger_approach",{}).get("trials",[])
            poses.append(dict(path_fraction=fraction,shaft_z_mm=c["z_mm"],azimuth_deg=c["azimuth_deg"],
                              gravity_trials=len(trials),gravity_passes=sum(t["passed"] for t in trials),
                              best_loaded_time_s=best["opposed_within_5mm_s"],
                              straight_path_penetration_mm=c["straight_joint_approach"]["unintended_penetration_mm"],
                              local_approaches_tested=len(approaches),local_approaches_passed=sum(t["passed"] for t in approaches)))
        results.append(dict(file=p.name,screened_path_fractions=[s["path_fraction"] for s in record["samples"]],
                            candidates=len(candidates),qualified_static_poses=poses))
    return dict(scope="Stationary reel poses on a prescribed trajectory. Gravity trials isolate the receiving right hand, with a fixed wrist and no cloth load. Local approaches start near the handoff pose.",
                trials=results)


if __name__=="__main__":
    out=Path(__file__).resolve().parents[2]/"outputs/wuji_multiagent/bandage_v0"
    (out/"receiving_hand_load_trials.json").write_text(json.dumps(summarize(out),indent=2)+"\n")
