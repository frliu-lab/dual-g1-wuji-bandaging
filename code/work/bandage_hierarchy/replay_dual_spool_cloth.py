"""Drive the measured dual-G1 joint trajectory with a free cloth in the same MuJoCo scene."""
import argparse
import copy
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares, linprog, lsq_linear

from build_spool_payout import OUT, SOURCE, TARGET, build, split_strip


def numbers(values):
    return " ".join(map(str, values))


def stand_reaction(model,state,body):
    weld=model.equality("pickup_stand").id
    rows=(state.efc_type==mujoco.mjtConstraint.mjCNSTR_EQUALITY)&(state.efc_id==weld)
    generalized=np.zeros(model.nv)
    forces=np.zeros(state.nefc)
    forces[rows]=state.efc_force[rows]
    mujoco.mj_mulJacTVec(model,state,generalized,forces)
    d0=model.joint("bandage_spool_free").dofadr[0]
    jac,ang=np.zeros((3,model.nv)),np.zeros((3,model.nv))
    mujoco.mj_jac(model,state,jac,ang,state.xipos[body],body)
    return np.linalg.solve(np.vstack((jac,ang))[:,d0:d0+6].T,generalized[d0:d0+6])


def initial_grasp_wrench(model, state, correction=None):
    """Point-contact friction-pyramid screen for gravity on the loaded rigid spool."""
    spool_ids=[model.body(n).id for n in ("bandage_spool","payout_drum")]
    masses=model.body_mass[spool_ids]
    center=np.average(state.xipos[spool_ids],axis=0,weights=masses)
    target=np.r_[-masses.sum()*model.opt.gravity,np.zeros(3)]
    if correction is not None:
        target+=np.r_[correction[:3],correction[3:]/.04]
    cols,digits=[],[]
    jac_cols=[]
    for c in state.contact:
        if min(c.geom)<0 or c.dist>.0001:
            continue
        bodies=model.geom_bodyid[c.geom]
        if not any(b in spool_ids for b in bodies):
            continue
        finger=next((model.body(b).name for b in bodies if model.body(b).name.startswith("g1_b/wuji_left/")),"")
        if not finger:
            continue
        digit=finger.split("/l_")[-1].split("_")[0]
        if correction is not None:
            jac=np.zeros((3,model.nv))
            finger_body=bodies[0] if bodies[1] in spool_ids else bodies[1]
            mujoco.mj_jac(model,state,jac,None,c.pos,finger_body)
        sign=1 if bodies[1] in spool_ids else -1
        frame=sign*c.frame.reshape(3,3)
        for angle in np.arange(8)*np.pi/4:
            force=frame[0]+c.friction[0]*np.cos(angle)*frame[1]+c.friction[1]*np.sin(angle)*frame[2]
            cols.append(np.r_[force,np.cross(c.pos-center,force)/.04])
            digits.append(digit)
            if correction is not None:
                jac_cols.append(jac.T@force)
    if not cols:
        if correction is not None:
            return np.zeros(model.nv)
        return dict(contact_digits=[],residual_n=float(np.linalg.norm(target)))
    matrix=np.array(cols).T
    bounds=np.concatenate((np.c_[matrix,-np.ones(6)],np.c_[-matrix,-np.ones(6)],
                           [np.r_[np.equal(digits,d),0.] for d in sorted(set(digits))]))
    goals=np.r_[target,-target,np.full(len(set(digits)),4.)]
    if correction is not None:
        for digit in sorted(set(digits)):
            bounds=np.vstack((bounds,np.r_[-np.equal(digits,digit).astype(float),0.]))
            goals=np.r_[goals,-.7]
        objective=np.r_[np.full(len(cols),.0003),1.]
        result=linprog(objective,A_ub=bounds,b_ub=goals,bounds=(0,None),method="highs")
        return np.asarray(jac_cols).T@result.x[:-1] if result.success else np.zeros(model.nv)
    result=linprog(np.r_[np.zeros(len(cols)),1.],A_ub=bounds,b_ub=goals,bounds=(0,None),method="highs")
    return dict(contact_digits=sorted(set(digits)),residual_n=float(result.fun) if result.success else None,
                normal_cap_per_digit_n=4.,rigid_weight_n=float(np.linalg.norm(target)),torque_scale_m=.04)


def copy_robot_pose(source, destination, pose):
    state = mujoco.MjData(destination)
    for joint in range(source.njnt):
        name = source.joint(joint).name
        if not name.startswith(("g1_a/", "g1_b/")) and name != "training_elbow_hinge" and not (
                args.support_feedback and name=="dressing_pad_free"):
            continue
        size = 7 if source.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE else 1
        start = source.jnt_qposadr[joint]
        end = destination.joint(name).qposadr[0]
        state.qpos[end:end+size] = pose[start:start+size]
    return state


parser = argparse.ArgumentParser()
parser.add_argument("--search-reference",action="store_true",help="Fit actuator targets in a reduced free-spool grasp trial, then verify in the complete scene")
parser.add_argument("--fit-loaded",action="store_true",help="Refine a searched grasp with full-scene loaded rollouts")
parser.add_argument("--patch-stiffness",type=float,default=0.,help="Tangential pad feedback in N/m about the calibrated five-digit posture")
parser.add_argument("--patch-damping",type=float,default=0.,help="Tangential relative-velocity damping at each measured grip contact, in N s/m")
parser.add_argument("--restore-load",type=float,default=0.,help="Restore normal grip on unloaded opposing pads, in newtons")
parser.add_argument("--palm-follow",type=float,default=0.,help="Blend measured handle pose into a bounded carrying-wrist correction while evaluating the original orbit")
parser.add_argument("--pad-reach-mm",type=float,default=0.,help="Reacquire unloaded handle patches with bounded finger IK and calibrated actuator references")
parser.add_argument("--switch-reach",action="store_true",help="Blend pad reacquisition in when opposition is lost, and out after stable recovery")
parser.add_argument("--snap",action="store_true",help="Mount the contact-only detent prototype to the fabric")
parser.add_argument("--backing-window",action="store_true",help="Cut away fabric under the mechanical snap and sew split fabric edges to its backing")
parser.add_argument("--snap-profile",type=float,default=1.,help="Axial thickness multiplier of the contact-only snap prototype")
parser.add_argument("--band-prestrain",type=float,default=0.,help="Initial longitudinal rest-length shortening used for the complete strip, including the wound portion")
parser.add_argument("--arm-load-compensation",action="store_true",help="Compensate measured arm reaction and gravity using the bounded G1 motors during prescribed tracking")
parser.add_argument("--dynamic-arms",action="store_true",help="Integrate the two G1s' arm and waist joints under bounded tracking torques")
parser.add_argument("--gate-guide",action="store_true",help="Keep the guide on the clearance-checked route until both carried and material winding enter the closing phase")
parser.add_argument("--reaction-cap",type=float,help="Reserve drive authority by capping contact compensation at a fraction of the motor rating")
parser.add_argument("--forecast-grip",action="store_true",help="Choose bounded five-finger posture corrections from loaded, moving full-scene forecasts")
parser.add_argument("--grip-clock",action="store_true",help="Slow orbital feed when measured opposing digit contact is lost")
parser.add_argument("--orbit-seconds",type=float,default=4.,help="Duration of the same geometric orbit; release and observation keep their physical durations")
parser.add_argument("--release-proof-seconds",type=float,default=1.75,help="Duration of post-withdrawal observation in a full-sequence replay")
parser.add_argument("--contact-finish",action="store_true",help="Approach the physical button with the distal pad and release the fixtures only after detected seating")
parser.add_argument("--roll-trim-deg",type=float,default=0.,help="Redistribute palm roll about the shaft without changing the planned reel center")
parser.add_argument("--reel-servo",type=float,default=0.,help="Use measured reel-center tracking error to compensate the loaded grasp offset at the carrying wrist")
parser.add_argument("--handoff-screen-only",action="store_true",help="Screen right-thumb/index receiving poses on the occupied roll without running a dynamic execution")
parser.add_argument("--opposite-handle",action="store_true",help="Model a second receiving handle on the opposite end of the spindle")
parser.add_argument("--handoff-waist",action="store_true",help="Include waist and both arms in the static handoff screen while preserving the carrying wrist")
parser.add_argument("--handoff-base-yaw",type=float,default=0.,help="Screen a closer receiving stance with the requested yaw offset")
parser.add_argument("--late-handoff",action="store_true",help="Screen later portions of the orbit reached by the finger-support applicator")
parser.add_argument("--sensor-handoff",action="store_true",help="Target the actual thumb and index tactile pads and retract the other fingers in the receiving pose screen")
parser.add_argument("--tripod-handoff",action="store_true",help="Add a staggered middle fingertip contact to resist reel tipping")
parser.add_argument("--gravity-handoff",action="store_true",help="Align the receiving pinch line with the projected gravity vector")
parser.add_argument("--verify-handoff-paths",action="store_true",help="Reconstruct and independently replay archived local approaches on the double-ended reel")
parser.add_argument("--receiving-approach",type=Path,help="Guide the right hand along an archived local approach while the left hand carries the reel")
parser.add_argument("--receiver-mass-g",type=float,default=30.,help="Simulated mass of the second handle in grams")
parser.add_argument("--verify-roles",action="store_true",help="Measure simultaneous loaded support, dressing contact and carrying during winding")
parser.add_argument("--follow-dressing",action="store_true",help="Track the initial dressing contact in the moving forearm frame with A's right arm")
parser.add_argument("--screen-dressing-placement",action="store_true",help="Audit and solve contact poses for placing the grasped dressing at the wound")
parser.add_argument("--probe-dressing-delivery",type=Path,help="Drive a screened dressing delivery with the dressing released to gravity")
parser.add_argument("--pickup-delivery-seed",action="store_true",help="Start the placement subtask from the verified lifted-dressing checkpoint for robot A and the dressing")
parser.add_argument("--pickup-elbow",action="store_true",help="Also restore the supported forearm angle and velocity from the lifted-dressing checkpoint")
parser.add_argument("--wbc-delivery",action="store_true",help="Run joint inverse-dynamics WBC for force-gated delivery from the verified pickup")
parser.add_argument("--wrist-grip-bank",type=Path,help="Try a qualified centered dressing reference in joint WBC")
parser.add_argument("--blend-grip-torque",action="store_true",help="Let WBC adjust the qualified grasp torque within its normal correction range")
parser.add_argument("--stance-weight",type=float,choices=(20.,100.,400.),help="Add foot pose and leg posture tasks during grip transfer")
parser.add_argument("--carrier-checkpoint",action="store_true",help="Start B and the free spool at the measured 20 mm handle pickup for a conditional delivery test")
parser.add_argument("--carrier-load",type=float,choices=(.5,.85),help="Restore the carrier pickup references and require a fraction of the measured reel weight in the WBC")
parser.add_argument("--flat-carrier",type=Path,help="Transfer a qualified flat spindle and B-left finger policy into the two-robot delivery test")
parser.add_argument("--screen-loaded-orbit",type=Path,help="Screen the collision and reachability of the qualified spindle grasp along the registered orbit")
parser.add_argument("--plain-dressing",action="store_true",help="Use the original pickup dressing without the optional protruding pull tab")
parser.add_argument("--carrier-command-ramp",type=float,choices=(.025,.1,.25),help="Blend the receiving motor targets from measured joint position")
parser.add_argument("--dedicated-hand-servos",action="store_true",help="Drive the two carrying hands with their qualified position policies while WBC tracks the arms")
parser.add_argument("--patch-offset-mm",type=float,choices=(-20.,0.,20.),help="Steer the dressing over a fixed skin point, retaining part of its face for the pinch")
parser.add_argument("--surface-align",action="store_true",help="Align the held dressing face with the local skin normal during lowering")
parser.add_argument("--seat-patch",action="store_true",help="Adjust wrist along the forearm surface from the measured pad contact toward the marked skin")
parser.add_argument("--transfer-to-press",action="store_true",help="Release the lower fingertip and load the upper fingertip after measured skin support")
parser.add_argument("--pressure-servo",action="store_true",help="Use bounded normal displacement to close the remaining local wound gap after the delivery")
parser.add_argument("--observe-press-s",type=float,choices=(1.5,3.,8.),help="Extend the dynamic observation after the finger-to-surface transfer")
parser.add_argument("--raise-carrier-mm",type=float,choices=(35.,65.),help="Lift the B wrist during A's delivery and measure unsupported reel retention")
parser.add_argument("--settle-both-grasps",action="store_true",help="Wait for unsupported opposed grasps to settle before starting transport")
parser.add_argument("--forecast-carrier",action="store_true",help="Update the spindle hand from live wrist, finger and object state using the reduced payout model")
parser.add_argument("--grip-slip-feedback",action="store_true",help="Correct measured spindle displacement with thumb and index commands and switch from lifting to pressing after contact")
parser.add_argument("--press-tip-tracking",action="store_true",help="Use the same post-contact fingertip paths in whole-body and digit tracking")
parser.add_argument("--support-spindle",action="store_true",help="Place the carrying middle fingertip beneath the flat spindle")
parser.add_argument("--palm-rest",action="store_true",help="Add an open contact rest extending from the handle toward the carrying palm")
parser.add_argument("--contact-servo",type=float,choices=(1.5,3.,4.),help="Target per-digit handle preload in N with wrist-relative pose feedback")
parser.add_argument("--marked-press",action="store_true",help="Track the marked skin point and its measured separation while pressing")
parser.add_argument("--support-cradle",action="store_true",help="Establish support-hand contact and orientation before dressing contact")
parser.add_argument("--support-balance",action="store_true",help="Use planted feet and capture-point feedback on the robot supporting the patient")
parser.add_argument("--bedside-yaw",type=float,help="Prescribe a yaw for B while screening bedside clearance")
parser.add_argument("--support-drop-mm",type=float,choices=(8.,12.,16.),help="Lower the support robot pelvis at staging while registering both wrists and feet")
parser.add_argument("--cup-support",action="store_true",help="Regulate supporting finger contact with the moving forearm independently of the wrist")
parser.add_argument("--support-servo",action="store_true",help="Preserve the fitted support hand posture on dedicated finger position servos")
parser.add_argument("--support-hold-n",type=float,choices=(2.5,3.5,4.5),help="Support-hand target normal load in N after pad seating")
parser.add_argument("--backup-finger",action="store_true",help="Seat a second support digit before the receiving hand closes")
parser.add_argument("--pinch-clearance",action="store_true",help="Project receiving thumb and index commands away from each other and the reel core")
parser.add_argument("--seat-support",action="store_true",help="Register the supporting palm, middle and ring fingers to the forearm at staging")
parser.add_argument("--thumb-cradle",type=float,choices=(80.,92.,115.),help="Oppose the supporting thumb to the ring finger at a prescribed circumferential angle")
parser.add_argument("--elbow-bolster",action="store_true",help="Place a passive padded bedside support near the mannequin elbow")
parser.add_argument("--tube-wall-mm",type=float,choices=(1.,2.,3.),help="Conditional hollow polymer spindle prototype, wall thickness in mm")
parser.add_argument("--drum-flanges",action="store_true",help="Fit passive polymer side flanges to retain the wound strip axially")
parser.add_argument("--middle-rest",action="store_true",help="Fit an open support to the carrying hand's proximal middle finger")
parser.add_argument("--contour-mm",type=float,choices=(2.,4.,6.,8.),help="Maximum relief of a simulated open two-sided grip insert fitted to the finger surfaces")
parser.add_argument("--record-grasp",action="store_true",help="Save the measured loaded finger and spindle configuration after six seconds")
parser.add_argument("--calibrate-grasp-from",type=Path,help="Condition the initial pickup on a previously measured unsupported seated grasp")
parser.add_argument("--calibration-fraction",type=float,choices=(.1,.25,.5,.75,1.),default=1.)
parser.add_argument("--balance-fraction",type=float,choices=(.5,.8,1.),help="Fraction of static gravity moment counterbalanced by a modeled spindle end weight")
parser.add_argument("--lp-recovery",action="store_true",help="Retry infeasible or inaccurate tracking with a constrained linear program")
parser.add_argument("--tracking-lp",action="store_true",help="Preserve Cartesian and contact tracking in the fallback linear objective")
parser.add_argument("--friction-iterations",type=int,choices=(2,8,24),help="MuJoCo post-solve friction iterations in the free-delivery test")
parser.add_argument("--handle-impedance",type=float,choices=(.98,.995,.999),help="Conditional contact impedance restricted to spindle grasp surfaces")
parser.add_argument("--park-on-press",action="store_true",help="Hold a forearm-relative wrist pose and regulate normal contact after measured pressure")
parser.add_argument("--load-handover",action="store_true",help="Blend carrying torque into finger pressure and withdraw only under confirmed contact load")
parser.add_argument("--retain-press",action="store_true",help="Maintain the measured loaded finger posture with a bounded normal correction")
parser.add_argument("--patch-follow",action="store_true",help="Compensate drift of the wound relative to the loaded pad after the wrist parks")
parser.add_argument("--skin-wbc",action="store_true",help="Include the wound-pad reaction in whole-body inverse dynamics")
parser.add_argument("--loaded-roll",action="store_true",help="Advance a flexible bandage wound on the free axle throughout dressing delivery")
parser.add_argument("--guide-tail",action="store_true",help="Track and pinch the distal free cloth with the B right hand during the loaded delivery")
parser.add_argument("--sync-receiver",action="store_true",help="Stage an open grasp then close only after measured wound pressure")
parser.add_argument("--open-stage",action="store_true",help="Initialize the receiving fingers open and above the free cloth, before the pressure trigger")
parser.add_argument("--pull-tab",action="store_true",help="Attach a 1.8 g graspable end tab only to the flexible terminal edge")
parser.add_argument("--reach-tail",action="store_true",help="Coordinate waist and both arms while approaching the free end with the receiving digits")
parser.add_argument("--stage-receiver",action="store_true",help="Screen a collision-checked initial two-arm posture at the free cloth lead")
parser.add_argument("--neutral-carrier",action="store_true",help="Preserve the qualified left arm and waist posture when staging the receiving hand")
parser.add_argument("--balance-receiver",action="store_true",help="Re-center the feet under the loaded receiver posture while retaining a bent-knee stance")
parser.add_argument("--bedside",action="store_true",help="Screen an initial bedside stance with the dispenser near the forearm, before simulation")
parser.add_argument("--swept-bedside",action="store_true",help="Screen a 25 mm inter-robot margin over sampled delivery configurations")
parser.add_argument("--save-precontact",type=Path,help="Capture a measured pre-contact dressing state from a free delivery")
parser.add_argument("--near-wound-seed",type=Path,help="Initialize A and the free dressing from the recorded unloaded bedside state")
parser.add_argument("--separation-m",type=float,choices=(0.,.06,.10),default=0.,help="Additional horizontal separation of the two bedside stations")
parser.add_argument("--clearance-wbc",action="store_true",help="Constrain closing acceleration of nearby robot geometry during motion")
parser.add_argument("--cloth-force-feedback",action="store_true",help="Include measured cloth-on-rigid contact forces in inverse dynamics")
parser.add_argument("--support-follow",action="store_true",help="Follow the forearm with the supporting palm once a loaded contact is measured")
parser.add_argument("--seated-follow",action="store_true",help="Start support and fingertip regulation only once the marked wound is loaded")
parser.add_argument("--tail-force-follow",action="store_true",help="Retain the opposed terminal pinch in the receiving palm frame")
parser.add_argument("--edge-pinch",action="store_true",help="Approach opposite lateral edges of the bandage tab above the shelf")
parser.add_argument("--pinch-handoff",action="store_true",help="Transfer fingertip tracking from edge approach to the loaded hand-frame grasp")
parser.add_argument("--reacquire-pinch",action="store_true",help="Reopen and realign after loss of opposing receiving forces")
parser.add_argument("--digital-pregrasp",action="store_true",help="Pre-open only the receiving thumb and index, preserving the loaded carrier arm posture")
parser.add_argument("--clearance-mm",type=float,choices=(14.,22.,30.),default=14.,help="Inter-robot clearance target for the acceleration damper")
parser.add_argument("--receiver-clearance",action="store_true",help="Protect the receiving fingers from the reel and carrying hand")
parser.add_argument("--tuck-receiver",action="store_true",help="Park the unused middle, ring and little fingers of the receiving hand")
parser.add_argument("--face-tab",action="store_true",help="Align thumb and index on opposite broad faces of the sewn terminal tab")
parser.add_argument("--assembly-load",action="store_true",help="Measure loads from the movable strip and snap separately from external supports on the spindle")
parser.add_argument("--balance-feed",action="store_true",help="Track the carrier capture point over the support feet while tracking the handoff path")
parser.add_argument("--attitude-hold",action="store_true",help="Use measured spindle orientation and opposing fingertip forces to counter reel tilt in the palm frame")
parser.add_argument("--tripod",action="store_true",help="Seat the carrier middle finger at a third spindle contact and regulate its measured normal load")
parser.add_argument("--load-share",action="store_true",help="Distribute forearm support between the actual palm and finger contacts according to the elbow moment")
parser.add_argument("--relative-grasp",action="store_true",help="Track latched thumb and index contacts in the moving receiving palm frame in WBC")
parser.add_argument("--pickup-rest",action="store_true",help="Stage the exposed core on a passive bedside pedestal; the carrier must physically lift off before handoff")
parser.add_argument("--contact-clock",action="store_true",help="Time-scale measured wrist paths from actual fingertip load, roll slip, tracking error, and dressing pressure")
parser.add_argument("--audit-path",action="store_true",help="Audit full paired-grasp routes at 420 samples before execution")
parser.add_argument("--orbit-radius",type=float,choices=(.10,.12,.14,.16),default=.10)
parser.add_argument("--seated-sequence",action="store_true",help="Initiate carrier lift and receiver approach only under sustained dressing pressure with slip reserve")
parser.add_argument("--contact-path",action="store_true",help="Plan the two pinch contacts and free wrist orientation together with the loaded reel")
parser.add_argument("--park-gap-mm",type=float,choices=(0.,12.,16.,20.,25.,45.,65.),default=0.,help="Receiving fingers vertical parking offset before dressing pressure")
parser.add_argument("--finger-reflex",action="store_true",help="Apply local pinky joint clearance feedback at the simulation rate while preserving thumb/index commands")
parser.add_argument("--strict-screen",action="store_true",help="Record the first irrevocable slip, pressure or collision violation and stop after capturing its transient")
parser.add_argument("--surface-lock",action="store_true",help="Regulate wound position and the dressing surface orientation around the loaded patch")
parser.add_argument("--snapshot-only",action="store_true",help="Stop once the requested live handoff state has been saved")
parser.add_argument("--handoff-snapshot",help="Save the measured model and joint state at the four-hand gate for offline path diagnostics")
parser.add_argument("--hardware-force",action="store_true",help="Include cloth, tab and snap reaction forces missing from the rigid WBC model")
parser.add_argument("--side-entry",action="store_true",help="Choose a receiving stance at the accessible arm circumference that leaves the little finger outside the pinch")
parser.add_argument("--split-feed",action="store_true",help="Deliver the end while keeping the carrier on a separate path outside the forearm")
parser.add_argument("--guard-pinky",action="store_true",help="Plan the receiving little finger posture and constrain its clearance to the moving forearm")
parser.add_argument("--dress-fit",action="store_true",help="Size the precut material to the modeled arm and pad profile, and audit wrap contact against both surfaces")
parser.add_argument("--fit-strip",action="store_true",help="Place sewn snaps one physical forearm circumference apart including strip thickness")
parser.add_argument("--pivot-press",action="store_true",help="Reorient A around its loaded fingertip to clear B while pressing the dressing")
parser.add_argument("--compliant-transport",action="store_true",help="Yield the carrier wrist toward the measured reel displacement under receiving load")
parser.add_argument("--pivot-grasp",action="store_true",help="Roll the receiving wrist around the line between the two measured pinch tips during transfer")
parser.add_argument("--mount-clearance",action="store_true",help="Reserve clearance between the receiving wrist and the carrier digits during paired IK")
parser.add_argument("--park-carrier-digits",action="store_true",help="Clear the receiving wrist with the unused carrier ring and little fingers")
parser.add_argument("--paced-transport",action="store_true",help="Retain both wrist references across grip interruptions and pace transfer by measured slip")
parser.add_argument("--transport-together",action="store_true",help="Move both loaded wrists together until the free lead reaches the forearm")
parser.add_argument("--precut-finish",action="store_true",help="Use a free pre-cut strip with physical snap closing and hand withdrawal")
parser.add_argument("--plan-transfer",action="store_true",help="Screen a paired-arm IK path from the live handoff pose before advancing")
parser.add_argument("--choose-seam",action="store_true",help="Test alternative circumferential lead placement sites at the wound cross-section")
parser.add_argument("--surface-pinch",action="store_true",help="Aim the distal collision surfaces at opposite tab edges")
parser.add_argument("--surface-wrist",action="store_true",help="Center the receiving wrist with the measured pair of distal surfaces")
parser.add_argument("--stage-tab",action="store_true",help="Stage the receiver about the actual center and width of the sewn grip tab")
parser.add_argument("--feed-guide",action="store_true",help="Test a passive spring-loaded open strip outlet on the dispenser")
parser.add_argument("--lift-tail",action="store_true",help="Lift both B hands off the presentation tray after a measured pinch, before delivery")
parser.add_argument("--lift-grip",action="store_true",help="Use wrist-relative pressure-controlled fingertips during tray liftoff")
parser.add_argument("--orient-tab",action="store_true",help="Align the receiving wrist with the measured tab as it rotates under gravity")
parser.add_argument("--straddle-tab",action="store_true",help="Move around the exposed end and place each distal contact on its own side before closing")
parser.add_argument("--repair-pinch",action="store_true",help="Switch from approach to repositioning the index when two loaded digits are on the same face")
parser.add_argument("--lip-qp",action="store_true",help="Include live dispenser clearance in joint whole-body acceleration constraints")
parser.add_argument("--staged-standoff-mm",type=int,choices=(20,35),help="Stage and approach from the same outward jaw clearance offset")
parser.add_argument("--friction-pinch",action="store_true",help="Regulate extra finger preload using tangential force and local contact friction")
parser.add_argument("--park-arm-mm",type=int,choices=(4,8,12,25),help="Park only the receiving arm outside the dispenser before simulation")
parser.add_argument("--opposed-axis",action="store_true",help="Maintain reciprocal pinch forces along the chord connecting the measured pad anchors")
parser.add_argument("--knuckle-roll-deg",type=int,choices=(-15,-8,8,15),help="Roll the receiving palm around the initial thumb-index line before entry")
parser.add_argument("--outlet-tray",action="store_true",help="Present a level unrolled lead on a separate ledge with jaws on the spool outlet")
parser.add_argument("--quiet-offer",action="store_true",help="Stabilize the supply wrist in world coordinates until a measured tail lift begins")
parser.add_argument("--catch-pocket",action="store_true",help="Support the extended web and tab with a fixed broad ledge and open finger slot")
parser.add_argument("--docked-pickup",action="store_true",help="Grasp the free end while the spool is docked, then verify lift and unloaded rest before transfer")
parser.add_argument("--balanced-start",action="store_true",help="Use the established dual-robot posture as the start of the live extended lead reach")
parser.add_argument("--overhang-mm",type=int,choices=(15,25),help="Set the passive pickup pocket back from the terminal finger approach")
parser.add_argument("--open-side",action="store_true",help="Use a one-sided physical ledge opposite the receiving knuckles")
parser.add_argument("--tab-detent",action="store_true",help="Stage the backing between passive spring cheeks, then withdraw it under measured fingertip load")
parser.add_argument("--rail-setback-mm",type=int,choices=range(0,39),default=0)
parser.add_argument("--loaded-entry",action="store_true")
parser.add_argument("--fixed-relief-mm",type=int,choices=range(0,9),default=0)
parser.add_argument("--fixture-guard",action="store_true")
parser.add_argument("--clear-lead-transfer",action="store_true")
parser.add_argument("--guide-end-entry",action="store_true")
parser.add_argument("--palm-stop-gap-mm",type=float,choices=(.6,1.2),default=0.)
parser.add_argument("--feed-wrench",action="store_true")
parser.add_argument("--wrist-compliance",type=float,choices=(.4,.8),default=0.)
parser.add_argument("--patch-wrench-scale",type=float,choices=(.35,.7,1.),default=0.)
parser.add_argument("--capture-pinch",action="store_true")
parser.add_argument("--guard-press-finger",action="store_true")
parser.add_argument("--peel-force",action="store_true")
parser.add_argument("--lift-clear-web",action="store_true")
parser.add_argument("--peel-to-edge",action="store_true")
parser.add_argument("--support-during-lift",action="store_true")
parser.add_argument("--half-step",action="store_true")
parser.add_argument("--quarter-step",action="store_true")
parser.add_argument("--live-support-patches",action="store_true")
parser.add_argument("--thumb-braking",action="store_true")
parser.add_argument("--sweep-wrist",action="store_true")
parser.add_argument("--protected-entry",action="store_true")
parser.add_argument("--bilateral-middle",action="store_true")
parser.add_argument("--seated-lift",action="store_true")
parser.add_argument("--lift-reference",action="store_true")
parser.add_argument("--servo-feedback",action="store_true")
parser.add_argument("--adaptive-face",action="store_true")
parser.add_argument("--slip-admittance",action="store_true")
parser.add_argument("--yield-middle",action="store_true")
parser.add_argument("--bearing-stop",action="store_true")
parser.add_argument("--entry-snapshot")
parser.add_argument("--tension-lift",action="store_true")
parser.add_argument("--middle-clearance",action="store_true")
parser.add_argument("--support-continuity",action="store_true")
parser.add_argument("--outside-tab",action="store_true")
parser.add_argument("--pivot-receiver",action="store_true")
parser.add_argument("--entry-arm-ik",action="store_true")
parser.add_argument("--jaw-braking",action="store_true")
parser.add_argument("--underside-support",action="store_true")
parser.add_argument("--palm-under-arm",action="store_true")
parser.add_argument("--shared-support-load",action="store_true")
parser.add_argument("--bridge-support",action="store_true")
parser.add_argument("--palm-contact-servo",action="store_true")
parser.add_argument("--follow-skin-load",action="store_true")
parser.add_argument("--refit-entry",action="store_true")
parser.add_argument("--planned-patches",action="store_true")
parser.add_argument("--pressure-interlock",action="store_true")
parser.add_argument("--sampled-hands",action="store_true")
parser.add_argument("--thumb-notch",action="store_true")
parser.add_argument("--tray-depth-mm",type=int,choices=(4,12,20),default=0)
parser.add_argument("--lift-stance",action="store_true")
parser.add_argument("--unload-tray",action="store_true")
parser.add_argument("--contact-carry",action="store_true")
parser.add_argument("--metered-pickup",action="store_true")
parser.add_argument("--web-detent",action="store_true",help="Place the passive detent on the incoming web, clear of the reinforced grasp surface")
parser.add_argument("--clear-snapshot",action="store_true",help="Wait for an approach pose free of unintended receiver contacts before recording it")
parser.add_argument("--shoulder-space",action="store_true",help="Start with elbow redundancy solving measured shoulder-torso clearance at fixed palm pose")
parser.add_argument("--entry-offset-mm",type=float,help="Replay a collision-free screened approach at this measured tangential offset")
parser.add_argument("--rear-span-mm",type=int,choices=(24,40),help="Shorten the rear web support toward the carrying hand while retaining the distal pickup geometry")
parser.add_argument("--settle-pinch",action="store_true",help="Transfer load after bilateral normal force settles and ramp the lifting speed")
parser.add_argument("--center-pinch",action="store_true",help="Track measured average finger-to-material displacement at the receiver wrist")
parser.add_argument("--thin-jaw",action="store_true",help="Model a 2 mm diameter fixed guide rod at the same inner contact plane")
parser.add_argument("--reseat-tail",action="store_true",help="Recover tangential registration against the opposing loaded pad")
parser.add_argument("--transport-hold",action="store_true",help="Engage carrier attitude control when receiving fingers start lifting")
parser.add_argument("--predictive-lip-guard",action="store_true")
parser.add_argument("--load-paced-peel",action="store_true",help="Scale the two-hand lift rate with measured pinch and carrier slip margins")
parser.add_argument("--fixed-upstream",type=int,choices=(1,2,3,4),help="Recess only the rigid jaw by this many cloth rows")
parser.add_argument("--guide-cutback-mm",type=float,choices=(6.,9.,14.,18.),help="Shorten only the finger-facing end of the prototype dispenser lips")
parser.add_argument("--wait-outside",action="store_true",help="Keep the receiving wrist and two digits parked in world coordinates before pressure")
parser.add_argument("--park-index",action="store_true",help="Hold a clearance-preserving receiving index posture during descent of the free tab")
parser.add_argument("--early-index-guard",action="store_true",help="Use measured guide clearance to protect the index during parking")
parser.add_argument("--slotted-tray",action="store_true",help="Use a passive two-rail presentation tray with a 14 mm finger slot")
parser.add_argument("--drum-guard",action="store_true",help="Protect all receiving digits against both the spool and the guide before handoff")
parser.add_argument("--landing-shelf",action="store_true",help="Set a small outboard horizontal shelf below the initial free end")
parser.add_argument("--rolled-edge",action="store_true",help="Simulate a sewn cylindrical hem at the free end of the grip tab")
parser.add_argument("--patch-lift",action="store_true",help="Track the contacting phalanx and the deforming material triangle separately for each digit")
parser.add_argument("--peel-pickup",action="store_true",help="Lift along the measured strip direction to progressively unload the tray")
parser.add_argument("--pinch-force-n",type=float,choices=(.45,.85,1.2),help="Desired per-finger contact load for the material-tracking hand servo")
parser.add_argument("--radial-entry-mm",type=float,choices=(12.,24.),help="Approach the tab from outside the spool while dressing pressure settles")
parser.add_argument("--follow-pickup",action="store_true",help="Track motion of the loaded terminal tab with the receiving wrist")
parser.add_argument("--track-tail-frame",action="store_true",help="Keep the loaded wrist references continuous and regulate material-relative contact points during lift")
parser.add_argument("--guide-row",type=int,choices=(12,16),help="Position the guide farther upstream along the modeled bandage")
parser.add_argument("--surface-lift",action="store_true",help="Regulate pinch on the measured contact surfaces before moving the two wrists")
parser.add_argument("--contact-lift",action="store_true",help="Continue loaded joint commands with tactile correction during pickup")
parser.add_argument("--retain-preload",action="store_true",help="Preserve measured hand servo deflection through pinch-to-lift transition")
parser.add_argument("--folded-tab",action="store_true",help="Simulate a reinforced upright terminal grip flap")
parser.add_argument("--index-edge",type=float,choices=(2.,5.),help="Guide just the index fingertip around the exposed tab edge (mm standoff)")
parser.add_argument("--pinch-snapshot",type=Path,help="Record the flexible plant at the first loaded same-side grasp for contact planning")
parser.add_argument("--pregrasp-snapshot-s",type=float,help="Record the flexible plant before the receiving fingers touch the tab")
parser.add_argument("--entry-clearance",action="store_true",help="Avoid fastener jaws and tray during finger entry")
parser.add_argument("--planned-entry",type=Path,help="Track a measured pregrasp path with WBC and finger servos")
parser.add_argument("--planned-entry-force",action="store_true",help="Follow the moving tab faces and regulate opposed fingertip load after entry")
parser.add_argument("--planned-tip-servo",action="store_true",help="Bring measured thumb and index surfaces to the moving tab through WBC")
parser.add_argument("--steady-offer",action="store_true",help="Hold the dispensing wrist during a time-limited finger approach")
parser.add_argument("--park-at-handle",action="store_true",help="Park the open receiver relative to the carrying wrist until stable pressure, then pass outside the outlet")
parser.add_argument("--park-spare",action="store_true",help="Hold the staged non-grasping digits of B's receiving hand on dedicated servos")
parser.add_argument("--guide-clearance",action="store_true",help="Keep the receiving hand clear of measured dispenser lips and carrying palm throughout pregrasp")
parser.add_argument("--carrier-com",action="store_true",help="Track the carrying robot's actual horizontal mass center inside its foot support")
parser.add_argument("--phase-balance",action="store_true",help="Blend in mass-center stabilization after measured receiving contact")
parser.add_argument("--guide-channel",action="store_true",help="Use two passive spring contact stations on the protruding lead")
parser.add_argument("--inner-clip",action="store_true",help="Retain the inner end of the precut bandage with an open friction clip on the rotating hub")
parser.add_argument("--narrow-guide",action="store_true",help="Shorten the dispenser lips to expose the lateral edges of the terminal tab")
parser.add_argument("--edge-tray",action="store_true",help="Present the free tab beyond a narrow tray lip with access for both opposing digits")
parser.add_argument("--tab-offset-mm",type=float,choices=(10.,22.,32.),default=10.,help="Position of the terminal grip pad on its sewn backing")
parser.add_argument("--wound-stance",action="store_true",help="Screen bedside stances for distance from the receiving hand to the wound")
parser.add_argument("--present-height-mm",type=float,choices=(0.,40.,75.),default=0.,help="Raise the two-hand presentation with arm IK before physical pickup")
parser.add_argument("--carrier-wrench",action="store_true",help="Distribute gravity and slip correction at the measured spindle contact centers")
parser.add_argument("--predict-lead",action="store_true",help="Track the falling free end with a bounded velocity prediction")
parser.add_argument("--present-lead",action="store_true",help="Bring the dispenser toward the receiving hand during loaded dressing support")
parser.add_argument("--bedside-wrap",action="store_true",help="Carry the captured lead to the forearm and orbit under measured contact, with a physical snap")
parser.add_argument("--ankle-damping",action="store_true",help="Damp roll velocity of the loaded stance ankles")
parser.add_argument("--coupled-carrier",action="store_true",help="Track loaded spindle finger torques inside whole-body inverse dynamics")
parser.add_argument("--soft-servo-tracking",action="store_true",help="Use the carrier servo torque as a tracking cost within actuator limits")
parser.add_argument("--presentation-tray",action="store_true",help="Place a bedside shelf below the terminal edge for delayed pickup")
parser.add_argument("--catch-tray",action="store_true",help="Provide a wider recessed bedside tray below the hanging lead")
parser.add_argument("--pad-force-follow",action="store_true",help="Regulate the loaded upper fingertip in the moving pad frame")
parser.add_argument("--wound-guide",action="store_true",help="Close measured wound-to-pad error with a bounded forearm-relative wrist target")
parser.add_argument("--lead-rows",type=int,choices=(0,8,12,16,36,60,84),default=0,help="Initially unwound terminal rows of the same physical bandage")
parser.add_argument("--hanging-lead",action="store_true",help="Bend the free terminal lead toward gravity at setup")
parser.add_argument("--presentation-m",type=float,choices=(.08,.14,.20,.26),default=.14)
parser.add_argument("--register-receiver",action="store_true",help="Reconstruct the loaded wrist-to-spool transform after receiver staging")
parser.add_argument("--carrier-stance",type=float,choices=(20.,100.),help="Maintain carrying-robot pelvis and foot pose in the receiving posture")
parser.add_argument("--hold-tail",action="store_true",help="Switch to local receiving-digit control after measured two-digit cloth load")
parser.add_argument("--approach-mm",type=float,choices=(30.,60.,100.),help="Approach the marked arm with the loaded reel after measured pad pressure")
parser.add_argument("--anchor-gain",type=float,choices=(.5,1.,2.),help="Track the loaded pad and upper finger in the moving forearm frame through contact")
parser.add_argument("--roll-down",action="store_true",help="Rotate the pad toward the skin tangent around a measured contact during final seating")
parser.add_argument("--verified-transfer",action="store_true",help="Require sustained load and a 1 mm wound gap before lower-finger withdrawal")
parser.add_argument("--seating-feedback",action="store_true",help="Integrate measured patch-position error with a bounded wrist offset and contact unloading")
parser.add_argument("--pinch-preload-n",type=float,choices=(.5,1.,2.,3.),help="Per-finger normal preload and gravity feedforward for the unsupported spindle")
parser.add_argument("--torsion-radius-mm",type=float,choices=(1.,2.,3.,5.),help="Assumed effective torsional friction length of the finite fingertip contact")
parser.add_argument("--hang-angle",type=float,choices=(30.,60.,90.),default=0.,help="Initialize a loaded grasp tilted toward a gravity-balanced orientation")
parser.add_argument("--finger-seats-mm",type=float,choices=(1.,1.5,1.6,1.7,1.8,1.9,2.,2.1,2.2,2.3,2.4,2.5,3.,4.,6.),help="Height of open fingertip locating ridges on the simulated flat spindle")
parser.add_argument("--seat-clearance-mm",type=float,choices=(0.,.25,.5,.75,1.),default=.5,help="Free gap between fingertip surface sample envelope and retaining ridge")
parser.add_argument("--screen-prepress",action="store_true",help="End this candidate as soon as the prepress spindle-slip limit is exceeded")
parser.add_argument("--restore-grip-frame",action="store_true",help="Correct measured slip in the carrying wrist frame and pause feed outside tolerance")
parser.add_argument("--dressing-tactile-feedback",action="store_true",help="Track the held dressing with measured finger forces during WBC delivery")
parser.add_argument("--refine-delivery-path",type=Path,help="Subdivide previously screened placement paths and refine the transfer waypoint")
parser.add_argument("--delivery-standoff-m",type=float,default=0.,help="Stage B and the held spool together farther from the wound during A's dressing placement")
parser.add_argument("--dressing-base-shift",type=float,default=0.,help="Forward stance offset of the supporting robot for placement screening, in metres")
parser.add_argument("--receiving-onset",type=float,default=0.,help="Wait until this fraction of the nominal orbit before guiding the receiving wrist")
parser.add_argument("--finger-stop-mm",type=float,default=0.,help="Prototype with rounded axial finger stops placed outside the registered hand")
parser.add_argument("--reference-record",type=Path,help="Transfer actuator targets from a previous grasp-search result")
parser.add_argument("trajectory", type=Path)
parser.add_argument("--clasp-row", type=int, default=85)
parser.add_argument("--guide-tab",action="store_true",help="Track the moving seam with the right arm and articulated index")
parser.add_argument("--arm-anchor",action="store_true",help="Model the initial hold relative to the dynamic forearm")
parser.add_argument("--follow-forearm",action="store_true",help="Correct the carrying wrist using the moving forearm frame")
parser.add_argument("--protected-guide",action="store_true",help="Keep the guiding palm and free digits outside the arm and roll during seam tracking")
parser.add_argument("--support-feedback",action="store_true",help="Restore the dressing seed pose and use A's supporting palm to counter forearm displacement")
parser.add_argument("--steer-roll",action="store_true",help="Correct axial drift of the material with collision-aware carrying-arm IK")
parser.add_argument("--contact-grasp",action="store_true",help="Let only physical contacts carry the free spool")
parser.add_argument("--precut",action="store_true",help="Separate the finished length from the roll at the perforation")
parser.add_argument("--registered",action="store_true",help="Reconstruct the exact displaced orbit layout and verify initial grasp registration")
parser.add_argument("--loaded-grip-n",type=float,default=0.,help="Drive physical thumb/index actuators toward the handle with a normal-force reference")
parser.add_argument("--test-hold",action="store_true",help="Screen a 0.8 s stationary free-spool hold before a full replay")
parser.add_argument("--power-grasp",action="store_true",help="Fit the three remaining digits to the handle and actuate all five digits")
parser.add_argument("--shouldered-handle",action="store_true",help="Test a spool with 3 mm retaining lips on the two ends of its handle")
parser.add_argument("--isolate-handle",action="store_true",help="Remove fabric forces to isolate the cause of grasp loss in the stationary test")
parser.add_argument("--pickup-grip",action="store_true",help="Use the finger posture and local handle transform from the prior 20 mm simulated pickup")
parser.add_argument("--regrip-deg",type=float,default=0.,help="Screen a carrying-wrist approach rotated about the handle axis")
parser.add_argument("--transverse-grasp",type=int,choices=(-1,1),help="Test a five-digit handle grasp across the palm in a stationary screen")
parser.add_argument("--wrench-grip",action="store_true",help="Allocate gravity and pose-correction wrench to the active Wuji contacts")
parser.add_argument("--preload",action="store_true",help="Support the free spool during the first 250 ms of finger closure")
parser.add_argument("--seat-mm",type=float,default=0.,help="Move the grasp axially toward the drum in a stationary load-transfer trial")
parser.add_argument("--force-feedback",action="store_true",help="Trim each digit's closure from the measured handle normal load")
parser.add_argument("--shear-feedback",action="store_true",help="Add a friction-limited tangential correction for measured handle pose slip")
parser.add_argument("--gradual-transfer",action="store_true",help="Unload the spindle support over 400 ms before beginning the orbit")
parser.add_argument("--soft-contact",action="store_true",help="Test torsional handle friction using the model's existing 5 mm coefficient")
parser.add_argument("--balance-preload",action="store_true",help="Calibrate digit commands against the measured six-axis pickup support reaction")
parser.add_argument("--finger-saddle",action="store_true",help="Screen a separate handle prototype with two open finger supports")
parser.add_argument("--upper-rail",action="store_true",help="Place the load-bearing side of the open supports above the fingers")
parser.add_argument("--closed-loops",action="store_true",help="Screen a separate two-loop applicator with both fingers initially inserted")
parser.add_argument("--support-arc",type=float,default=250.,help="Included angle of the two open finger supports")
parser.add_argument("--support-gap-mm",type=float,default=3.,help="Radial clearance from the measured middle-phalange section")
parser.add_argument("--route-support",action="store_true",help="Route each open support strut around the registered hand meshes")
parser.add_argument("--enclose",action="store_true",help="Seat the shaft near the palm and curl the fingers onto distinct sides")
parser.add_argument("--brace-handle",action="store_true",help="Use the B-right index to support the underside of the shaft during the two-hand load-transfer screen")
parser.add_argument("--moving-brace",action="store_true",help="Track the handle underside during carry and then transfer the guide hand to the seam")
parser.add_argument("--guard-step",action="store_true",help="Recruit all guide fingers and check the worst active clearance before accepting a wrist step")
parser.add_argument("--clearance-watch",action="store_true",help="Maintain guide clearance before approach and after loss of the reel")
parser.add_argument("--settle-palm",action="store_true",help="Servo the supporting palm against forearm rotation about the elbow")
parser.add_argument("--centered-yoke",action="store_true",help="Test a separate prototype with the handle spanning both sides above the drum")
parser.add_argument("--fit-yoke-arm",action="store_true",help="Move the carrying wrist to keep the yoke drum centred on the planned orbit")
parser.add_argument("--pickup-lane-mm",type=int,choices=(25,45,65))
parser.add_argument("--ankle-balance",action="store_true")
parser.add_argument("--arm-braking",action="store_true")
parser.add_argument("--release-spare",action="store_true")
parser.add_argument("--unload-terminal",action="store_true")
parser.add_argument("--stationary-carrier",action="store_true")
parser.add_argument("--axial-mount",action="store_true")
parser.add_argument("--carry-patch",action="store_true")
parser.add_argument("--clear-mount",action="store_true")
parser.add_argument("--face-grip",action="store_true")
parser.add_argument("--contact-pivot",action="store_true")
parser.add_argument("--pin-approach",action="store_true")
parser.add_argument("--tracked-pinch",action="store_true")
parser.add_argument("--trace-unthread",action="store_true")
parser.add_argument("--share-pin-load",action="store_true")
parser.add_argument("--relieved-seat",action="store_true")
parser.add_argument("--qualify-pinch",action="store_true")
parser.add_argument("--tab-saddle",action="store_true")
parser.add_argument("--swivel-eyelet",action="store_true")
parser.add_argument("--outboard-eyelet",action="store_true")
parser.add_argument("--inspect-pin",action="store_true")
parser.add_argument("--bearing-pin",action="store_true")
parser.add_argument("--hold-aperture",action="store_true")
parser.add_argument("--guided-pin",action="store_true")
parser.add_argument("--pull-lip",action="store_true")
parser.add_argument("--support-velocity",action="store_true")
parser.add_argument("--level-eyelet",action="store_true")
parser.add_argument("--unload-pin",action="store_true")
parser.add_argument("--carry-velocity",action="store_true")
parser.add_argument("--extract-eyelet",action="store_true")
parser.add_argument("--parking-eyelet",action="store_true")
parser.add_argument("--clear-pinch-pads",action="store_true")
parser.add_argument("--backing-cradle",action="store_true")
parser.add_argument("--pivot-peel",action="store_true")
parser.add_argument("--separate-digits",action="store_true")
parser.add_argument("--transport-pads",action="store_true")
parser.add_argument("--middle-damping",action="store_true")
parser.add_argument("--web-takeup",action="store_true")
parser.add_argument("--material-entry",action="store_true")
parser.add_argument("--preplan-grasp",action="store_true")
parser.add_argument("--implicit-dynamics",action="store_true")
parser.add_argument("--capture-balance",action="store_true")
args = parser.parse_args()
if args.preplan_grasp and not (args.refit_entry and args.planned_entry):
    parser.error("--preplan-grasp requires --refit-entry and --planned-entry")
if args.capture_balance: args.ankle_balance=True
if args.ankle_balance: args.carrier_com=True
if args.adaptive_face and not (args.refit_entry and args.planned_entry):
    parser.error("--adaptive-face requires --refit-entry and a seed --planned-entry")
if args.bearing_stop and not args.palm_stop_gap_mm:
    parser.error("--bearing-stop requires --palm-stop-gap-mm")
if args.material_entry and not (args.planned_entry and (args.entry_snapshot or args.refit_entry)):
    parser.error("--material-entry requires the planned route and its measured snapshot")
if args.lift_reference and not (args.planned_entry and args.lift_tail):
    parser.error("--lift-reference requires --planned-entry and --lift-tail")
if args.bilateral_middle and not args.protected_entry:
    parser.error("--bilateral-middle requires --protected-entry")
if args.guide_channel and (not args.feed_guide or args.lead_rows<8):
    parser.error("The two-station outlet needs a feed guide and at least eight unrolled rows")
if args.thumb_cradle and not args.seat_support:
    parser.error("The thumb cradle needs supporting palm registration")
if args.backup_finger and not args.cup_support:
    parser.error("The backup digit uses the supporting hand contact servo")
if args.phase_balance and not args.carrier_com:
    parser.error("Phase-dependent stabilization needs the carrier COM task")
if args.pinch_force_n and not args.patch_lift: parser.error("Pinch force control requires tracked contact patches")
if ((args.patch_lift or args.follow_pickup) and not args.track_tail_frame) or (args.track_tail_frame and not (args.contact_lift and args.lift_grip)):
    parser.error("Patch lifting requires material-frame tracking, tactile lift and grip control")
if args.docked_pickup and not (args.pickup_rest and args.lift_tail and args.assembly_load): parser.error("--docked-pickup requires a measured rest, coordinated lift, and assembly load audit")
if args.rear_span_mm and (not args.catch_pocket or args.open_side): parser.error("--rear-span-mm requires the two-rail pocket")
if args.hold_aperture and not (args.patch_lift and args.pinch_force_n):
    parser.error("--hold-aperture requires loaded finger patches and a pinch force target")
if args.unload_terminal and not args.carry_patch:
    parser.error("--unload-terminal requires measured face patch tracking")
if args.axial_mount and (not args.clear_mount or args.swivel_eyelet):
    parser.error("--axial-mount requires a fixed clearance-checked mount")
if args.carry_patch and not (args.face_grip and args.hold_aperture and args.track_tail_frame and args.contact_lift):
    parser.error("--carry-patch requires opposed pad contact and grasp tracking")
if args.clear_mount and not (args.outboard_eyelet and args.face_grip and args.inspect_pin):
    parser.error("--clear-mount requires inspected outboard fixture and fingertip contact sensing")
if args.trace_unthread and not args.inspect_pin:
    parser.error("--trace-unthread requires pin inspection")
if args.share_pin_load and not (args.hold_aperture and args.extract_eyelet):
    parser.error("--share-pin-load requires grasp and extraction controllers")
if args.relieved_seat and not args.inspect_pin:
    parser.error("--relieved-seat requires the pin clearance sweep")
if args.qualify_pinch and not (args.extract_eyelet and args.hold_aperture):
    parser.error("--qualify-pinch requires axial extraction and aperture control")
if args.tab_saddle and not args.outboard_eyelet:
    parser.error("--tab-saddle requires a clearance-checked outboard eyelet")
if args.swivel_eyelet and not args.outboard_eyelet:
    parser.error("--swivel-eyelet requires the outboard fixture")
if args.outboard_eyelet and not args.inspect_pin:
    parser.error("--outboard-eyelet requires a measured clearance sweep")
if args.inspect_pin and not args.parking_eyelet:
    parser.error("--inspect-pin requires a parking eyelet")
if args.bearing_pin and not args.guided_pin:
    parser.error("--bearing-pin requires the monitored pin")
if args.guided_pin and not args.extract_eyelet:
    parser.error("--guided-pin requires eyelet extraction")
if args.pull_lip and (not args.parking_eyelet or args.folded_tab):
    parser.error("--pull-lip requires an unfolded eyelet tab")
if args.level_eyelet and not args.extract_eyelet:
    parser.error("--level-eyelet requires axial extraction")
if args.unload_pin and not args.extract_eyelet:
    parser.error("--unload-pin requires axial eyelet extraction")
if args.extract_eyelet and not (args.parking_eyelet and args.seated_lift):
    parser.error("--extract-eyelet requires a parking eyelet and seated lift")
if args.parking_eyelet and not (args.outlet_tray and args.catch_pocket and args.tab_offset_mm>=22):
    parser.error("--parking-eyelet requires an extended tab on an outlet tray")
if args.backing_cradle and not (args.outlet_tray and args.catch_pocket and args.tab_offset_mm>=22):
    parser.error("--backing-cradle requires an outlet tray, pickup pocket and extended tab")
if args.tab_detent and (not args.catch_pocket or args.tab_offset_mm<22): parser.error("--tab-detent requires an extended grip backing and pocket")
if args.web_detent and not args.tab_detent: parser.error("--web-detent requires --tab-detent")
if args.open_side and not args.catch_pocket: parser.error("--open-side requires --catch-pocket")
if args.overhang_mm and not args.catch_pocket: parser.error("--overhang-mm requires --catch-pocket")
if args.catch_pocket and not args.outlet_tray: parser.error("--catch-pocket requires --outlet-tray")
if args.outlet_tray and (args.lead_rows<12 or not args.feed_guide or not args.catch_tray):
    parser.error("--outlet-tray requires at least 12 lead rows, a feed guide, and a catch tray")
if args.guide_cutback_mm and (not args.feed_guide or args.narrow_guide):
    parser.error("Guide cutback requires the full-width feed guide")
if args.repair_pinch and not (args.straddle_tab and args.pull_tab):
    parser.error("Pinch repair uses distal collision surfaces and a physical tab")
if args.lift_grip and not args.lift_tail:
    parser.error("Pressure-regulated liftoff uses the measured tray-lift phase")
if (args.stage_tab or args.surface_pinch or args.surface_wrist) and not args.pull_tab:
    parser.error("Tab geometry tracking requires the sewn pull tab")
if args.transport_together and not (args.bedside_wrap and args.paced_transport):
    parser.error("Common wrist translation uses the paced bedside transfer controller")
if args.precut_finish and not args.transport_together:
    parser.error("Precut finishing follows the measured lead-to-forearm delivery")
if args.plan_transfer and not args.transport_together:
    parser.error("Transfer planning requires the paired wrist delivery controller")
if args.choose_seam and not args.plan_transfer:
    parser.error("Seam selection uses the paired-arm transfer planner")
if args.carrier_wrench and not (args.loaded_roll and args.dedicated_hand_servos):
    parser.error("Spindle contact feedback uses the flexible plant and dedicated carrying-hand servo")
if args.bedside_wrap and not (args.loaded_roll and args.guide_tail and args.clearance_wbc and args.transfer_to_press):
    parser.error("Bedside wrapping requires the flexible roll, guiding hand, clearance controller and measured pressure transfer")
if args.wound_guide and (args.patch_offset_mm is None or not args.wbc_delivery):
    parser.error("Wound guidance requires a registered patch offset and the delivery WBC")
if args.route_support and (not args.finger_saddle or args.closed_loops):
    parser.error("Support routing is for the open applicator")
if (args.support_arc!=250. or args.support_gap_mm!=3.) and not (args.finger_saddle and 140.<=args.support_arc<=300. and 1.<=args.support_gap_mm<=7.):
    parser.error("Open-support geometry requires a 140–300 degree arc and 1–7 mm radial clearance")
if args.contact_finish and not (args.snap and args.protected_guide and args.contact_grasp):
    parser.error("Contact-triggered finishing needs the physical snap and protected guide")
if args.release_proof_seconds<=0: parser.error("Release observation must be positive")
if args.closed_loops and not args.finger_saddle: parser.error("Closed loops require the finger support prototype")
if args.handoff_base_yaw and not (args.handoff_screen_only and args.handoff_waist):
    parser.error("A changed receiving stance requires the static two-arm screen")
if args.reel_servo and not (0<args.reel_servo<=30 and args.contact_grasp and not any((args.follow_forearm,args.steer_roll,args.palm_follow,args.roll_trim_deg))):
    parser.error("Reel servo needs independent carrying-wrist control and a positive gain up to 30 per second")
if args.roll_trim_deg and (abs(args.roll_trim_deg)>90 or args.palm_follow or args.follow_forearm or args.steer_roll):
    parser.error("Shaft roll trimming needs independent wrist control and at most 90 degrees")
if args.patch_damping and not (args.patch_stiffness and args.patch_damping>0): parser.error("Patch damping requires positive patch stiffness")
if args.snap_profile!=1 and not (args.backing_window and .25<=args.snap_profile<=1):
    parser.error("Thin snaps require cutout backing and a thickness ratio between .25 and 1")
if not 2.<=args.orbit_seconds<=10.:
    parser.error("Orbit duration must be 2–10 seconds")
if args.grip_clock and not (args.preload and args.pad_reach_mm and not args.gradual_transfer and not args.test_hold):
    parser.error("Contact-paced feed requires preloaded patch reacquisition in a full orbit")
if args.backing_window and not args.snap: parser.error("Backing windows require the mechanical snap")
if args.forecast_grip and not (args.patch_stiffness and args.power_grasp and args.arm_load_compensation and not args.dynamic_arms):
    parser.error("Grip forecasting requires calibrated five-digit patch feedback and prescribed arms with motor compensation")
if args.reaction_cap is not None and (not args.arm_load_compensation or not 0<=args.reaction_cap<=1):
    parser.error("Reaction cap requires arm compensation and a rating fraction between 0 and 1")
if args.gate_guide and (not args.protected_guide or args.moving_brace or not args.contact_grasp):
    parser.error("Phase gating requires the protected guide and measured spool grip")
if args.dynamic_arms and not args.arm_load_compensation:
    parser.error("Dynamic arms require bounded motor compensation")
if args.snap and not (args.precut and args.arm_anchor and args.contact_grasp):
    parser.error("Integrated snap trials require cuttable cloth, arm anchor and a free spool")
if args.switch_reach and not args.pad_reach_mm:
    parser.error("Contact-triggered switching requires pad reacquisition")
if args.settle_palm and not args.support_feedback:
    parser.error("Forearm settling requires support feedback")
if args.pad_reach_mm and not (0<args.pad_reach_mm<=4 and args.patch_stiffness):
    parser.error("Patch reacquisition requires patch feedback and 0–4 mm approach")
if args.palm_follow and not (0<args.palm_follow<=1 and args.contact_grasp and not args.follow_forearm and not args.steer_roll):
    parser.error("Measured palm correction requires a free spool, a 0–1 blend and its own wrist controller")
if args.clearance_watch and not (args.guard_step and args.gate_guide):
    parser.error("Clearance watch requires guarded, phase-gated guidance")
if args.guard_step and not args.protected_guide:
    parser.error("Guide step screening requires the protected guide")
if args.restore_load and not (args.patch_stiffness and 0<args.restore_load<=4):
    parser.error("Pad load restoration requires patch feedback and a target of at most 4 N")
if args.finger_stop_mm and not (14<=args.finger_stop_mm<=30 and args.contact_grasp):
    parser.error("Finger-stop radius must be 14–30 mm in a free-spool run")
if args.patch_stiffness and not (args.patch_stiffness>0 and args.reference_record and args.preload):
    parser.error("Pad feedback requires a positive stiffness, preload and saved finger reference")
if args.reference_record and (args.fit_loaded or not args.search_reference):
    parser.error("Reference transfer requires search-reference without refitting")
if args.fit_loaded and not args.search_reference:
    parser.error("Loaded refinement requires a searched reference")
if args.protected_guide and not args.guide_tab:
    parser.error("Protected guide requires guide-tab")
if args.steer_roll and args.follow_forearm:
    parser.error("Choose one carrying-arm tracking mode")
if (args.test_hold or args.loaded_grip_n) and not args.contact_grasp:
    parser.error("A grasp-load test requires a free spool")
if args.power_grasp and not args.loaded_grip_n:
    parser.error("Power grasp requires a finger load reference")
if args.isolate_handle and not args.test_hold:
    parser.error("The unloaded handle diagnostic is only available in the stationary test")
if args.pickup_grip and not args.contact_grasp:
    parser.error("Transferred grasp must be verified on a free spool")
if args.regrip_deg and not args.test_hold:
    parser.error("Regrip poses must pass the stationary screen before orbit planning")
if args.transverse_grasp and not (args.test_hold and args.power_grasp):
    parser.error("Transverse fitting requires a five-digit stationary grasp test")
if args.wrench_grip and not args.loaded_grip_n:
    parser.error("Wrench allocation requires actuated fingers")
if args.preload and not args.loaded_grip_n:
    parser.error("Preloading requires actuated fingers")
if args.seat_mm and not (args.contact_grasp and args.test_hold and 0<args.seat_mm<=50):
    parser.error("Axial seating requires a stationary free-spool test at 0–50 mm")
if args.force_feedback and not args.loaded_grip_n:
    parser.error("Force feedback requires a positive grip-load reference")
if args.shear_feedback and not args.force_feedback:
    parser.error("Shear feedback requires measured normal loads")
if args.gradual_transfer and not args.preload:
    parser.error("Gradual transfer requires the pickup support")
if args.balance_preload and not (args.preload and args.force_feedback):
    parser.error("Balanced preload needs support and digit normal-load measurement")
if args.finger_saddle and not (args.contact_grasp and args.loaded_grip_n):
    parser.error("Open supports require a freely moving spool with actuated gripping fingers")
if args.upper_rail and not args.finger_saddle:
    parser.error("Upper rails require the finger-support prototype")
if args.enclose and not args.transverse_grasp:
    parser.error("Finger enclosure requires a transverse grasp")
if args.moving_brace and not (args.brace_handle and args.protected_guide and args.contact_grasp):
    parser.error("Moving support requires the registered index support, free spool and protected guide")
if args.brace_handle and not (args.test_hold or args.moving_brace):
    parser.error("Bimanual support must pass the stationary transfer first")
if args.centered_yoke and not args.test_hold:
    parser.error("The yoke prototype requires a stationary grasp test before orbit planning")
if args.fit_yoke_arm and not args.centered_yoke:
    parser.error("Yoke arm registration requires the centered yoke")
record = json.loads(args.trajectory.read_text())
frames = record["interpolation_samples"]
model = mujoco.MjModel.from_xml_path(str(TARGET))
source = mujoco.MjModel.from_xml_path(str(SOURCE))
seed = np.load(OUT/"joint_b_pinchtab_rrt_path.npz")["qpos"][-1]
state = copy_robot_pose(source, model, seed)
support = np.load(OUT/"joint_a_left_near_elbow_support_palm_only_candidate.npz")
for item in support["joint_names"]:
    name = str(item)
    state.joint(name).qpos[:] = support["qpos"][source.joint(name).qposadr[0]]
state.joint("bandage_spool_free").qpos[:] = seed[source.joint("bandage_spool_free").qposadr[0]:][:7]
mujoco.mj_forward(model,state)
wrist = "g1_b/wuji_left/l_wrist"
relative = state.body("bandage_spool").xmat.reshape(3,3).T @ state.body(wrist).xmat.reshape(3,3)
center = state.geom("manikin_forearm").xpos.copy()
axis = state.body("training_forearm_dynamic").xmat.reshape(3,3) @ np.array([.34,-.17,-.04])
axis /= np.linalg.norm(axis)
base = state.joint("g1_b/floating_base").qpos
layout_center=center
if args.registered:
    match=re.search(r"_axial(-?[0-9.]+)(?=_|\.json)",args.trajectory.name)
    layout_center=np.asarray(record.get("orbit_center_world_m",center+(float(match[1])*.001 if match else 0.)*axis))
direction = layout_center[:2]-base[:2]
direction /= np.linalg.norm(direction)
layout = record["samples"][0]
if layout["base_yaw_deg"]:
    turn=Rotation.from_euler("z",layout["base_yaw_deg"],degrees=True)
    base[3:]=np.roll((turn*Rotation.from_quat(np.roll(base[3:],-1))).as_quat(),1)
base[:2] += layout["base_shift_m"]*direction + layout["base_lateral_m"]*np.array([-direction[1],direction[0]])
names = record["guard_joints"]
if not set(record["joint_names"]) <= set(names):
    raise ValueError("The input must include both arms and waist")
tracks = np.array([frame["guard_q_rad"] for frame in frames])
for name, value in zip(names, tracks[0], strict=True):
    state.joint(name).qpos[:] = value
mujoco.mj_forward(model,state)
rotation = state.body(wrist).xmat.reshape(3,3) @ relative.T
spool_pos = np.array(frames[0]["position_m"])
grasp_offset=np.asarray(record["initial_spool_to_wrist_offset_m"])
registration_error=np.linalg.norm(state.body(wrist).xpos-rotation@grasp_offset-spool_pos)
if args.registered and registration_error>1.e-5:
    raise ValueError(f"Reconstructed wrist/grasp differs from recorded spool by {1000*registration_error:.3f} mm")
if args.screen_loaded_orbit:
    if not args.registered: parser.error("New grasp orbit screening requires the registered task layout")
    from screen_loaded_spindle_orbit import run
    evidence=run(TARGET,OUT,model,state,record,relative,args.screen_loaded_orbit)
    (OUT/"qualified_grip_dual_arm_orbit_screen.json").write_text(json.dumps(evidence,indent=2))
    raise SystemExit(0)
if args.pickup_grip:
    pickup_model=mujoco.MjModel.from_xml_path(str(OUT/"joint_spool_grasp_static_z0p78_axisx_root0p55_rooty0p1_rootyawm30p0_spoolz0p702_handle_variant.xml"))
    pickup=mujoco.MjData(pickup_model)
    pickup.qpos[:]=np.load(OUT/"joint_handle_pickup_20mm_joint_pass_qpos.npz")["qpos"][-1]
    mujoco.mj_forward(pickup_model,pickup)
    spool_rot=pickup.body("bandage_spool").xmat.reshape(3,3)
    relative=spool_rot.T@pickup.body(wrist).xmat.reshape(3,3)
    grasp_offset=spool_rot.T@(pickup.body(wrist).xpos-pickup.body("bandage_spool").xpos)
    for j in range(pickup_model.njnt):
        n=pickup_model.joint(j).name
        if n.startswith("g1_b/wuji_left/"):
            state.joint(n).qpos[:]=pickup.joint(n).qpos
    rotation=state.body(wrist).xmat.reshape(3,3)@relative.T
    spool_pos=state.body(wrist).xpos-rotation@grasp_offset
regrip_error=None
if args.transverse_grasp:
    wrist_rot=state.body(wrist).xmat.reshape(3,3)
    shaft=wrist_rot@np.array([args.transverse_grasp,0.,-.18*args.transverse_grasp])
    shaft/=np.linalg.norm(shaft)
    x=rotation[:,0]-shaft*(shaft@rotation[:,0])
    x/=np.linalg.norm(x)
    rotation=np.column_stack((x,np.cross(shaft,x),shaft))
    center_in_palm=np.array([-.003,-.024,-.084]) if args.enclose else np.array([-.003,-.034,-.083])
    spool_pos=state.body(wrist).xpos+wrist_rot@center_in_palm-.065*shaft
    relative=rotation.T@wrist_rot
    grasp_offset=rotation.T@(state.body(wrist).xpos-spool_pos)
if args.regrip_deg or args.seat_mm:
    ids=[model.joint(n).id for n in names if n.startswith("g1_b/left_")]
    q,v=model.jnt_qposadr[ids],model.jnt_dofadr[ids]
    initial_angle=rotation.copy()
    for phase in np.linspace(0,1,21)[1:]:
        rotated=Rotation.from_rotvec(initial_angle[:,2]*np.deg2rad(args.regrip_deg)*phase).as_matrix()@initial_angle
        target=spool_pos+rotated@(grasp_offset-np.array([0.,0.,.001*args.seat_mm*phase]))
        desired=rotated@relative
        def wrist_residual(values):
            state.qpos[q]=values
            mujoco.mj_kinematics(model,state)
            return np.r_[target-state.body(wrist).xpos,.08*Rotation.from_matrix(desired@state.body(wrist).xmat.reshape(3,3).T).as_rotvec()]
        start=state.qpos[q].copy()
        result=least_squares(wrist_residual,start,bounds=model.jnt_range[ids].T,max_nfev=80)
        state.qpos[q]=result.x
        mujoco.mj_kinematics(model,state)
    for j in ids:
        tracks[0,names.index(model.joint(j).name)]=state.qpos[model.jnt_qposadr[j]]
    rotation=state.body(wrist).xmat.reshape(3,3)@relative.T
    grasp_offset=grasp_offset-np.array([0.,0.,.001*args.seat_mm])
    actual=state.body(wrist).xpos-rotation@grasp_offset
    regrip_error=1000*np.linalg.norm(actual-spool_pos)
    spool_pos=actual
brace_error=None
if args.brace_handle:
    ids=[j for j in range(model.njnt) if (model.joint(j).name.startswith("g1_b/right_") and
         any(k in model.joint(j).name for k in ("shoulder","elbow","wrist"))) or
         model.joint(j).name.startswith("g1_b/wuji_right/r_index_finger_")]
    q=model.jnt_qposadr[ids]
    initial=state.qpos[q].copy()
    shaft=rotation[:,2]
    down=np.array([0.,0.,-1.])
    down-=shaft*(shaft@down)
    down/=np.linalg.norm(down)
    handle_center=spool_pos+.065*shaft
    target=handle_center-.030*shaft+.014*down
    state.joint("bandage_spool_free").qpos[:]=np.r_[spool_pos,np.roll(Rotation.from_matrix(rotation).as_quat(),1)]
    avoid=[g for g in range(model.ngeom) if model.geom_contype[g] and
           model.body(model.geom_bodyid[g]).name.startswith(("g1_b/wuji_right/","g1_b/right_elbow","g1_b/right_wrist"))]
    obs=[model.geom(n).id for n in ("manikin_forearm","bandage_roll","bandage_handle_prototype")]
    tip=state.site("g1_b/wuji_right/r_index_finger_tip")
    def brace_residual(values):
        state.qpos[q]=values
        mujoco.mj_kinematics(model,state)
        gaps=[]
        for g in avoid:
            for obstacle in obs:
                if obstacle==obs[-1] and "r_index_finger_distal" in model.body(model.geom_bodyid[g]).name:
                    continue
                gaps.append(min(0.,mujoco.mj_geomDistance(model,state,g,obstacle,.004,None)-.003))
        return np.r_[tip.xpos-target,2*np.array(gaps),.0015*(values-initial)]
    solution=least_squares(brace_residual,initial,bounds=model.jnt_range[ids].T,max_nfev=90)
    state.qpos[q]=solution.x
    mujoco.mj_kinematics(model,state)
    for j in ids:
        n=model.joint(j).name
        if n in names:
            tracks[0,names.index(n)]=state.qpos[model.jnt_qposadr[j]]
    brace_error=float(1000*np.linalg.norm(tip.xpos-target))
root = build(drum_turns=3)
if args.plain_dressing:
    if not args.wrist_grip_bank: parser.error("Plain dressing transfer needs the matching grasp bank")
    dressing=root.find(".//body[@name='dressing_pad']")
    dressing.remove(dressing.find("geom[@name='dressing_pull_tab']"))
strip = root.find(".//flexcomp")
spool = root.find(".//body[@name='bandage_spool']")
if args.flat_carrier:
    if not (args.carrier_checkpoint and args.wrist_grip_bank and args.probe_dressing_delivery):
        parser.error("Flat spindle transfer requires a conditional two-robot pickup replay")
    flat=spool.find("geom[@name='bandage_handle_prototype']")
    flat.set("type","box")
    flat.set("size",".008 .018 .040")
if args.opposite_handle:
    if not np.isfinite(args.receiver_mass_g) or args.receiver_mass_g<=0: parser.error("Receiving handle mass must be positive")
    second=copy.deepcopy(spool.find("geom[@name='bandage_handle_prototype']"))
    second.set("name","receiving_handle_prototype")
    second.set("mass",str(args.receiver_mass_g/1000))
    second.set("pos","0 0 -.065")
    spool.append(second)
if args.finger_stop_mm:
    radius=.001*args.finger_stop_mm
    finger_z=[]
    for g in range(model.ngeom):
        if not model.geom_contype[g] or not model.body(model.geom_bodyid[g]).name.startswith("g1_b/wuji_left/"):
            continue
        mesh=model.geom_dataid[g]
        if model.geom_type[g]!=mujoco.mjtGeom.mjGEOM_MESH: continue
        vertices=model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh]+model.mesh_vertnum[mesh]]
        local=(state.geom_xpos[g]+vertices@state.geom_xmat[g].reshape(3,3).T-spool_pos)@rotation
        close=local[(np.linalg.norm(local[:,:2],axis=1)<radius+.002)&(local[:,2]>.022)&(local[:,2]<.113)]
        finger_z.extend(close[:,2])
    if not finger_z:
        raise ValueError("No hand surface near proposed finger stops")
    stop_z=[min(finger_z)-.0035,max(finger_z)+.0035]
    for i,z in enumerate(stop_z):
        ET.SubElement(spool,"geom",name=f"handle_stop_{i}",type="ellipsoid",pos=numbers([0,0,z]),
                      size=numbers([radius,radius,.0025]),mass=".003",friction="1 .005 .0001")
if args.finger_saddle:
    saddle_sizes={}
    if args.route_support:
        from route_support import hand_hulls,route
        hulls=hand_hulls(model,state,spool_pos,rotation)
        routing={}
    for digit in ("index_finger","thumb"):
        prefix="g1_b/wuji_left/l_"+digit+"_"
        mid=state.body(prefix+"middle")
        end=state.body(prefix+"distal")
        direction=end.xpos-mid.xpos
        length=np.linalg.norm(direction)
        direction=direction/length
        centerline=.5*(mid.xpos+end.xpos)
        g=next(g for g in range(model.ngeom) if model.geom_bodyid[g]==mid.id and model.geom_contype[g])
        mesh=model.geom_dataid[g]
        verts=model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh]+model.mesh_vertnum[mesh]]
        points=state.geom_xpos[g]+verts@state.geom_xmat[g].reshape(3,3).T-centerline
        section=points[abs(points@direction)<length*.36]
        if not len(section): section=points
        radial=section-np.outer(section@direction,direction)
        centerline+=radial.mean(axis=0)
        radius=float(np.linalg.norm(radial-radial.mean(axis=0),axis=1).max()+.001*args.support_gap_mm)
        saddle_sizes[digit]=radius*1000
        local=rotation.T@(centerline-spool_pos)
        axis_local=rotation.T@direction
        shaft_point=np.array([0.,0.,np.clip(local[2],.029,.101)])
        near=rotation.T@np.array([0.,0.,1.]) if args.upper_rail else shaft_point-local
        near-=axis_local*(near@axis_local)
        near/=np.linalg.norm(near)
        side=np.cross(axis_local,near)
        angles=np.deg2rad(np.linspace(-180,180,17) if args.closed_loops else np.linspace(-.5*args.support_arc,.5*args.support_arc,11))
        rail=local+radius*(np.cos(angles)[:,None]*near+np.sin(angles)[:,None]*side)
        mount_point=rail[np.argmin(np.linalg.norm(rail-shaft_point,axis=1))] if args.upper_rail else rail[len(rail)//2]
        segments=[(shaft_point,mount_point),*zip(rail[:-1],rail[1:])]
        if args.route_support:
            rail,bridge,routing[digit]=route(hulls,local,near,side,radius,args.support_arc)
            segments=[*bridge,*zip(rail[:-1],rail[1:])]
        for j,(a,b) in enumerate(segments):
            ET.SubElement(spool,"geom",name=f"saddle_{digit}_{j}",type="capsule",size=".0015",
                          fromto=numbers(np.r_[a,b]),mass=str(.00025/len(bridge) if args.route_support and j<len(bridge) else .00025),friction="1 .005 .0001")
if args.soft_contact:
    spool.find("geom[@name='bandage_handle_prototype']").set("condim","4")
if args.centered_yoke:
    up_local=rotation.T@np.array([0.,0.,1.])
    up_local[2]=0.
    up_local/=np.linalg.norm(up_local)
    handle_local=.052*up_local
    nominal_spool=spool_pos.copy()
    spool_pos=spool_pos+rotation@(np.array([0.,0.,.065])-handle_local)
    grasp_offset=rotation.T@(state.body(wrist).xpos-spool_pos)
    if args.fit_yoke_arm:
        ids=[model.joint(n).id for n in names if n.startswith("g1_b/left_")]
        q=model.jnt_qposadr[ids]
        initial=state.qpos[q].copy()
        desired=state.body(wrist).xmat.reshape(3,3).copy()
        wrist_target=nominal_spool+rotation@grasp_offset
        def register_yoke(values):
            state.qpos[q]=values
            mujoco.mj_kinematics(model,state)
            current=state.body(wrist)
            return np.r_[wrist_target-current.xpos,
                         .12*Rotation.from_matrix(desired@current.xmat.reshape(3,3).T).as_rotvec(),.001*(initial-values)]
        fit=least_squares(register_yoke,initial,bounds=model.jnt_range[ids].T,max_nfev=90)
        state.qpos[q]=fit.x
        mujoco.mj_kinematics(model,state)
        for j in ids:
            tracks[0,names.index(model.joint(j).name)]=state.qpos[model.jnt_qposadr[j]]
        rotation=state.body(wrist).xmat.reshape(3,3)@relative.T
        spool_pos=state.body(wrist).xpos-rotation@grasp_offset
    spool.find("geom[@name='bandage_handle_prototype']").set("pos",numbers(handle_local))
    for n,z in enumerate((-.036,.036)):
        edge=np.array([0.,0.,z])
        ET.SubElement(spool,"geom",name=f"yoke_side_{n}",type="capsule",
                      fromto=numbers(np.r_[edge,edge+handle_local]),size=".003",mass=".004")
if args.shouldered_handle:
    for cap,zcap in enumerate((.025,.105)):
        ET.SubElement(spool,"geom",name=f"handle_lip_{cap}",type="cylinder",size=".018 .0015",
                      pos=f"0 0 {zcap}",mass=".002",friction="1 .005 .0001")
coil = np.fromstring(strip.get("point"),sep=" ").reshape(-1,3) - np.fromstring(spool.get("pos"),sep=" ")
if not args.contact_grasp:
    spool.remove(spool.find("freejoint"))
    spool.set("mocap","true")
spool.set("pos",numbers(spool_pos))
spool.set("quat",numbers(np.roll(Rotation.from_matrix(rotation).as_quat(),1)))
# Rotate the freely spinning core at setup so the lead lies on the arm surface.
tip = state.site("g1_b/wuji_right/r_index_finger_tip").xpos
best = None
for spin in np.linspace(-np.pi,np.pi,721):
    turn = Rotation.from_rotvec([0,0,spin]).as_matrix()
    tail = spool_pos + rotation @ turn @ coil[-2:].mean(axis=0)
    delta = tail-center
    surface_error = abs(np.linalg.norm(delta-axis*(axis@delta))-.049)
    score = surface_error+.003*np.linalg.norm(tail-tip)
    if best is None or score<best[0]:
        best = score,turn
vertices = spool_pos+coil @ best[1].T @ rotation.T
strip.set("point",numbers(vertices.flat))
eq = root.find("equality")
for side in (0,1):
    ET.SubElement(eq,"connect",name=f"initial_tail_{side}",body1=f"joint_bandage_strip_{len(coil)-2+side}",
                  anchor="0 0 0",solref=".003 1")
    if args.arm_anchor:
        eq[-1].set("body2","training_forearm_dynamic")
for side in (0,1):
    end=len(coil)-2+side
    ET.SubElement(eq,"connect",name=f"clasp_{side}",body1=f"joint_bandage_strip_{end}",
                  body2=f"joint_bandage_strip_{end-2*args.clasp_row}",anchor="0 0 0",active="false",solref=".003 1")
if args.precut:
    split_strip(root,strip,vertices,args.clasp_row+4)
if args.snap:
    from check_snap_coupon import attach_snap_to_strip
    attach_snap_to_strip(root,np.fromstring(strip.get('point'),sep=' ').reshape(-1,3),
                         args.clasp_row,vertices[-2:].mean(axis=0)-center,profile=args.snap_profile)
    if args.backing_window:
        from check_snap_coupon import cut_backing_windows
        vertex_names=cut_backing_windows(root,strip,args.clasp_row)
if args.preload:
    ET.SubElement(root.find("worldbody"),"body",name="pickup_stand_frame",mocap="true",
                  pos=numbers(spool_pos),quat=numbers(np.roll(Rotation.from_matrix(rotation).as_quat(),1)))
    ET.SubElement(eq,"weld",name="pickup_stand",body1="bandage_spool",body2="pickup_stand_frame",solref=".002 1")
if args.probe_dressing_delivery and args.loaded_roll:
    # This model registers the pickup pose. The live cloth plant allocates its own contact arena.
    memory=root.find("size")
    for key in ("njmax","nconmax","nstack"): memory.attrib.pop(key,None)
    memory.set("memory","128M")
sim = mujoco.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))
if args.band_prestrain:
    from check_snap_coupon import set_band_rest_strain
    set_band_rest_strain(sim,args.band_prestrain)
if args.backing_window:
    cloth_ids={mujoco.mj_name2id(sim,mujoco.mjtObj.mjOBJ_FLEX,f"snap_span_{k}") for k in range(2)}
    vertex_bodies=np.array([[sim.body(n).id for n in names] for names in vertex_names])
    def fabric_rows(d):
        return d.xpos[vertex_bodies]
else:
    cloth_id=mujoco.mj_name2id(sim,mujoco.mjtObj.mjOBJ_FLEX,"joint_bandage_strip")
    cloth_ids={cloth_id}
    cloth=slice(sim.flex_vertadr[cloth_id],sim.flex_vertadr[cloth_id]+sim.flex_vertnum[cloth_id])
    def fabric_rows(d):
        return d.flexvert_xpos[cloth].reshape(-1,2,3)[::-1]
data = copy_robot_pose(model,sim,state.qpos)
if args.probe_dressing_delivery and args.loaded_roll and any(data.warning.number):
    raise RuntimeError(f"Pickup registration produced a MuJoCo warning: {data.warning.number}")
pickup_errors=None
if args.pickup_delivery_seed:
    if not (args.screen_dressing_placement or args.probe_dressing_delivery): parser.error("Pickup checkpoint is for the dressing placement subtask")
    from check_dressing_delivery import pickup_seed
    pickup_errors=pickup_seed(OUT,sim,data,args.pickup_elbow)
seed_suffix="_pickup" if args.pickup_delivery_seed else ""
if args.pickup_elbow:
    if not args.pickup_delivery_seed: parser.error("Elbow restoration requires the lifted-dressing checkpoint")
    seed_suffix+="_elbow"
if args.delivery_standoff_m:
    if not (args.screen_dressing_placement or args.probe_dressing_delivery) or not 0.<args.delivery_standoff_m<=.3:
        parser.error("Standoff is a placement-stage layout and must be at most 0.3 m")
    mujoco.mj_forward(sim,data)
    away=data.body("g1_b/pelvis").xpos[:2]-data.geom("manikin_forearm").xpos[:2]
    shift=args.delivery_standoff_m*away/np.linalg.norm(away)
    for joint_name in ("g1_b/floating_base","bandage_spool_free"):
        data.joint(joint_name).qpos[:2]+=shift
    mujoco.mj_forward(sim,data)
    seed_suffix+=f"_park{1000*args.delivery_standoff_m:g}"
if args.probe_dressing_delivery:
    from check_dressing_delivery import run
    plan=json.loads(args.probe_dressing_delivery.read_text())
    if not args.support_feedback or plan["base_offset_m"]!=0.: parser.error("Physical delivery requires the registered grasp and original stance")
    if plan.get("pickup_checkpoint",False)!=args.pickup_delivery_seed: parser.error("Mismatched dressing placement seed")
    if plan.get("checkpoint_elbow",False)!=args.pickup_elbow: parser.error("Mismatched forearm seed")
    if plan.get("b_standoff_m",0.)!=args.delivery_standoff_m: parser.error("Mismatched B placement-stage layout")
    if args.wbc_delivery and not pickup_errors: parser.error("WBC delivery needs the verified pickup checkpoint")
    if args.dressing_tactile_feedback and not args.wbc_delivery: parser.error("Tactile delivery feedback requires WBC")
    grip_trial=None
    if args.wrist_grip_bank:
        bank=json.loads(args.wrist_grip_bank.read_text())
        if not args.wbc_delivery or not bank.get("dynamic_wrist") or bank.get("gravity_axis_in_wrist_frame") is not None:
            parser.error("Grip transfer needs WBC and a nominal-gravity dynamic wrist qualification")
        grip_trial=next((row for row in bank["dressing"] if row["controller"]=="rollout fit" and row["passed"]
                         and (not row.get("grasp_fit") or row.get("initial_hand_q_rad"))),None)
        if not grip_trial: parser.error("No qualified dressing grasp with a reconstructable initial configuration")
        grip_trial=dict(grip_trial,blend_torque=args.blend_grip_torque,stance_weight=args.stance_weight,restore_frame=args.restore_grip_frame)
        grip_trial["patch_offset_mm"]=args.patch_offset_mm
        grip_trial["surface_align"]=args.surface_align
        grip_trial["seat_patch"]=args.seat_patch
        grip_trial["transfer_press"]=args.transfer_to_press
        grip_trial["pressure_servo"]=args.pressure_servo
        grip_trial["observe_press_s"]=args.observe_press_s
        if args.carrier_checkpoint:
            from check_dressing_delivery import restore_carrier
            grip_trial["carrier_checkpoint"]=restore_carrier(OUT,sim,data)
            grip_trial["carrier_load"]=args.carrier_load
            if args.flat_carrier:
                from check_dressing_delivery import configure_flat_grip
                grip_trial["flat_carrier"]=configure_flat_grip(sim,data,json.loads(args.flat_carrier.read_text()),args.hang_angle)
                grip_trial["flat_carrier"]["ramp_s"]=args.carrier_command_ramp
                grip_trial["separate_hands"]=args.dedicated_hand_servos
                grip_trial["raise_carrier_mm"]=args.raise_carrier_mm
                grip_trial["settle_both"]=args.settle_both_grasps
                grip_trial["forecast_carrier"]=args.forecast_carrier
                grip_trial["grip_slip_feedback"]=args.grip_slip_feedback
                grip_trial["press_tip_tracking"]=args.press_tip_tracking
                grip_trial["support_spindle"]=args.support_spindle
                grip_trial["palm_rest"]=args.palm_rest
                grip_trial["contact_servo"]=args.contact_servo
                grip_trial["marked_press"]=args.marked_press
                grip_trial["support_cradle"]=args.support_cradle
                grip_trial["support_balance"]=args.support_balance
                grip_trial["bedside_yaw"]=args.bedside_yaw
                grip_trial["support_drop_mm"]=args.support_drop_mm
                grip_trial["cup_support"]=args.cup_support
                grip_trial["support_servo"]=args.support_servo
                grip_trial["support_hold_n"]=args.support_hold_n
                grip_trial["backup_finger"]=args.backup_finger
                grip_trial["pinch_clearance"]=args.pinch_clearance
                grip_trial["seat_support"]=args.seat_support
                grip_trial["thumb_cradle"]=args.thumb_cradle
                grip_trial["elbow_bolster"]=args.elbow_bolster
                grip_trial["tube_wall_mm"]=args.tube_wall_mm
                grip_trial["drum_flanges"]=args.drum_flanges
                grip_trial["middle_rest"]=args.middle_rest
                grip_trial["contour_mm"]=args.contour_mm
                grip_trial["record_grasp"]=args.record_grasp
                if args.calibrate_grasp_from:
                    loaded=json.loads(args.calibrate_grasp_from.read_bytes())["trials"][0]["measured_grasp"]
                    if not loaded or loaded["external_load_n"]>=.01: parser.error("Calibration requires an unsupported reel")
                    grip_trial["calibrated_grasp"]=loaded
                    grip_trial["calibration_fraction"]=args.calibration_fraction
                grip_trial["balance_fraction"]=args.balance_fraction
                grip_trial["lp_recovery"]=args.lp_recovery
                grip_trial["tracking_lp"]=args.tracking_lp
                grip_trial["friction_iterations"]=args.friction_iterations
                grip_trial["handle_impedance"]=args.handle_impedance
                grip_trial["park_on_press"]=args.park_on_press
                grip_trial["load_handover"]=args.load_handover
                grip_trial["retain_press"]=args.retain_press
                grip_trial["patch_follow"]=args.patch_follow
                grip_trial["skin_wbc"]=args.skin_wbc
                grip_trial["loaded_roll"]=args.loaded_roll
                grip_trial["guide_tail"]=args.guide_tail
                grip_trial["sync_receiver"]=args.sync_receiver
                grip_trial["open_stage"]=args.open_stage
                grip_trial["pull_tab"]=args.pull_tab
                grip_trial["reach_tail"]=args.reach_tail
                grip_trial["stage_receiver"]=args.stage_receiver
                grip_trial["neutral_carrier"]=args.neutral_carrier
                grip_trial["balance_receiver"]=args.balance_receiver
                grip_trial["bedside"]=args.bedside
                grip_trial["swept_bedside"]=args.swept_bedside
                if args.save_precontact: grip_trial["save_precontact"]=str(args.save_precontact)
                if args.near_wound_seed: grip_trial["near_wound_seed"]=json.loads(args.near_wound_seed.read_bytes())
                grip_trial["separation_m"]=args.separation_m
                grip_trial["clearance_wbc"]=args.clearance_wbc
                grip_trial["cloth_force_feedback"]=args.cloth_force_feedback
                grip_trial["support_follow"]=args.support_follow
                grip_trial["seated_follow"]=args.seated_follow
                grip_trial["tail_force_follow"]=args.tail_force_follow
                grip_trial["edge_pinch"]=args.edge_pinch
                grip_trial["pinch_handoff"]=args.pinch_handoff
                grip_trial["reacquire_pinch"]=args.reacquire_pinch
                grip_trial["digital_pregrasp"]=args.digital_pregrasp
                grip_trial["clearance_mm"]=args.clearance_mm
                grip_trial["receiver_clearance"]=args.receiver_clearance
                grip_trial["tuck_receiver"]=args.tuck_receiver
                grip_trial["face_tab"]=args.face_tab
                grip_trial["assembly_load"]=args.assembly_load
                grip_trial["balance_feed"]=args.balance_feed
                grip_trial["attitude_hold"]=args.attitude_hold
                grip_trial["tripod"]=args.tripod
                grip_trial["load_share"]=args.load_share
                grip_trial["relative_grasp"]=args.relative_grasp
                grip_trial["pickup_rest"]=args.pickup_rest
                grip_trial["contact_clock"]=args.contact_clock
                grip_trial["audit_path"]=args.audit_path
                grip_trial["orbit_radius"]=args.orbit_radius
                grip_trial["seated_sequence"]=args.seated_sequence
                grip_trial["contact_path"]=args.contact_path
                grip_trial["park_gap_mm"]=args.park_gap_mm
                grip_trial["finger_reflex"]=args.finger_reflex
                grip_trial["strict_screen"]=args.strict_screen
                grip_trial["surface_lock"]=args.surface_lock
                grip_trial["snapshot_only"]=args.snapshot_only
                grip_trial["handoff_snapshot"]=args.handoff_snapshot
                grip_trial["hardware_force"]=args.hardware_force
                grip_trial["side_entry"]=args.side_entry
                grip_trial["split_feed"]=args.split_feed
                grip_trial["guard_pinky"]=args.guard_pinky
                grip_trial["dress_fit"]=args.dress_fit
                grip_trial["fit_strip"]=args.fit_strip
                grip_trial["pivot_press"]=args.pivot_press
                grip_trial["compliant_transport"]=args.compliant_transport
                grip_trial["pivot_grasp"]=args.pivot_grasp
                grip_trial["mount_clearance"]=args.mount_clearance
                grip_trial["park_carrier_digits"]=args.park_carrier_digits
                grip_trial["paced_transport"]=args.paced_transport
                grip_trial["transport_together"]=args.transport_together
                grip_trial["precut_finish"]=args.precut_finish
                grip_trial["plan_transfer"]=args.plan_transfer
                grip_trial["choose_seam"]=args.choose_seam
                grip_trial["surface_pinch"]=args.surface_pinch
                grip_trial["surface_wrist"]=args.surface_wrist
                grip_trial["stage_tab"]=args.stage_tab
                grip_trial["feed_guide"]=args.feed_guide
                grip_trial["lift_tail"]=args.lift_tail
                grip_trial["lift_grip"]=args.lift_grip
                grip_trial["orient_tab"]=args.orient_tab
                grip_trial["straddle_tab"]=args.straddle_tab
                grip_trial["repair_pinch"]=args.repair_pinch
                if args.lip_qp: grip_trial["lip_qp"]=True
                if args.staged_standoff_mm: grip_trial["staged_standoff_mm"]=args.staged_standoff_mm
                if args.friction_pinch: grip_trial["friction_pinch"]=True
                if args.park_arm_mm: grip_trial["park_arm_mm"]=args.park_arm_mm
                if args.opposed_axis: grip_trial["opposed_axis"]=True
                if args.knuckle_roll_deg: grip_trial["knuckle_roll_deg"]=args.knuckle_roll_deg
                if args.outlet_tray: grip_trial["outlet_tray"]=True
                if args.quiet_offer: grip_trial["quiet_offer"]=True
                if args.catch_pocket: grip_trial["catch_pocket"]=True
                if args.docked_pickup: grip_trial["docked_pickup"]=True
                if args.balanced_start: grip_trial["balanced_start"]=True
                if args.overhang_mm: grip_trial["overhang_mm"]=args.overhang_mm
                if args.open_side: grip_trial["open_side"]=True
                if args.tab_detent: grip_trial["tab_detent"]="web" if args.web_detent else True
                if args.clear_snapshot: grip_trial["clear_snapshot"]=True
                if args.shoulder_space: grip_trial["shoulder_space"]=True
                if args.entry_offset_mm is not None: grip_trial["entry_offset_mm"]=args.entry_offset_mm
                grip_trial["rail_setback_mm"]=args.rail_setback_mm
                grip_trial["loaded_entry"]=args.loaded_entry
                grip_trial["fixed_relief_mm"]=args.fixed_relief_mm
                grip_trial["fixture_guard"]=args.fixture_guard
                grip_trial["clear_lead_transfer"]=args.clear_lead_transfer
                grip_trial["guide_end_entry"]=args.guide_end_entry
                grip_trial["palm_stop_gap_mm"]=args.palm_stop_gap_mm
                grip_trial["feed_wrench"]=args.feed_wrench
                grip_trial["wrist_compliance"]=args.wrist_compliance
                grip_trial["patch_wrench_scale"]=args.patch_wrench_scale
                grip_trial["capture_pinch"]=args.capture_pinch
                grip_trial["guard_press_finger"]=args.guard_press_finger
                grip_trial["peel_force"]=args.peel_force
                grip_trial["lift_clear_web"]=args.lift_clear_web
                grip_trial["peel_to_edge"]=args.peel_to_edge
                grip_trial["support_during_lift"]=args.support_during_lift
                grip_trial["live_support_patches"]=args.live_support_patches
                grip_trial["thumb_braking"]=args.thumb_braking
                grip_trial["sweep_wrist"]=args.sweep_wrist
                grip_trial["protected_entry"]=args.protected_entry
                grip_trial["bilateral_middle"]=args.bilateral_middle
                grip_trial["seated_lift"]=args.seated_lift
                grip_trial["lift_reference"]=args.lift_reference
                grip_trial["servo_feedback"]=args.servo_feedback
                grip_trial["adaptive_face"]=args.adaptive_face
                grip_trial["slip_admittance"]=args.slip_admittance
                grip_trial["yield_middle"]=args.yield_middle
                grip_trial["bearing_stop"]=args.bearing_stop
                grip_trial["entry_snapshot"]=args.entry_snapshot
                grip_trial["pickup_lane_mm"]=args.pickup_lane_mm
                grip_trial["ankle_balance"]=args.ankle_balance
                grip_trial["arm_braking"]=args.arm_braking
                grip_trial["hold_aperture"]=args.hold_aperture
                grip_trial["release_spare"]=args.release_spare
                grip_trial["unload_terminal"]=args.unload_terminal
                grip_trial["stationary_carrier"]=args.stationary_carrier
                grip_trial["axial_mount"]=args.axial_mount
                grip_trial["carry_patch"]=args.carry_patch
                grip_trial["clear_mount"]=args.clear_mount
                grip_trial["face_grip"]=args.face_grip
                grip_trial["contact_pivot"]=args.contact_pivot
                grip_trial["pin_approach"]=args.pin_approach
                grip_trial["tracked_pinch"]=args.tracked_pinch
                grip_trial["trace_unthread"]=args.trace_unthread
                grip_trial["share_pin_load"]=args.share_pin_load
                grip_trial["relieved_seat"]=args.relieved_seat
                grip_trial["qualify_pinch"]=args.qualify_pinch
                grip_trial["tab_saddle"]=args.tab_saddle
                grip_trial["swivel_eyelet"]=args.swivel_eyelet
                grip_trial["outboard_eyelet"]=args.outboard_eyelet
                grip_trial["inspect_pin"]=args.inspect_pin
                grip_trial["bearing_pin"]=args.bearing_pin
                grip_trial["guided_pin"]=args.guided_pin
                grip_trial["pull_lip"]=args.pull_lip
                grip_trial["support_velocity"]=args.support_velocity
                grip_trial["level_eyelet"]=args.level_eyelet
                grip_trial["unload_pin"]=args.unload_pin
                grip_trial["carry_velocity"]=args.carry_velocity
                grip_trial["extract_eyelet"]=args.extract_eyelet
                grip_trial["parking_eyelet"]=args.parking_eyelet
                grip_trial["clear_pinch_pads"]=args.clear_pinch_pads
                grip_trial["backing_cradle"]=args.backing_cradle
                grip_trial["pivot_peel"]=args.pivot_peel
                grip_trial["separate_digits"]=args.separate_digits
                grip_trial["transport_pads"]=args.transport_pads
                grip_trial["middle_damping"]=args.middle_damping
                grip_trial["web_takeup"]=args.web_takeup
                grip_trial["material_entry"]=args.material_entry
                grip_trial["preplan_grasp"]=args.preplan_grasp
                grip_trial["implicit_dynamics"]=args.implicit_dynamics
                grip_trial["capture_balance"]=args.capture_balance
                grip_trial["tension_lift"]=args.tension_lift
                grip_trial["middle_clearance"]=args.middle_clearance
                grip_trial["support_continuity"]=args.support_continuity
                grip_trial["outside_tab"]=args.outside_tab
                grip_trial["pivot_receiver"]=args.pivot_receiver
                grip_trial["entry_arm_ik"]=args.entry_arm_ik
                grip_trial["jaw_braking"]=args.jaw_braking
                grip_trial["underside_support"]=args.underside_support
                grip_trial["palm_under_arm"]=args.palm_under_arm
                grip_trial["shared_support_load"]=args.shared_support_load
                grip_trial["bridge_support"]=args.bridge_support
                grip_trial["palm_contact_servo"]=args.palm_contact_servo
                grip_trial["follow_skin_load"]=args.follow_skin_load
                grip_trial["refit_entry"]=args.refit_entry
                grip_trial["planned_patches"]=args.planned_patches
                grip_trial["pressure_interlock"]=args.pressure_interlock
                grip_trial["sampled_hands"]=args.sampled_hands
                grip_trial["half_step"]=args.half_step
                grip_trial["quarter_step"]=args.quarter_step
                grip_trial["thumb_notch"]=args.thumb_notch
                grip_trial["tray_depth_mm"]=args.tray_depth_mm
                grip_trial["lift_stance"]=args.lift_stance
                grip_trial["unload_tray"]=args.unload_tray
                grip_trial["contact_carry"]=args.contact_carry
                grip_trial["metered_pickup"]=args.metered_pickup
                if args.rear_span_mm: grip_trial["rear_span_mm"]=args.rear_span_mm
                if args.settle_pinch: grip_trial["settle_pinch"]=True
                if args.center_pinch: grip_trial["center_pinch"]=True
                if args.thin_jaw: grip_trial["thin_jaw"]=True
                if args.reseat_tail: grip_trial["reseat_tail"]=True
                if args.transport_hold: grip_trial["transport_hold"]=True
                if args.predictive_lip_guard: grip_trial["predictive_lip_guard"]=True
                if args.load_paced_peel: grip_trial["load_paced_peel"]=True
                if args.fixed_upstream: grip_trial["fixed_upstream"]=args.fixed_upstream
                if args.guide_cutback_mm: grip_trial["guide_cutback_mm"]=args.guide_cutback_mm
                if args.wait_outside: grip_trial["wait_outside"]=True
                if args.park_index: grip_trial["park_index"]=True
                if args.early_index_guard: grip_trial["early_index_guard"]=True
                if args.slotted_tray: grip_trial["slotted_tray"]=True
                if args.drum_guard: grip_trial["drum_guard"]=True
                if args.landing_shelf: grip_trial["landing_shelf"]=True
                if args.rolled_edge: grip_trial["rolled_edge"]=True
                if args.patch_lift: grip_trial["patch_lift"]=True
                if args.peel_pickup: grip_trial["peel_pickup"]=True
                if args.pinch_force_n: grip_trial["pinch_force_n"]=args.pinch_force_n
                if args.radial_entry_mm: grip_trial["radial_entry_mm"]=args.radial_entry_mm
                if args.follow_pickup: grip_trial["follow_pickup"]=True
                if args.track_tail_frame: grip_trial["track_tail_frame"]=True
                if args.guide_row: grip_trial["guide_row"]=args.guide_row
                if args.surface_lift: grip_trial["surface_lift"]=True
                if args.contact_lift: grip_trial["contact_lift"]=True
                if args.retain_preload: grip_trial["retain_preload"]=True
                if args.folded_tab: grip_trial["folded_tab"]=True
                if args.index_edge: grip_trial["index_edge"]=args.index_edge
                grip_trial["pinch_snapshot"]=str(args.pinch_snapshot) if args.pinch_snapshot else None
                grip_trial["pregrasp_snapshot_s"]=args.pregrasp_snapshot_s
                grip_trial["park_at_handle"]=args.park_at_handle
                grip_trial["park_spare"]=args.park_spare
                grip_trial["guide_clearance"]=args.guide_clearance
                grip_trial["entry_clearance"]=args.entry_clearance
                grip_trial["planned_entry"]=str(args.planned_entry) if args.planned_entry else None
                grip_trial["planned_entry_force"]=args.planned_entry_force
                grip_trial["planned_tip_servo"]=args.planned_tip_servo
                grip_trial["steady_offer"]=args.steady_offer
                grip_trial["carrier_com"]=args.carrier_com
                grip_trial["phase_balance"]=args.phase_balance
                grip_trial["guide_channel"]=args.guide_channel
                grip_trial["inner_clip"]=args.inner_clip
                grip_trial["narrow_guide"]=args.narrow_guide
                grip_trial["edge_tray"]=args.edge_tray
                grip_trial["tab_offset_mm"]=args.tab_offset_mm
                grip_trial["wound_stance"]=args.wound_stance
                grip_trial["present_height_mm"]=args.present_height_mm
                grip_trial["carrier_wrench"]=args.carrier_wrench
                grip_trial["predict_lead"]=args.predict_lead
                grip_trial["present_lead"]=args.present_lead
                grip_trial["bedside_wrap"]=args.bedside_wrap
                grip_trial["ankle_damping"]=args.ankle_damping
                grip_trial["coupled_carrier"]=args.coupled_carrier
                grip_trial["soft_servo_tracking"]=args.soft_servo_tracking
                grip_trial["presentation_tray"]=args.presentation_tray
                grip_trial["catch_tray"]=args.catch_tray
                grip_trial["pad_force_follow"]=args.pad_force_follow
                grip_trial["wound_guide"]=args.wound_guide
                grip_trial["lead_rows"]=args.lead_rows
                grip_trial["hanging_lead"]=args.hanging_lead
                grip_trial["presentation_m"]=args.presentation_m
                grip_trial["register_receiver"]=args.register_receiver
                grip_trial["carrier_stance"]=args.carrier_stance
                grip_trial["hold_tail"]=args.hold_tail
                grip_trial["approach_mm"]=args.approach_mm
                grip_trial["anchor_gain"]=args.anchor_gain
                grip_trial["roll_down"]=args.roll_down
                grip_trial["verified_transfer"]=args.verified_transfer
                grip_trial["seating_feedback"]=args.seating_feedback
                grip_trial["pinch_preload_n"]=args.pinch_preload_n
                grip_trial["torsion_radius_mm"]=args.torsion_radius_mm
                grip_trial["finger_seats_mm"]=args.finger_seats_mm
                grip_trial["seat_clearance_mm"]=args.seat_clearance_mm
                grip_trial["screen_prepress"]=args.screen_prepress
        elif args.carrier_load is not None: parser.error("Carrier load requires its pickup checkpoint")
    elif args.blend_grip_torque: parser.error("Torque blending needs a qualified grasp reference")
    evidence=run(root,sim,data,plan,pickup_errors,args.wbc_delivery,args.dressing_tactile_feedback,grip_trial)
    if args.wbc_delivery: seed_suffix+="_wbc"
    if args.dressing_tactile_feedback: seed_suffix+="_tactile"
    if grip_trial: seed_suffix+="_centergrip"
    if grip_trial and grip_trial.get("grasp_fit"): seed_suffix+="_face"
    if args.blend_grip_torque: seed_suffix+="_blend"
    if args.stance_weight: seed_suffix+=f"_stance{args.stance_weight:g}"
    if args.carrier_checkpoint: seed_suffix+="_carrier"
    if args.carrier_load is not None: seed_suffix+=f"_load{args.carrier_load:g}"
    if args.flat_carrier: seed_suffix+="_flat"
    if args.carrier_command_ramp: seed_suffix+=f"_ramp{1000*args.carrier_command_ramp:g}"
    if args.plain_dressing: seed_suffix+="_plain"
    if args.dedicated_hand_servos: seed_suffix+="_servos"
    if args.patch_offset_mm is not None: seed_suffix+=f"_patch{args.patch_offset_mm:g}"
    if args.surface_align: seed_suffix+="_aligned"
    if args.seat_patch: seed_suffix+="_seat"
    if args.transfer_to_press: seed_suffix+="_press"
    if args.pressure_servo: seed_suffix+="_force"
    if args.observe_press_s: seed_suffix+=f"_hold{args.observe_press_s:g}"
    if args.raise_carrier_mm: seed_suffix+=f"_lift{args.raise_carrier_mm:g}"
    if args.settle_both_grasps: seed_suffix+="_settled"
    if args.forecast_carrier: seed_suffix+="_forecast"
    if args.grip_slip_feedback: seed_suffix+="_digitfeedback"
    if args.press_tip_tracking: seed_suffix+="_presstip"
    if args.support_spindle: seed_suffix+="_tripod"
    if args.palm_rest: seed_suffix+="_palmrest"
    if args.contact_servo: seed_suffix+=f"_contactservo{args.contact_servo:g}"
    if args.marked_press: seed_suffix+="_markedpress"
    if args.support_cradle: seed_suffix+="_cradle"
    if args.support_balance: seed_suffix+="_abalance"
    if args.bedside_yaw is not None: seed_suffix+=f"_bedyaw{args.bedside_yaw:g}"
    if args.support_drop_mm: seed_suffix+=f"_supportdrop{args.support_drop_mm:g}"
    if args.cup_support: seed_suffix+="_cupsupport"
    if args.support_servo: seed_suffix+="_supportservo"
    if args.support_hold_n: seed_suffix+=f"_supporthold{args.support_hold_n:g}"
    if args.backup_finger: seed_suffix+="_backupfinger"
    if args.pinch_clearance: seed_suffix+="_pinchclear"
    if args.seat_support: seed_suffix+="_seatSupport"
    if args.thumb_cradle: seed_suffix+=f"_thumbcradle{args.thumb_cradle:g}"
    if args.elbow_bolster: seed_suffix+="_bolster"
    if args.tube_wall_mm: seed_suffix+=f"_tube{args.tube_wall_mm:g}"
    if args.drum_flanges: seed_suffix+="_flanges"
    if args.middle_rest: seed_suffix+="_middlerest"
    if args.contour_mm: seed_suffix+=f"_contour{args.contour_mm:g}"
    if args.record_grasp: seed_suffix+="_record"
    if args.calibrate_grasp_from: seed_suffix+="_calibrated"
    if args.calibration_fraction!=1.: seed_suffix+=f"{args.calibration_fraction:g}"
    if args.balance_fraction: seed_suffix+=f"_balanced{args.balance_fraction:g}"
    if args.lp_recovery: seed_suffix+="_lp"
    if args.tracking_lp: seed_suffix+="_tracklp"
    if args.friction_iterations: seed_suffix+=f"_friction{args.friction_iterations}"
    if args.handle_impedance: seed_suffix+=f"_imp{args.handle_impedance:g}"
    if args.park_on_press: seed_suffix+="_parkpress"
    if args.load_handover: seed_suffix+="_handover"
    if args.retain_press: seed_suffix+="_retainpress"
    if args.patch_follow: seed_suffix+="_patchfollow"
    if args.skin_wbc: seed_suffix+="_skinwbc"
    if args.loaded_roll: seed_suffix+="_loadedroll"
    if args.guide_tail: seed_suffix+="_guidetail"
    if args.sync_receiver: seed_suffix+="_sync"
    if args.open_stage: seed_suffix+="_open"
    if args.pull_tab: seed_suffix+="_pulltab"
    if args.reach_tail: seed_suffix+="_reach"
    if args.stage_receiver: seed_suffix+="_staged"
    if args.neutral_carrier: seed_suffix+="_neutral"
    if args.balance_receiver: seed_suffix+="_balancedfeet"
    if args.bedside: seed_suffix+="_bedside"
    if args.swept_bedside: seed_suffix+=f"_swept{args.presentation_m:g}"
    if args.save_precontact: seed_suffix+="_savepre"
    if args.near_wound_seed: seed_suffix+="_nearwound"
    if args.near_wound_seed and "controller" in grip_trial["near_wound_seed"]: seed_suffix+="_memory"
    if args.separation_m: seed_suffix+=f"_sep{args.separation_m:g}"
    if args.clearance_wbc: seed_suffix+="_avoid"
    if args.cloth_force_feedback: seed_suffix+="_clothforce"
    if args.support_follow: seed_suffix+="_supportfollow"
    if args.seated_follow: seed_suffix+="_seatedfollow"
    if args.tail_force_follow: seed_suffix+="_tailforcefollow"
    if args.edge_pinch: seed_suffix+="_edgepinch"
    if args.pinch_handoff: seed_suffix+="_pinchhandoff"
    if args.reacquire_pinch: seed_suffix+="_reacquire"
    if args.digital_pregrasp: seed_suffix+="_digitalpre"
    if args.clearance_mm!=14.: seed_suffix+=f"_buffer{args.clearance_mm:g}"
    if args.receiver_clearance: seed_suffix+="_protectreceiver"
    if args.tuck_receiver: seed_suffix+="_tucked"
    if args.snapshot_only: seed_suffix+="_capture"
    if args.face_tab: seed_suffix+="_facetab"
    if args.assembly_load: seed_suffix+="_assemblyload"
    if args.balance_feed: seed_suffix+="_balancefeed"
    if args.attitude_hold: seed_suffix+="_attitudehold"
    if args.tripod: seed_suffix+="_tripod"
    if args.load_share: seed_suffix+="_supportshare"
    if args.relative_grasp: seed_suffix+="_relativegrasp"
    if args.pickup_rest: seed_suffix+="_pickuprest"
    if args.contact_clock: seed_suffix+="_contactclock"
    if args.audit_path: seed_suffix+=f"_audited{round(1000*args.orbit_radius)}"
    if args.seated_sequence: seed_suffix+="_seatedsequence"
    if args.contact_path: seed_suffix+="_contactpath"
    if args.park_gap_mm: seed_suffix+=f"_parkgap{args.park_gap_mm:g}"
    if args.finger_reflex: seed_suffix+="_digitalguard"
    if args.strict_screen: seed_suffix+="_strictscreen"
    if args.surface_lock: seed_suffix+="_surfacelock"
    if args.hardware_force: seed_suffix+="_hardwareload"
    if args.side_entry: seed_suffix+="_sideentry"
    if args.split_feed: seed_suffix+="_splitfeed"
    if args.guard_pinky: seed_suffix+="_pinkyguard"
    if args.dress_fit: seed_suffix+="_paddedfit"
    if args.fit_strip: seed_suffix+="_fittedstrip"
    if args.pivot_press: seed_suffix+="_presspivot"
    if args.compliant_transport: seed_suffix+="_yieldingwrist"
    if args.pivot_grasp: seed_suffix+="_pinchpivot"
    if args.mount_clearance: seed_suffix+="_mountgap"
    if args.park_carrier_digits: seed_suffix+="_carrierpark"
    if args.paced_transport: seed_suffix+="_pacedtransport"
    if args.transport_together: seed_suffix+="_togethershift"
    if args.precut_finish: seed_suffix+="_precutfinish"
    if args.plan_transfer: seed_suffix+="_iktransfer"
    if args.choose_seam: seed_suffix+="_seamscreen"
    if args.surface_pinch: seed_suffix+="_surfacepinch"
    if args.surface_wrist: seed_suffix+="_surfacewrist"
    if args.stage_tab: seed_suffix+="_stagetab"
    if args.feed_guide: seed_suffix+="_feedguide"
    if args.lift_tail: seed_suffix+="_lifttail"
    if args.lift_grip: seed_suffix+="_liftgrip"
    if args.orient_tab: seed_suffix+="_orienttab"
    if args.straddle_tab: seed_suffix+="_straddle"
    if args.repair_pinch: seed_suffix+="_repairpinch"
    if args.lip_qp: seed_suffix+="_lipqp"
    if args.staged_standoff_mm: seed_suffix+=f"_stageout{args.staged_standoff_mm}"
    if args.friction_pinch: seed_suffix+="_frictionpinch"
    if args.park_arm_mm: seed_suffix+=f"_parkarmfit{args.park_arm_mm}"
    if args.opposed_axis: seed_suffix+="_opposedaxis"
    if args.knuckle_roll_deg: seed_suffix+=f"_knuckleroll{args.knuckle_roll_deg}"
    if args.outlet_tray: seed_suffix+="_outlettray_level"
    if args.quiet_offer: seed_suffix+="_quietoffer"
    if args.catch_pocket: seed_suffix+="_catchpocket"
    if args.docked_pickup: seed_suffix+="_dockedpickup"
    if args.balanced_start: seed_suffix+="_balancedstart"
    if args.overhang_mm: seed_suffix+=f"_overhang{args.overhang_mm}"
    if args.open_side: seed_suffix+="_openside"
    if args.tab_detent: seed_suffix+="_tabdetent"
    if args.rail_setback_mm: seed_suffix+=f"_railsetback{args.rail_setback_mm}"
    if args.loaded_entry: seed_suffix+="_loadedentry"
    if args.fixed_relief_mm: seed_suffix+=f"_fixedrelief{args.fixed_relief_mm}"
    if args.fixture_guard: seed_suffix+="_fixtureguard"
    if args.clear_lead_transfer: seed_suffix+="_clearleadtransfer"
    if args.guide_end_entry: seed_suffix+="_guideendentry"
    if args.palm_stop_gap_mm: seed_suffix+=f"_palmstop{args.palm_stop_gap_mm:g}"
    if args.feed_wrench: seed_suffix+="_feedwrench"
    if args.wrist_compliance: seed_suffix+=f"_wristcompliance{args.wrist_compliance:g}"
    if args.patch_wrench_scale: seed_suffix+=f"_patchwrench{args.patch_wrench_scale:g}"
    if args.capture_pinch: seed_suffix+="_capturepatch"
    if args.guard_press_finger: seed_suffix+="_pressfingersep"
    if args.peel_force: seed_suffix+="_peelforce"
    if args.lift_clear_web: seed_suffix+="_liftclearweb"
    if args.peel_to_edge: seed_suffix+="_peeltoedge"
    if args.support_during_lift: seed_suffix+="_supportatlift"
    if args.live_support_patches: seed_suffix+="_livesupport"
    if args.thumb_braking: seed_suffix+="_thumbbrake"
    if args.sweep_wrist: seed_suffix+="_sweepwrist"
    if args.bilateral_middle: seed_suffix+="_bilateral_middle"
    if args.seated_lift: seed_suffix+="_seated_lift"
    if args.lift_reference: seed_suffix+="_lift_reference"
    if args.servo_feedback: seed_suffix+="_servo_feedback"
    if args.adaptive_face: seed_suffix+="_adaptive_face"
    if args.slip_admittance: seed_suffix+="_slip_admittance"
    if args.yield_middle: seed_suffix+="_yield_middle"
    if args.bearing_stop: seed_suffix+="_bearing_stop"
    if args.protected_entry: seed_suffix+="_protectentry"
    if args.pickup_lane_mm: seed_suffix+=f"_pickuplane{args.pickup_lane_mm}"
    if args.ankle_balance: seed_suffix+="_anklebalance"
    if args.arm_braking: seed_suffix+="_armbraking"
    if args.hold_aperture: seed_suffix+="_holdaperture"
    if args.release_spare: seed_suffix+="_releasespare"
    if args.unload_terminal: seed_suffix+="_unloadterminal"
    if args.stationary_carrier: seed_suffix+="_stationarycarrier"
    if args.axial_mount: seed_suffix+="_axialmount_pocket12"
    if args.carry_patch: seed_suffix+="_carrypatch"
    if args.clear_mount: seed_suffix+="_clearmount"
    if args.face_grip: seed_suffix+="_facegrip"
    if args.contact_pivot: seed_suffix+="_contactpivot"
    if args.pin_approach: seed_suffix+="_pinapproach"
    if args.tracked_pinch: seed_suffix+="_trackedpinch"
    if args.trace_unthread: seed_suffix+="_traceunthread"
    if args.share_pin_load: seed_suffix+="_sharepinload"
    if args.relieved_seat: seed_suffix+="_relievedseat08"
    if args.qualify_pinch: seed_suffix+="_qualifypinch"
    if args.tab_saddle: seed_suffix+="_tabsaddle"
    if args.swivel_eyelet: seed_suffix+="_swiveleyelet"
    if args.outboard_eyelet: seed_suffix+="_outboardeyelet"
    if args.inspect_pin: seed_suffix+="_inspectpin"
    if args.bearing_pin: seed_suffix+="_bearingpin"
    if args.guided_pin: seed_suffix+="_guidedpin"
    if args.pull_lip: seed_suffix+="_pulllip"
    if args.support_velocity: seed_suffix+="_supportvelocity_matched"
    if args.level_eyelet: seed_suffix+="_leveleyelet"
    if args.unload_pin: seed_suffix+="_unloadpin"
    if args.carry_velocity: seed_suffix+="_carryvelocity"
    if args.extract_eyelet: seed_suffix+="_extracteyelet"
    if args.parking_eyelet: seed_suffix+="_parkingeyelet"
    if args.clear_pinch_pads: seed_suffix+="_clearpinchpads"
    if args.backing_cradle: seed_suffix+="_backingcradle"
    if args.pivot_peel: seed_suffix+="_pivotpeel"
    if args.separate_digits: seed_suffix+="_separatedigits"
    if args.transport_pads: seed_suffix+="_transportpads"
    if args.middle_damping: seed_suffix+="_middledamping"
    if args.web_takeup: seed_suffix+="_webtakeup"
    if args.material_entry: seed_suffix+="_materialentry"
    if args.preplan_grasp: seed_suffix+="_preplangrasp"
    if args.implicit_dynamics: seed_suffix+="_implicitdynamics"
    if args.capture_balance: seed_suffix+="_capturebalance"
    if args.tension_lift: seed_suffix+="_tensionlift"
    if args.middle_clearance: seed_suffix+="_middleclearance"
    if args.support_continuity: seed_suffix+="_supportcontinuity"
    if args.outside_tab: seed_suffix+="_outsidetab"
    if args.pivot_receiver: seed_suffix+="_pivotreceiver"
    if args.entry_arm_ik: seed_suffix+="_entryarmik"
    if args.entry_snapshot: seed_suffix+="_recordedholder_"+Path(args.entry_snapshot).stem
    if args.jaw_braking: seed_suffix+="_jawbrake"
    if args.underside_support: seed_suffix+="_clearundersidesupport"
    if args.palm_under_arm: seed_suffix+="_palmunderarm"
    if args.shared_support_load: seed_suffix+="_sharedsupport"
    if args.bridge_support: seed_suffix+="_bridgesupport"
    if args.palm_contact_servo: seed_suffix+="_palmcontactservo"
    if args.follow_skin_load: seed_suffix+="_followskinload"
    if args.refit_entry: seed_suffix+="_refitentry"
    if args.planned_patches: seed_suffix+="_plannedpatches"
    if args.pressure_interlock: seed_suffix+="_pressureinterlock"
    if args.sampled_hands: seed_suffix+="_sampledhands"
    if args.quarter_step: seed_suffix+="_250us"
    elif args.half_step: seed_suffix+="_500us"
    if args.thumb_notch: seed_suffix+="_thumbnotch"
    if args.tray_depth_mm: seed_suffix+=f"_traydepth{args.tray_depth_mm}"
    if args.lift_stance: seed_suffix+="_liftstance"
    if args.unload_tray: seed_suffix+="_unloadtray"
    if args.contact_carry: seed_suffix+="_contactcarry"
    if args.metered_pickup: seed_suffix+="_meteredpickup"
    if args.web_detent: seed_suffix+="_upstreamweb"
    if args.clear_snapshot: seed_suffix+="_checkedqsample"
    if args.shoulder_space: seed_suffix+="_shoulderspace"
    if args.rear_span_mm: seed_suffix+=f"_rearspan{args.rear_span_mm}"
    if args.settle_pinch: seed_suffix+="_settlepinch"
    if args.center_pinch: seed_suffix+="_centerpinch"
    if args.thin_jaw: seed_suffix+="_thinjaw"
    if args.reseat_tail: seed_suffix+="_reseattail"
    if args.transport_hold: seed_suffix+="_transporthold"
    if args.predictive_lip_guard: seed_suffix+="_lipvelocity"
    if args.load_paced_peel: seed_suffix+="_loadpaced"
    if args.fixed_upstream: seed_suffix+=f"_alignedfixedup{args.fixed_upstream}"
    if args.guide_cutback_mm: seed_suffix+=f"_cutback{args.guide_cutback_mm:g}"
    if args.wait_outside: seed_suffix+="_waitoutside"
    if args.park_index: seed_suffix+="_parkindex"
    if args.early_index_guard: seed_suffix+="_earlyindex_until_entry"
    if args.slotted_tray: seed_suffix+="_slottedtray"
    if args.drum_guard: seed_suffix+="_drumguard"
    if args.landing_shelf: seed_suffix+="_landingshelf"
    if args.rolled_edge: seed_suffix+="_rolledhem"
    if args.patch_lift: seed_suffix+="_patchlift"
    if args.peel_pickup: seed_suffix+="_peelpull"
    if args.pinch_force_n: seed_suffix+=f"_patchload{args.pinch_force_n:g}"
    if args.radial_entry_mm: seed_suffix+=f"_radialentry{args.radial_entry_mm:g}"
    if args.follow_pickup: seed_suffix+="_followpickup"
    if args.track_tail_frame: seed_suffix+="_tracktailframe"
    if args.guide_row: seed_suffix+=f"_upstream{args.guide_row}"
    if args.surface_lift: seed_suffix+="_surfacelift"
    if args.contact_lift: seed_suffix+="_contactlift_gaptrace_simultaneous3"
    if args.retain_preload: seed_suffix+="_retainpreload"
    if args.folded_tab: seed_suffix+="_foldedtab"
    if args.index_edge: seed_suffix+=f"_indexedge{args.index_edge:g}"
    if args.pinch_snapshot: seed_suffix+="_pinchsample"
    if args.pregrasp_snapshot_s is not None: seed_suffix+=f"_early{args.pregrasp_snapshot_s:g}"
    if args.park_at_handle: seed_suffix+="_handlepark"
    if args.park_spare: seed_suffix+="_parkspare"
    if args.guide_clearance: seed_suffix+="_guideclear"
    if args.entry_clearance: seed_suffix+="_entryclear"
    if args.pinch_handoff: seed_suffix+="_handleslipaudit_jointmapped"
    if args.planned_entry: seed_suffix+="_plannedentry_lifthandoff_"+hashlib.sha256(args.planned_entry.read_bytes()).hexdigest()[:12]
    if args.entry_offset_mm is not None: seed_suffix+=f"_at{args.entry_offset_mm:g}mm"
    if args.planned_entry_force: seed_suffix+="_faceforce_untilpickup"
    if args.planned_tip_servo: seed_suffix+="_tipservo_tangent"
    if args.steady_offer: seed_suffix+="_steadyoffer"
    if args.carrier_com: seed_suffix+="_carriercom"
    if args.phase_balance: seed_suffix+="_phasebalance"
    if args.guide_channel: seed_suffix+="_channel"
    if args.inner_clip: seed_suffix+="_innerclip"
    if args.narrow_guide: seed_suffix+="_narrowguide"
    if args.edge_tray: seed_suffix+="_edgetray"
    if args.tab_offset_mm!=10.: seed_suffix+=f"_taboffset{args.tab_offset_mm:g}"
    if args.wound_stance: seed_suffix+="_woundstance"
    if args.present_height_mm: seed_suffix+=f"_presentup{args.present_height_mm:g}"
    if args.carrier_wrench: seed_suffix+="_carrierwrench"
    if args.predict_lead: seed_suffix+="_predictlead"
    if args.present_lead: seed_suffix+="_presentlead"
    if args.bedside_wrap: seed_suffix+="_bedsidewrap"
    if args.ankle_damping: seed_suffix+="_ankledamp"
    if args.coupled_carrier: seed_suffix+="_coupledcarrier"
    if args.soft_servo_tracking: seed_suffix+="_softservo"
    if args.presentation_tray: seed_suffix+="_leadtray"
    if args.catch_tray: seed_suffix+="_catchtray"
    if args.pad_force_follow: seed_suffix+="_padforcefollow"
    if args.wound_guide: seed_suffix+="_woundguide"
    if args.lead_rows: seed_suffix+=f"_lead{args.lead_rows}"
    if args.hanging_lead: seed_suffix+="_hanging"
    if args.register_receiver: seed_suffix+="_reg"
    if args.carrier_stance: seed_suffix+=f"_carrierstance{args.carrier_stance:g}"
    if args.hold_tail: seed_suffix+="_holdtail"
    if args.approach_mm: seed_suffix+=f"_approach{args.approach_mm:g}"
    if args.anchor_gain: seed_suffix+=f"_anchor{args.anchor_gain:g}"
    if args.roll_down: seed_suffix+="_rolldown"
    if args.verified_transfer: seed_suffix+="_verified"
    if args.seating_feedback: seed_suffix+="_seatint"
    if args.pinch_preload_n: seed_suffix+=f"_preload{args.pinch_preload_n:g}"
    if args.torsion_radius_mm: seed_suffix+=f"_torsion{args.torsion_radius_mm:g}"
    if args.hang_angle: seed_suffix+=f"_hang{args.hang_angle:g}"
    if args.finger_seats_mm: seed_suffix+=f"_seats{args.finger_seats_mm:g}"
    if args.finger_seats_mm and args.seat_clearance_mm!=.5: seed_suffix+=f"_gap{args.seat_clearance_mm:g}"
    if args.screen_prepress: seed_suffix+="_screen"
    if args.restore_grip_frame: seed_suffix+="_restore"
    report_name=f"dressing_wound_free_delivery{seed_suffix}.json"
    if len(report_name)>240 or args.carrier_stance:
        evidence["configuration_suffix"]=seed_suffix
        digest=hashlib.sha256(seed_suffix.encode()).hexdigest()[:16]
        report_name=f"loaded_delivery_trial_{digest}.json"
    (OUT/report_name).write_text(json.dumps(evidence,indent=2)+"\n")
    raise SystemExit(0)
if args.screen_dressing_placement:
    if args.wrist_grip_bank:
        from check_dressing_delivery import apply_grip,restore_carrier
        bank=json.loads(args.wrist_grip_bank.read_text())
        chosen=next(row for row in bank["dressing"] if row["controller"]=="rollout fit" and row["passed"] and row.get("initial_hand_q_rad"))
        apply_grip(data,chosen)
        if args.carrier_checkpoint:
            restore_carrier(OUT,sim,data)
        mujoco.mj_forward(sim,data)
        seed_suffix+="_facecarrier" if args.carrier_checkpoint else "_face"
        if args.plain_dressing: seed_suffix+="_plain"
    if not args.support_feedback: parser.error("Dressing placement requires the grasped dressing seed")
    from screen_dressing_placement import screen
    mujoco.mj_forward(sim,data)
    plan=json.loads(args.refine_delivery_path.read_text()) if args.refine_delivery_path else None
    placement=screen(sim,data,args.dressing_base_shift,repair_endpoint=args.pickup_delivery_seed,refine_plan=plan)
    if plan: seed_suffix+="_refined"
    placement["pickup_checkpoint"]=args.pickup_delivery_seed
    placement["checkpoint_elbow"]=args.pickup_elbow
    if args.wrist_grip_bank: placement["reference_bank"]=args.wrist_grip_bank.name
    if args.carrier_checkpoint: placement["carrier_checkpoint"]=True
    placement["b_standoff_m"]=args.delivery_standoff_m
    (OUT/f"dressing_wound_placement_screen_{args.dressing_base_shift:g}m{seed_suffix}.json").write_text(json.dumps(placement,indent=2)+"\n")
    raise SystemExit(0)
if args.isolate_handle:
    data.eq_active[:]=0
    sim.flex_contype[:]=0
    sim.flex_conaffinity[:]=0
if args.arm_anchor:
    forearm=state.body("training_forearm_dynamic")
    for side in (0,1):
        sim.eq_data[sim.equality(f"initial_tail_{side}").id,3:6]=forearm.xmat.reshape(3,3).T@(vertices[-2+side]-forearm.xpos)
clasp_ids=[sim.equality(f"clasp_{n}").id for n in (0,1)]
sim.eq_data[clasp_ids,:6]=0.
moving=np.array([sim.joint(n).qposadr[0] for n in names])
frozen=[]
for joint in range(sim.njnt):
    if sim.joint(joint).name.startswith(("g1_a/","g1_b/")):
        start=sim.jnt_qposadr[joint]
        width=7 if sim.jnt_type[joint]==mujoco.mjtJoint.mjJNT_FREE else 1
        frozen.extend(range(start,start+width))
fixed_pose=data.qpos[frozen].copy()
robot_velocity=np.concatenate([np.arange(sim.jnt_dofadr[j],sim.jnt_dofadr[j]+(6 if sim.jnt_type[j]==mujoco.mjtJoint.mjJNT_FREE else 1))
    for j in range(sim.njnt) if sim.joint(j).name.startswith(("g1_a/","g1_b/"))])
grip_digits=[]
if args.loaded_grip_n:
    digits=["thumb","index_finger"]
    if args.power_grasp:
        digits+=["middle_finger","ring_finger","pinky"]
    for digit in digits:
        prefix=f"g1_b/wuji_left/l_{digit}_"
        acts=np.array([a for a in range(sim.nu) if sim.joint(sim.actuator_trnid[a,0]).name.startswith(prefix)])
        ids=sim.actuator_trnid[acts,0]
        dofs,q=sim.jnt_dofadr[ids],sim.jnt_qposadr[ids]
        geoms=[g for g in range(sim.ngeom) if sim.geom_contype[g] and sim.body(sim.geom_bodyid[g]).name.startswith(prefix)]
        if args.power_grasp and (digit in digits[2:] or args.transverse_grasp):
            original=data.qpos[q].copy()
            distal=[g for g in geoms if "distal" in sim.body(sim.geom_bodyid[g]).name]
            handle_geom=sim.geom("bandage_handle_prototype").id
            support_obstacles=[g for g in range(sim.ngeom) if args.route_support and
                               sim.geom(g).name.startswith("saddle_") and
                               not sim.geom(g).name.startswith(f"saddle_{digit}_")]
            def fit(values):
                data.qpos[q]=values
                mujoco.mj_kinematics(sim,data)
                distances=np.array([mujoco.mj_geomDistance(sim,data,handle_geom,g,.2,None) for g in geoms])
                tip_gap=min(distances[geoms.index(g)] for g in distal)
                residual=np.r_[tip_gap+.0004,3*np.minimum(distances+.001,0),.001*(values-original)]
                if support_obstacles:
                    clearances=[min(mujoco.mj_geomDistance(sim,data,rail,g,.015,None)
                                    for rail in support_obstacles) for g in geoms]
                    residual=np.r_[residual,8*np.minimum(np.asarray(clearances)-.001,0)]
                if args.enclose:
                    azimuth={"thumb":30,"index_finger":190,"middle_finger":225,"ring_finger":245,"pinky":225}[digit]
                    normal=wrist_rot@np.array([0.,np.cos(np.deg2rad(azimuth)),np.sin(np.deg2rad(azimuth))])
                    distal_center=data.geom_xpos[distal[0]]-data.geom_xpos[handle_geom]
                    lateral=distal_center-shaft*(shaft@distal_center)
                    residual=np.r_[residual,.9*(lateral-.018*normal)]
                return residual
            bounds=sim.jnt_range[ids].T
            starts=[original,np.clip(original+.45,*bounds),np.clip(original-.35,*bounds)]
            fits=[least_squares(fit,v,bounds=bounds,max_nfev=65) for v in starts]
            data.qpos[q]=min(fits,key=lambda result:result.cost).x
            mujoco.mj_forward(sim,data)
        grip_digits.append((acts,dofs,data.qpos[q].copy(),geoms))
        frozen=[k for k in frozen if k not in q]
        robot_velocity=np.setdiff1d(robot_velocity,dofs)
    fixed_pose=data.qpos[frozen].copy()
vel=np.array([sim.joint(n).dofadr[0] for n in names])
handle=sim.body("bandage_spool").mocapid[0]
positions=np.array([f["position_m"] for f in frames])
initial_center=center.copy()
normal=0.
engaged=None
samples=[]
gap_best=None
dt=sim.opt.timestep
last=tracks[0]
guide_names=[n for n in names if n.startswith("g1_b/right_")]+[
    sim.joint(j).name for j in range(sim.njnt) if sim.joint(j).name.startswith("g1_b/wuji_right/r_index_finger_")]
guide_ids=[sim.joint(n).id for n in guide_names]
if args.guard_step:
    guide_ids+= [j for j in range(sim.njnt) if sim.joint(j).name.startswith("g1_b/wuji_right/") and j not in guide_ids]
guide_q,guide_v=sim.jnt_qposadr[guide_ids],sim.jnt_dofadr[guide_ids]
guide_pose=data.qpos[guide_q].copy()
receiving=None
if args.receiving_approach:
    if not (args.opposite_handle and args.contact_grasp and args.gate_guide and args.guard_step):
        parser.error("Receiving assistance requires a free double-ended reel and guarded phase-gated guidance")
    if args.clearance_watch or args.dynamic_arms:
        parser.error("Receiving reference replay requires prescribed arms and sole control of the guide before closure")
    from assist_receiving_hand import ReceivingAssist
    receiving=ReceivingAssist(args.receiving_approach,sim,data,names,tracks,np.array([f["position_m"] for f in frames]),relative,wrist)
    if not 0.<=args.receiving_onset<receiving.fraction: parser.error("Receiving onset must precede the handoff")
    receiver_started=False
tip_site=sim.site("g1_b/wuji_right/r_index_finger_tip").id
if args.contact_finish:
    finish_body=sim.body("g1_b/wuji_right/r_index_finger_distal").id
    finish_geom=next(g for g in range(sim.ngeom) if sim.geom_bodyid[g]==finish_body and sim.geom_contype[g])
    mesh=sim.geom_dataid[finish_geom]
    finish_verts=sim.mesh_vert[sim.mesh_vertadr[mesh]:sim.mesh_vertadr[mesh]+sim.mesh_vertnum[mesh]]
    finish_pad_time=0.
real_release_s=None
mujoco.mj_forward(sim,data)
static_grasp=initial_grasp_wrench(sim,data) if args.contact_grasp else None
if args.handoff_screen_only:
    if args.verify_handoff_paths:
        if not args.opposite_handle: parser.error("Path verification requires the double-ended reel")
        from probe_receiving_grasp import verify_saved_paths
        records=[(p.name,json.loads(p.read_text())) for p in sorted(OUT.glob("dual_spool_receiving_grasp_screen_opposite*_sensor*.json"))]
        verified=verify_saved_paths(sim,data,names,tracks,positions,relative,wrist,records)
        (OUT/"receiving_hand_approach_verification.json").write_text(json.dumps(verified,indent=2)+"\n")
        raise SystemExit(0)
    from screen_roll_handoff import screen
    if (args.tripod_handoff or args.gravity_handoff) and not args.sensor_handoff:
        parser.error("Tripod and gravity-aligned screening need tactile pad geometry")
    audit=screen(sim,data,names,tracks,positions,relative,wrist,args.opposite_handle,args.handoff_waist,args.handoff_base_yaw,args.late_handoff,args.sensor_handoff,args.tripod_handoff,args.gravity_handoff)
    audit["source"]=args.trajectory.name
    output="dual_spool_receiving_grasp_screen"+("_opposite" if args.opposite_handle else "")+("_waist" if args.handoff_waist else "")
    output+=(f"_base{args.handoff_base_yaw:g}" if args.handoff_base_yaw else "")+("_late" if args.late_handoff else "")+("_sensor" if args.sensor_handoff else "")+("_tripod" if args.tripod_handoff else "")+("_gravity" if args.gravity_handoff else "")+".json"
    (OUT/output).write_text(json.dumps(audit,indent=2)+"\n")
    raise SystemExit(0)
if args.search_reference:
    from search_spool_grip import search
    if not (args.power_grasp and args.loaded_grip_n and args.preload and args.contact_grasp):
        parser.error("grasp search requires power grasp, loaded grip, preload and contact grasp")
    search_acts=np.concatenate([digit[0] for digit in grip_digits])
    if args.reference_record:
        source_search=json.loads(args.reference_record.read_text())["reduced_grasp_search"]
        if source_search["actuator_order"] != [sim.actuator(i).name for i in search_acts]:
            raise ValueError("Actuator order differs from the registered search")
        searched=np.asarray(source_search.get("loaded",source_search)["reference"])
        if searched.shape != search_acts.shape or not np.isfinite(searched).all():
            raise ValueError("Invalid saved actuator reference")
        search_result=dict(source=args.reference_record.name,actuator_order=source_search["actuator_order"],reference=searched.tolist())
    else:
        searched, search_result=search(root,sim,data,wrist,search_acts)
    if args.fit_loaded:
        from search_spool_grip import refine_loaded
        searched, search_result["loaded"]=refine_loaded(sim,data,np.concatenate([digit[0] for digit in grip_digits]),
            searched,frozen,robot_velocity,moving,vel,tracks,positions)
    searched_refs=np.split(searched,np.cumsum([len(digit[0]) for digit in grip_digits])[:-1])
peak_pen=0.
peak_self_pen=0.
worst_self=None
middle_spool_pen=0.
worst_pair=[]
max_turns=0.
nearest_material=None
hand_prefixes=("g1_a/wuji_left/","g1_a/wuji_right/","g1_b/wuji_left/","g1_b/wuji_right/")
hand_frames=np.zeros(4,dtype=int)
roles_longest=roles_streak=0.
placed_longest=placed_streak=0.
if args.verify_roles:
    audited_pad=sim.geom("dressing_pad_contact").id
    from wound_surface import upper_skin_point,skin_in_pad
    role_wound=upper_skin_point(sim,data)
    audited_skin=sim.geom("manikin_forearm").id
    initial_pad_to_skin_mm=1000*mujoco.mj_geomDistance(sim,data,audited_pad,audited_skin,1.,None)
free_hold_gap=0.
free_hold_error=0.
release_observation_s=0.
position_actuators=np.array([sim.actuator(a.get("name")).id for a in root.find("actuator") if a.tag=="position"])
finger_commands=sim.jnt_qposadr[sim.actuator_trnid[position_actuators,0]]
left_ids=[sim.joint(n).id for n in names if n.startswith("g1_b/left_")]
left_q,left_v=sim.jnt_qposadr[left_ids],sim.jnt_dofadr[left_ids]
left_offset=np.zeros(len(left_q))
ref_forearm=state.body("training_forearm_dynamic")
guide_geoms=[g for g in range(sim.ngeom) if sim.geom_contype[g] and
             sim.body(sim.geom_bodyid[g]).name.startswith("g1_b/wuji_right/")]
obstacles=[sim.geom("manikin_forearm").id]+[g for g in range(sim.ngeom)
          if sim.geom_contype[g] and sim.body(sim.geom_bodyid[g]).name in ("bandage_spool","payout_drum")]
guide_wrist=sim.body("g1_b/wuji_right/r_wrist").id
brace_time=0.
guard_reduced_steps=0
guide_active=False
guide_active_time=0.
max_grasp_slip=0.
first_grasp_loss=None
a_left=[sim.joint(j).id for j in range(sim.njnt) if sim.joint(j).name.startswith("g1_a/left_")
        and any(part in sim.joint(j).name for part in ("shoulder","elbow","wrist"))]
a_q,a_v=sim.jnt_qposadr[a_left],sim.jnt_dofadr[a_left]
a_pose=data.qpos[a_q].copy()
a_wrist=sim.body("g1_a/wuji_left/l_wrist").id
initial_palm=state.body("g1_a/wuji_left/l_wrist").xpos.copy()
initial_palm_rotation=state.body("g1_a/wuji_left/l_wrist").xmat.reshape(3,3).copy()
if args.settle_palm:
    rest_arm=state.body("training_forearm_dynamic")
    palm_local=rest_arm.xmat.reshape(3,3).T@(initial_palm-rest_arm.xpos)
    support_integral=np.zeros(3)
if args.follow_dressing:
    if not (args.support_feedback and args.verify_roles): parser.error("Dressing tracking requires the placed dressing and role force measurements")
    right_ids=[j for j in range(sim.njnt) if sim.joint(j).name.startswith(("g1_a/right_shoulder","g1_a/right_elbow","g1_a/right_wrist"))]
    rq,rv=sim.jnt_qposadr[right_ids],sim.jnt_dofadr[right_ids]
    right_pose=data.qpos[rq].copy()
    dress_geom=sim.geom("dressing_pad_contact").id
    right_surfaces=[g for g in range(sim.ngeom) if sim.geom_contype[g] and sim.body(sim.geom_bodyid[g]).name.startswith("g1_a/wuji_right/")]
    closest=min(right_surfaces,key=lambda g:mujoco.mj_geomDistance(sim,data,g,dress_geom,.5,None))
    pts=np.zeros(6)
    initial_gap=mujoco.mj_geomDistance(sim,data,closest,dress_geom,.5,pts)
    pad_skin_gap=mujoco.mj_geomDistance(sim,data,dress_geom,sim.geom("manikin_forearm").id,1.,None)
    if pad_skin_gap>.005:
        parser.error(f"Dressing is {1000*pad_skin_gap:.1f} mm away from skin; complete placement before tracking it")
    touch_body=sim.geom_bodyid[closest]
    point_local=data.xmat[touch_body].reshape(3,3).T@(pts[:3]-data.xpos[touch_body])
    arm0=data.body("training_forearm_dynamic")
    seed_rot=arm0.xmat.reshape(3,3)
    anchor_local=seed_rot.T@(pts[:3]-arm0.xpos)
    target_rot=seed_rot.T@data.xmat[touch_body].reshape(3,3)
    inward=seed_rot.T@(data.geom_xpos[dress_geom]-data.body("g1_a/wuji_right/r_wrist").xpos)
    inward/=max(np.linalg.norm(inward),1.e-9)
    compression=0.
    previous_dressing_load=0.
carry_geoms=[g for g in range(sim.ngeom) if sim.geom_contype[g] and
             sim.body(sim.geom_bodyid[g]).name.startswith(("g1_b/wuji_left/","g1_b/left_elbow","g1_b/left_wrist"))]
carry_jac=np.zeros((3,sim.nv))
steer_axial=0.
opposed_s=0.
free_opposed_s=0.
grip_torques=np.zeros(sim.nv)
handle_id=sim.geom("bandage_handle_prototype").id
digit_for_geom={g:i for i,(_,_,_,geoms) in enumerate(grip_digits) for g in geoms}
filtered_load=np.zeros(len(grip_digits))
force_trim=np.zeros(len(grip_digits))
peak_load=np.zeros(len(grip_digits))
peak_digit_load=np.zeros(2)
stop_initial_pen=0.
stop_hand_pen=0.
stop_force=0.
last_clean_hold=0.
longest_clean_hold=0.
snap_best=None
snap_seated=False
snap_ever_outside=False
snap_peak_press=0.
patch_log=[]
patch_wrenches=np.zeros((len(grip_digits),3))
pad_load=np.zeros(len(grip_digits))
recovering=False
switch_dwell=0.
reach_blend=0.
switch_events=[]
patch_torque=np.zeros(sim.nv)
if args.pad_reach_mm:
    registered_pads=[]
    spool_state=data.body("bandage_spool")
    for acts,dofs,_,geoms in grip_digits:
        choices=[]
        for g in geoms:
            pair=np.zeros(6)
            dist=mujoco.mj_geomDistance(sim,data,handle_id,g,.08,pair)
            if abs(dist)<1.e-8 or dist>=.08: continue
            body=sim.geom_bodyid[g]
            choices.append((dist,body,data.xmat[body].reshape(3,3).T@(pair[3:]-data.xpos[body]),
                            spool_state.xmat.reshape(3,3).T@(pair[:3]-spool_state.xpos)))
        if not choices: raise ValueError("No finger patch within the reacquisition range")
        _,body,local,pad=min(choices,key=lambda item:item[0])
        registered_pads.append((body,local,pad,np.zeros(len(acts))))
saddle_penetration=np.zeros(2)
saddle_peak_force=0.
saddle_initial_pen=np.zeros(2)
saddle_preloss_pen=np.zeros(2)
saddle_worst=[None,None]
if args.finger_saddle:
    saddle_geoms={g:sim.geom(g).name for g in range(sim.ngeom) if sim.geom(g).name.startswith("saddle_")}
previous_spool_angle=None
opposition=False
arc_in_opposition=0.
held_arc=0.
longest_held_arc=0.
sum_loaded_arc=0.
last_observed_angle=None
preloss_peak_pen=0.
preloss_middle_pen=0.
phase_time=0.
reel_trim=np.zeros(3)
feed_rate=1.
tail_released=False
carried_arc=0.
carried_turns_peak=0.
material_turns_before_slip=0.
local_axis=np.array([.34,-.17,-.04])
local_axis/=np.linalg.norm(local_axis)
local_x=np.cross([0.,0.,1.],local_axis)
local_x/=np.linalg.norm(local_x)
local_y=np.cross(local_axis,local_x)
transfer_duration=.4 if args.gradual_transfer else 0.
support_wrench=np.zeros(6)
spool_body=sim.body("bandage_spool").id
numerical_failure=None
if args.forecast_grip:
    forecast_bias=np.zeros(sum(len(digit[0]) for digit in grip_digits))
    forecast_acts=np.concatenate([digit[0] for digit in grip_digits])
    forecast_history=[]
    rng=np.random.default_rng(5207)
if args.arm_load_compensation:
    arm_motors=np.array([sim.actuator(a.get("name")).id for a in root.findall("./actuator/motor")
                        if any(k in a.get("joint","") for k in ("shoulder","elbow","wrist","waist"))])
    motor_dofs=sim.jnt_dofadr[sim.actuator_trnid[arm_motors,0]]
    motor_reactions=np.zeros(len(arm_motors))
    saturated_steps=0
    saturation_counts=np.zeros(len(arm_motors),dtype=int)
    motor_q=sim.jnt_qposadr[sim.actuator_trnid[arm_motors,0]]
    actual_q=data.qpos[motor_q].copy()
    actual_v=data.qvel[motor_dofs].copy()
    last_target=actual_q.copy()
    max_tracking=0.
    motor_names=[sim.joint(sim.actuator_trnid[a,0]).name for a in arm_motors]
    kp=np.array([110 if "waist" in n else (24 if "wrist" in n else 65) for n in motor_names])
    kd=np.array([5. if "waist" in n else (1. if "wrist" in n else 2.8) for n in motor_names])
if args.balance_preload:
    balanced_acts=np.concatenate([digit[0] for digit in grip_digits])
    preload_bias=np.zeros(len(balanced_acts))
    balance_trace=[]
duration=(1.05 if args.preload else .8) if args.test_hold else args.orbit_seconds+1.25+args.release_proof_seconds+(2 if args.grip_clock else 0)
for step in range(round((duration+transfer_duration)/dt)):
    t=step*dt
    motion_t=t-transfer_duration
    if args.grip_clock and t>.25:
        feed_rate+=np.clip(float(opposition)-feed_rate,-dt/.045,dt/.06)
        phase_time+=dt*feed_rate
        motion_t=.25+phase_time
    if motion_t>.25:
        elapsed=motion_t-.25
        motion_t=.25+min(elapsed,args.orbit_seconds)*4./args.orbit_seconds+max(0.,elapsed-args.orbit_seconds)
    if args.preload and step==round(.25/dt):
        if args.gradual_transfer or args.balance_preload:
            # Reproduce the measured stand reaction at release, then remove it continuously.
            support_wrench=stand_reaction(sim,data,spool_body)
        data.eq_active[sim.equality("pickup_stand").id]=0
    if args.gradual_transfer and t>=.25:
        u=np.clip((t-.25)/transfer_duration,0.,1.)
        data.xfrc_applied[spool_body]=(1-u*u*(3-2*u))*support_wrench
    phase=0. if args.test_hold else np.clip((motion_t-.25)/4.,0.,1.)
    progress=(len(frames)-1)*phase*phase*(3-2*phase)
    i=min(int(progress),len(frames)-2)
    f=progress-i
    joints=(1-f)*tracks[i]+f*tracks[i+1]
    data.qpos[frozen]=fixed_pose
    data.qpos[moving]=joints
    data.qvel[robot_velocity]=0.
    data.qvel[vel]=(joints-last)/dt
    last=joints
    if args.support_feedback:
        data.qpos[a_q]=a_pose
        mujoco.mj_kinematics(sim,data)
        mujoco.mj_comPos(sim,data)
        target=initial_palm+.04*axis*min(t/.8,1.)
        target[2]+=np.clip(1.1*(initial_center[2]-data.geom("manikin_forearm").xpos[2]),-.006,.020)
        if args.settle_palm:
            arm=data.body("training_forearm_dynamic")
            error=initial_palm-(arm.xpos+arm.xmat.reshape(3,3)@palm_local)
            support_integral=np.clip(support_integral+4*dt*error,-.018,.018)
            target=initial_palm+np.clip(1.2*error+support_integral,-.022,.022)
        jp,jr=np.zeros((3,sim.nv)),np.zeros((3,sim.nv))
        mujoco.mj_jacBody(sim,data,jp,jr,a_wrist)
        A=np.vstack((jp[:,a_v],.07*jr[:,a_v]))
        err=np.r_[target-data.xpos[a_wrist],.07*Rotation.from_matrix(initial_palm_rotation@data.xmat[a_wrist].reshape(3,3).T).as_rotvec()]
        rate=A.T@np.linalg.solve(A@A.T+.0004*np.eye(6),8*err)
        new=np.clip(a_pose+dt*np.clip(rate,-.7,.7),*sim.jnt_range[a_left].T)
        data.qvel[a_v]=(new-a_pose)/dt
        data.qpos[a_q]=a_pose=new
    if args.follow_dressing:
        data.qpos[rq]=right_pose
        mujoco.mj_kinematics(sim,data)
        mujoco.mj_comPos(sim,data)
        arm=data.body("training_forearm_dynamic")
        R=arm.xmat.reshape(3,3)
        current=data.xpos[touch_body]+data.xmat[touch_body].reshape(3,3)@point_local
        compression=np.clip(compression+dt*np.clip(.003*(.45-previous_dressing_load),-.008,.003),-.005,.008)
        err=arm.xpos+R@(anchor_local+compression*inward)-current
        rot_err=Rotation.from_matrix(R@target_rot@data.xmat[touch_body].reshape(3,3).T).as_rotvec()
        j1,j2=np.zeros((3,sim.nv)),np.zeros((3,sim.nv))
        mujoco.mj_jac(sim,data,j1,j2,current,touch_body)
        M=np.vstack((j1[:,rv],.05*j2[:,rv],.014*np.eye(len(rv))))
        target=np.r_[9.*err,.35*rot_err,np.zeros(len(rv))]
        rate=np.clip(np.linalg.lstsq(M,target,rcond=None)[0],-.75,.75)
        nxt=np.clip(right_pose+dt*rate,*sim.jnt_range[right_ids].T)
        data.qvel[rv]=(nxt-right_pose)/dt
        data.qpos[rq]=right_pose=nxt
    mujoco.mj_kinematics(sim,data)
    orient=data.body(wrist).xmat.reshape(3,3) @ relative.T
    commanded_spool=(1-f)*positions[i]+f*positions[i+1]
    if args.pickup_grip or args.regrip_deg or args.transverse_grasp or args.centered_yoke:
        commanded_spool=data.body(wrist).xpos-orient@grasp_offset
    if args.follow_forearm or args.steer_roll:
        arm=data.body("training_forearm_dynamic")
        transform=arm.xmat.reshape(3,3)@ref_forearm.xmat.reshape(3,3).T
        wrist_target=arm.xpos+transform@(data.body(wrist).xpos-ref_forearm.xpos)
        rot_target=transform@data.body(wrist).xmat.reshape(3,3)
        if args.steer_roll:
            sheet=fabric_rows(data)
            current_axis=transform@axis
            measured=(sheet[args.clasp_row].mean(axis=0)-sheet[0].mean(axis=0))@current_axis
            if 1.5<motion_t<4.5:
                steer_axial=np.clip(steer_axial+np.clip(-.8*measured*dt,-.00004,.00004),-.036,.036)
            wrist_target=data.body(wrist).xpos.copy()+steer_axial*current_axis
            rot_target=data.body(wrist).xmat.reshape(3,3).copy()
        nominal=data.qpos[left_q].copy()
        data.qpos[left_q]=np.clip(nominal+left_offset,*sim.jnt_range[left_ids].T)
        mujoco.mj_kinematics(sim,data)
        mujoco.mj_comPos(sim,data)
        jp,jr=np.zeros((3,sim.nv)),np.zeros((3,sim.nv))
        mujoco.mj_jacBody(sim,data,jp,jr,sim.body(wrist).id)
        error=np.r_[wrist_target-data.body(wrist).xpos,
                    .08*Rotation.from_matrix(rot_target@data.body(wrist).xmat.reshape(3,3).T).as_rotvec()]
        J=np.vstack((jp[:,left_v],.08*jr[:,left_v]))
        if args.steer_roll:
            mats=[J,.012*np.eye(len(left_q))]
            goals=[error,-.012*left_offset]
            for g in carry_geoms:
                points=np.zeros(6)
                distance=mujoco.mj_geomDistance(sim,data,sim.geom("manikin_forearm").id,g,.014,points)
                if abs(distance)<1.e-8 or distance>=.005: continue
                normal=(points[3:]-points[:3])/distance
                mujoco.mj_jac(sim,data,carry_jac,None,points[3:],sim.geom_bodyid[g])
                mats.append(4*(normal@carry_jac[:,left_v])[None,:])
                goals.append([4*(.005-distance)])
            change=np.linalg.lstsq(np.vstack(mats),np.concatenate(goals),rcond=None)[0]
        else:
            change=J.T@np.linalg.solve(J@J.T+.0001*np.eye(6),error)
        offset=np.clip(nominal+left_offset+np.clip(.07*change,-.0018,.0018),*sim.jnt_range[left_ids].T)-nominal
        data.qvel[left_v]+=(offset-left_offset)/dt
        left_offset=offset
        data.qpos[left_q]=nominal+offset
        mujoco.mj_kinematics(sim,data)
        orient=data.body(wrist).xmat.reshape(3,3)@relative.T
        commanded_spool=data.body(wrist).xpos-orient@grasp_offset
    if args.reel_servo:
        nominal=data.qpos[left_q].copy()
        nominal_pos=data.body(wrist).xpos.copy()
        nominal_rot=data.body(wrist).xmat.reshape(3,3).copy()
        if opposition and t>=.25:
            velocity=args.reel_servo*(commanded_spool-data.body("bandage_spool").xpos)
            velocity*=min(1.,.10/max(1.e-9,np.linalg.norm(velocity)))
            reel_trim+=dt*velocity
            reel_trim*=min(1.,.045/max(1.e-9,np.linalg.norm(reel_trim)))
        data.qpos[left_q]=nominal+left_offset
        mujoco.mj_kinematics(sim,data)
        mujoco.mj_comPos(sim,data)
        jp,jr=np.zeros((3,sim.nv)),np.zeros((3,sim.nv))
        mujoco.mj_jacBody(sim,data,jp,jr,sim.body(wrist).id)
        J=np.vstack((jp[:,left_v],.08*jr[:,left_v]))
        error=np.r_[nominal_pos+reel_trim-data.body(wrist).xpos,
                    .08*Rotation.from_matrix(nominal_rot@data.body(wrist).xmat.reshape(3,3).T).as_rotvec()]
        update=J.T@np.linalg.solve(J@J.T+.0001*np.eye(6),error)
        offset=np.clip(nominal+left_offset+np.clip(.12*update,-1.8*dt,1.8*dt),*sim.jnt_range[left_ids].T)-nominal
        data.qvel[left_v]+=(offset-left_offset)/dt
        left_offset=offset
        data.qpos[left_q]=nominal+offset
        mujoco.mj_kinematics(sim,data)
        orient=data.body(wrist).xmat.reshape(3,3)@relative.T
    if args.roll_trim_deg:
        nominal=data.qpos[left_q].copy()
        roll_angle=np.deg2rad(args.roll_trim_deg)*np.sin(np.pi*min(1.,phase*2.))**2
        desired=Rotation.from_rotvec(orient[:,2]*roll_angle).as_matrix()@orient
        wrist_goal=commanded_spool+desired@grasp_offset
        data.qpos[left_q]=nominal+left_offset
        mujoco.mj_kinematics(sim,data)
        mujoco.mj_comPos(sim,data)
        jp,jr=np.zeros((3,sim.nv)),np.zeros((3,sim.nv))
        mujoco.mj_jacBody(sim,data,jp,jr,sim.body(wrist).id)
        J=np.vstack((jp[:,left_v],.08*jr[:,left_v]))
        error=np.r_[wrist_goal-data.body(wrist).xpos,
                    .08*Rotation.from_matrix(desired@relative@data.body(wrist).xmat.reshape(3,3).T).as_rotvec()]
        update=J.T@np.linalg.solve(J@J.T+.0001*np.eye(6),error)
        offset=np.clip(nominal+left_offset+np.clip(.15*update,-1.6*dt,1.6*dt),*sim.jnt_range[left_ids].T)-nominal
        data.qvel[left_v]+=(offset-left_offset)/dt
        left_offset=offset
        data.qpos[left_q]=nominal+offset
        mujoco.mj_kinematics(sim,data)
        orient=data.body(wrist).xmat.reshape(3,3)@relative.T
    if args.palm_follow:
        nominal=data.qpos[left_q].copy()
        nominal_pos=data.body(wrist).xpos.copy()
        nominal_rot=data.body(wrist).xmat.reshape(3,3).copy()
        measured=data.body("bandage_spool")
        tool_rot=measured.xmat.reshape(3,3)
        delta=measured.xpos+tool_rot@grasp_offset-nominal_pos
        correction=args.palm_follow*delta*min(1.,.014/max(np.linalg.norm(delta),1.e-9))
        angle=Rotation.from_matrix(tool_rot@relative@nominal_rot.T).as_rotvec()
        rot_target=Rotation.from_rotvec(args.palm_follow*angle*min(1.,.22/max(np.linalg.norm(angle),1.e-9))).as_matrix()@nominal_rot
        data.qpos[left_q]=nominal+left_offset
        mujoco.mj_kinematics(sim,data)
        mujoco.mj_comPos(sim,data)
        jp,jr=np.zeros((3,sim.nv)),np.zeros((3,sim.nv))
        mujoco.mj_jacBody(sim,data,jp,jr,sim.body(wrist).id)
        J=np.vstack((jp[:,left_v],.08*jr[:,left_v]))
        error=np.r_[nominal_pos+correction-data.body(wrist).xpos,
                    .08*Rotation.from_matrix(rot_target@data.body(wrist).xmat.reshape(3,3).T).as_rotvec()]
        update=J.T@np.linalg.solve(J@J.T+.0001*np.eye(6),error)
        offset=np.clip(nominal+left_offset+np.clip(.06*update,-dt,dt),*sim.jnt_range[left_ids].T)-nominal
        data.qvel[left_v]+=(offset-left_offset)/dt
        left_offset=offset
        data.qpos[left_q]=nominal+offset
        mujoco.mj_kinematics(sim,data)
    if not args.contact_grasp:
        data.mocap_pos[handle]=commanded_spool
        data.mocap_quat[handle]=np.roll(Rotation.from_matrix(orient).as_quat(),1)
    run_guide=args.guide_tab and (not args.gate_guide or (first_grasp_loss is None and carried_turns_peak>=.78 and material_turns_before_slip>=.75))
    if receiving and not receiving.transfer_ready: run_guide=False
    if receiving and not run_guide and progress/(len(frames)-1)>=args.receiving_onset and (receiver_started or first_grasp_loss is None):
        if guide_active or not receiver_started:
            receiving.previous=data.qpos[receiving.q].copy()
        receiver_started=True
        receiving.advance(sim,data,progress/(len(frames)-1),dt,lost=first_grasp_loss is not None)
    if run_guide or args.clearance_watch:
        if args.gate_guide and not guide_active and not args.clearance_watch:
            guide_pose=data.qpos[guide_q].copy()
        guide_active_time+=dt*run_guide
        nominal_rotation=data.xmat[guide_wrist].reshape(3,3).copy()
        data.qpos[guide_q]=guide_pose
        mujoco.mj_kinematics(sim,data)
        mujoco.mj_comPos(sim,data)
        rows=fabric_rows(data)
        anchor=rows[0].mean(axis=0)
        tab=rows[args.clasp_row].mean(axis=0)
        outward=anchor-data.geom("manikin_forearm").xpos
        outward-=axis*(axis@outward)
        outward/=max(np.linalg.norm(outward),1.e-9)
        proximity=np.linalg.norm(data.body("bandage_spool").xpos-anchor)
        target=anchor+.023*outward
        if proximity<.085:
            target=anchor+.055*outward-.035*axis
        elif np.linalg.norm(tab-anchor)<.035 and motion_t>2.0:
            target=(tab+anchor)/2+.002*outward
        bracing=args.moving_brace and phase<.75 and first_grasp_loss is None
        if bracing:
            shaft_now=orient[:,2]
            down=np.array([0.,0.,-1.])
            down-=shaft_now*(shaft_now@down)
            down/=max(np.linalg.norm(down),1.e-9)
            target=commanded_spool+.035*shaft_now+.013*down
        if motion_t>=5.:
            target=vertices[-2:].mean(axis=0)+.085*outward
        jac=np.zeros((3,sim.nv))
        mujoco.mj_jacSite(sim,data,jac,None,tip_site)
        guide_point=data.site_xpos[tip_site]
        if args.contact_finish:
            socket=data.body("snap_socket")
            head=data.geom("snap_head").xpos
            button_pos=data.geom("snap_button").xpos
            normal_axis=socket.xmat.reshape(3,3)[:,2]
            to_socket=socket.xpos-head
            tangential=to_socket-normal_axis*(to_socket@normal_axis)
            if first_grasp_loss is None and carried_turns_peak>=.75 and material_turns_before_slip>=.75 and np.linalg.norm(to_socket)<.035:
                finish_pad_time+=dt
                surface=data.geom_xpos[finish_geom]+finish_verts@data.geom_xmat[finish_geom].reshape(3,3).T
                guide_point=surface[np.argmin(np.linalg.norm(surface-button_pos,axis=1))]
                height=.006 if np.linalg.norm(tangential)>.003 else -.0018
                if engaged is not None: height=.055
                target=button_pos+height*normal_axis+tangential*min(.4,.003/max(np.linalg.norm(tangential),1.e-9))
                mujoco.mj_jac(sim,data,jac,None,guide_point,finish_body)
        error=target-guide_point
        velocity=error*min(9.,.16/max(np.linalg.norm(error),1.e-9))
        if args.clearance_watch and not run_guide:
            velocity=np.zeros(3)
        J=jac[:,guide_v]
        if args.protected_guide:
            angular=np.zeros_like(jac)
            mujoco.mj_jacBody(sim,data,None,angular,guide_wrist)
            rotation_error=Rotation.from_matrix(nominal_rotation@data.xmat[guide_wrist].reshape(3,3).T).as_rotvec()
            matrices=[J,.035*angular[:,guide_v],.015*np.eye(len(guide_q))]
            rhs=[velocity,.14*rotation_error,np.zeros(len(guide_q))]
            near_pairs=[]
            for g in guide_geoms:
                for obstacle in obstacles:
                    if bracing and obstacle==handle_id and sim.body(sim.geom_bodyid[g]).name.endswith("r_index_finger_distal"):
                        continue
                    segment_out=np.zeros(6)
                    dist=mujoco.mj_geomDistance(sim,data,obstacle,g,.012,segment_out)
                    if dist>=.006 or abs(dist)<1.e-8:
                        continue
                    outward_normal=(segment_out[3:]-segment_out[:3])/dist
                    if np.linalg.norm(outward_normal)<.5:
                        continue
                    if args.guard_step:
                        near_pairs.append((obstacle,g,dist))
                    mujoco.mj_jac(sim,data,jac,None,segment_out[3:],sim.geom_bodyid[g])
                    matrices.append(3*(outward_normal@jac[:,guide_v])[None,:])
                    rhs.append([3*min(.3,30*(.006-dist))])
            dq=np.linalg.lstsq(np.vstack(matrices),np.concatenate(rhs),rcond=None)[0]
        else:
            dq=J.T@np.linalg.solve(J@J.T+.0004*np.eye(3),velocity)
        next_pose=np.clip(guide_pose+dt*np.clip(dq,-1.5,1.5),*sim.jnt_range[guide_ids].T)
        if args.guard_step and near_pairs:
            delta_pose=next_pose-guide_pose
            before=min(pair[2] for pair in near_pairs)
            for scale in (1.,.5,.25,0.):
                next_pose=guide_pose+scale*delta_pose
                data.qpos[guide_q]=next_pose
                mujoco.mj_kinematics(sim,data)
                clearance=min(mujoco.mj_geomDistance(sim,data,a,b,.012,None) for a,b,_ in near_pairs)
                if clearance>=min(.003,before)-1.e-7 or scale==0.:
                    guard_reduced_steps+=int(scale<1.)
                    break
        data.qvel[guide_v]=(next_pose-guide_pose)/dt
        data.qpos[guide_q]=guide_pose=next_pose
    guide_active=run_guide
    release_now=(engaged is not None and snap_seated and t-engaged>=.10) if args.contact_finish else motion_t>=5.
    if not tail_released and release_now:
        tail_released=True
        real_release_s=t
        if args.precut:
            data.eq_active[[sim.equality(f"{label}_{side}").id for label in ("initial_tail","perforation") for side in (0,1)]]=0
        else:
            data.eq_active[:4]=0
    if args.arm_anchor:
        data.ctrl[position_actuators]=data.qpos[finger_commands]
    if args.loaded_grip_n:
        mujoco.mj_kinematics(sim,data)
        mujoco.mj_comPos(sim,data)
        if args.wrench_grip and step%5==0:
            body=data.body("bandage_spool")
            angle=Rotation.from_matrix(orient@body.xmat.reshape(3,3).T).as_rotvec()
            speed=data.joint("bandage_spool_free").qvel
            correction=np.r_[np.clip(70*(commanded_spool-body.xpos)-2*speed[:3],-3.,3.),
                             np.clip(.12*angle-.004*(body.xmat.reshape(3,3)@speed[3:]),-.15,.15)]
            grip_torques=initial_grasp_wrench(sim,data,correction)
        handle_geom=sim.geom("bandage_handle_prototype").id
        if args.patch_stiffness:
            # Use the measured pad loads from the last step; apply only finger torques.
            patch_torque[:]=0.
            patch_wrenches[:]=0.
            pad_load[:]=0.
            spool_state=data.body("bandage_spool")
            rot=spool_state.xmat.reshape(3,3)
            if args.patch_damping:
                tool_vel=np.zeros(6)
                wrist_vel=np.zeros(6)
                mujoco.mj_objectVelocity(sim,data,mujoco.mjtObj.mjOBJ_BODY,spool_body,tool_vel,0)
                mujoco.mj_objectVelocity(sim,data,mujoco.mjtObj.mjOBJ_BODY,sim.body(wrist).id,wrist_vel,0)
            for ci,c in enumerate(data.contact):
                if handle_geom not in c.geom or min(c.geom)<0: continue
                other=c.geom[1] if c.geom[0]==handle_geom else c.geom[0]
                digit=digit_for_geom.get(other)
                if digit is None: continue
                wrench=np.zeros(6)
                mujoco.mj_contactForce(sim,data,ci,wrench)
                pad_load[digit]+=max(0.,wrench[0])
                local=rot.T@(c.pos-spool_state.xpos)
                error=commanded_spool+orient@local-c.pos
                normal=c.frame[:3]
                force=args.patch_stiffness*(error-normal*(normal@error))
                if args.patch_damping:
                    actual_speed=tool_vel[3:]+np.cross(tool_vel[:3],c.pos-spool_state.xipos)
                    desired_speed=wrist_vel[3:]+np.cross(wrist_vel[:3],c.pos-data.body(wrist).xipos)
                    delta_speed=desired_speed-actual_speed
                    force+=args.patch_damping*(delta_speed-normal*(normal@delta_speed))
                force*=min(1.,.7*max(0.,wrench[0])/max(np.linalg.norm(force),1.e-9))
                jac=np.zeros((3,sim.nv))
                mujoco.mj_jac(sim,data,jac,None,c.pos,sim.geom_bodyid[other])
                patch_torque+=jac.T@force
                patch_wrenches[digit]+=force
        if args.switch_reach:
            thumb=pad_load[0]>.1
            opposing=np.count_nonzero(pad_load[1:]>.1)
            condition=(thumb and opposing>=2) if recovering else (not thumb or opposing==0)
            switch_dwell=switch_dwell+dt if condition and t>=.25 else 0.
            if switch_dwell>=(.035 if recovering else .012):
                recovering=not recovering
                switch_dwell=0.
                if t<=1.5: switch_events.append(dict(time_s=t,recovering=recovering,loads_n=pad_load.tolist()))
            reach_blend+=np.clip(float(recovering)-reach_blend,-dt/.04,dt/.04)
        for digit_i,(acts,dofs,reference,geoms) in enumerate(grip_digits):
            best_dist=.05
            contact=None
            for g in geoms:
                points=np.zeros(6)
                dist=mujoco.mj_geomDistance(sim,data,handle_geom,g,.05 if args.force_feedback else best_dist,points)
                if dist<best_dist and abs(dist)>1.e-8:
                    best_dist,contact=dist,(g,points)
            control=reference.copy()
            if contact is not None:
                g,points=contact
                outward=(points[3:]-points[:3])/best_dist
                jac=np.zeros((3,sim.nv))
                mujoco.mj_jac(sim,data,jac,None,points[3:],sim.geom_bodyid[g])
                torque=jac[:,dofs].T@(-args.loaded_grip_n*outward)
                control+=np.clip(torque/sim.actuator_gainprm[acts,0],-.45,.45)
            if args.wrench_grip and np.linalg.norm(grip_torques[dofs])>1.e-5:
                current=data.qpos[sim.jnt_qposadr[sim.actuator_trnid[acts,0]]]
                control=current+.15*(reference-current)+grip_torques[dofs]/sim.actuator_gainprm[acts,0]
            if args.force_feedback and contact is not None:
                error=args.loaded_grip_n-filtered_load[digit_i]
                force_trim[digit_i]=np.clip(force_trim[digit_i]+8*error*dt,-args.loaded_grip_n,2*args.loaded_grip_n)
                extra=np.clip(.45*error+force_trim[digit_i],-args.loaded_grip_n,2*args.loaded_grip_n)
                control+=(jac[:,dofs].T@(-extra*outward))/sim.actuator_gainprm[acts,0]
                if args.shear_feedback and filtered_load[digit_i]>.05:
                    body=data.body("bandage_spool")
                    local=body.xmat.reshape(3,3).T@(points[:3]-body.xpos)
                    point_error=commanded_spool+orient@local-points[:3]
                    tangent=point_error-outward*(outward@point_error)
                    force=180*tangent
                    cap=.7*min(filtered_load[digit_i],args.loaded_grip_n)
                    force*=min(1.,cap/max(np.linalg.norm(force),1.e-9))
                    control+=jac[:,dofs].T@force/sim.actuator_gainprm[acts,0]
            if args.search_reference:
                control=searched_refs[digit_i]
                if args.patch_stiffness:
                    control=control+patch_torque[dofs]/sim.actuator_gainprm[acts,0]
                    if args.pad_reach_mm:
                        body,local,pad,bias=registered_pads[digit_i]
                        if step%4==0 and t>=.20:
                            point=data.xpos[body]+data.xmat[body].reshape(3,3)@local
                            inward=-np.r_[pad[:2],0.]
                            inward/=max(np.linalg.norm(inward),1.e-9)
                            target=spool_state.xpos+rot@(pad+.001*args.pad_reach_mm*inward)
                            jac_pad=np.zeros((3,sim.nv))
                            mujoco.mj_jac(sim,data,jac_pad,None,point,body)
                            J=jac_pad[:,dofs]
                            change=J.T@np.linalg.solve(J@J.T+.00008*np.eye(3),target-point)
                            if args.switch_reach and not recovering:
                                bias*=.95
                            elif pad_load[digit_i]<2.:
                                bias[:]=np.clip(bias+np.clip(.28*change,-.012,.012),-.55,.55)
                            elif pad_load[digit_i]>5.:
                                bias*=.95
                        control+=bias*(reach_blend if args.switch_reach else 1.)
                    if args.restore_load and contact is not None and t>=.18:
                        target=args.restore_load*(1.5 if digit_i==0 else 1.)
                        squeeze=np.clip(target-pad_load[digit_i],-.5*target,target)
                        torque=jac[:,dofs].T@(-squeeze*outward)
                        control+=np.clip(torque/sim.actuator_gainprm[acts,0],-.35,.35)
            data.ctrl[acts]=np.clip(control,*sim.actuator_ctrlrange[acts].T)
    if args.balance_preload:
        lo,hi=sim.actuator_ctrlrange[balanced_acts].T
        base_command=data.ctrl[balanced_acts].copy()
        command=np.clip(base_command+preload_bias,lo,hi)
        data.ctrl[balanced_acts]=command
        if .05<=t<.245 and step%20==0:
            mujoco.mj_forward(sim,data)
            def balance_residual():
                reaction=stand_reaction(sim,data,spool_body)
                loads=np.zeros(len(grip_digits))
                for ci,c in enumerate(data.contact):
                    if handle_id not in c.geom: continue
                    other=c.geom[1] if c.geom[0]==handle_id else c.geom[0]
                    if other in digit_for_geom:
                        wrench=np.zeros(6)
                        mujoco.mj_contactForce(sim,data,ci,wrench)
                        loads[digit_for_geom[other]]+=wrench[0]
                return np.r_[reaction[:3],reaction[3:]/.04,.35*(loads-args.loaded_grip_n)]
            residual=balance_residual()
            balance_trace.append(dict(time_s=t,reaction_n=residual[:3].tolist(),moment_nm=(.04*residual[3:6]).tolist()))
            sensitivity=np.zeros((len(residual),len(command)))
            warm=data.qacc_warmstart.copy()
            for j,act in enumerate(balanced_acts):
                delta=.012 if hi[j]-command[j]>=.012 else -.012
                data.ctrl[act]=command[j]+delta
                data.qacc_warmstart[:]=warm
                mujoco.mj_forwardSkip(sim,data,mujoco.mjtStage.mjSTAGE_VEL,1)
                sensitivity[:,j]=(balance_residual()-residual)/delta
                data.ctrl[act]=command[j]
            correction=lsq_linear(np.vstack((sensitivity,1.5*np.eye(len(command)))),np.r_[-residual,np.zeros(len(command))],
                                  bounds=(-.06,.06)).x
            preload_bias=np.clip(preload_bias+.7*correction,-.35,.35)
            data.qacc_warmstart[:]=warm
            data.ctrl[balanced_acts]=np.clip(base_command+preload_bias,lo,hi)
    if args.arm_load_compensation:
        motor_reactions+=(1.-np.exp(-dt/.012))*(data.qfrc_constraint[motor_dofs]-motor_reactions)
        feedback=0.
        if args.dynamic_arms:
            target=data.qpos[motor_q].copy()
            rate=np.clip((target-last_target)/dt,-4.,4.)
            last_target=target
            data.qpos[motor_q]=actual_q
            data.qvel[motor_dofs]=actual_v
            mujoco.mj_forward(sim,data)
            feedback=kp*(target-actual_q)+kd*(rate-actual_v)
            max_tracking=max(max_tracking,float(np.max(abs(target-actual_q))))
        reaction=motor_reactions
        if args.reaction_cap is not None:
            capacity=args.reaction_cap*np.abs(sim.actuator_gear[arm_motors,0])*np.min(np.abs(sim.actuator_ctrlrange[arm_motors]),axis=1)
            reaction=np.clip(motor_reactions,-capacity,capacity)
        command=(feedback+data.qfrc_bias[motor_dofs]-data.qfrc_passive[motor_dofs]-reaction)/sim.actuator_gear[arm_motors,0]
        bounded=np.clip(command,*sim.actuator_ctrlrange[arm_motors].T)
        saturated_steps+=int(np.any(np.abs(bounded-command)>1.e-6))
        saturation_counts+=np.abs(bounded-command)>1.e-6
        data.ctrl[arm_motors]=bounded
    if args.forecast_grip:
        nominal_ctrl=data.ctrl[forecast_acts].copy()
        if .4<=t<4.1 and first_grasp_loss is None and step%100==0:
            proposals=[forecast_bias,.5*forecast_bias,np.zeros_like(forecast_bias)]
            proposals+=[np.clip(forecast_bias+rng.normal(0,.16,len(forecast_bias)),-.5,.5) for _ in range(6)]
            costs=[]
            for offset in proposals:
                pred=copy.copy(data)
                pred.ctrl[forecast_acts]=np.clip(nominal_ctrl+offset,*sim.actuator_ctrlrange[forecast_acts].T)
                last_joint=joints.copy()
                cost=0.
                for k in range(100):
                    u=np.clip((motion_t+k*dt*4./args.orbit_seconds-.25)/4.,0.,1.)
                    progress=(len(tracks)-1)*u*u*(3-2*u)
                    ix=min(int(progress),len(tracks)-2)
                    w=progress-ix
                    cmd=(1-w)*tracks[ix]+w*tracks[ix+1]
                    pred.qpos[frozen]=fixed_pose
                    pred.qpos[moving]=cmd
                    pred.qvel[robot_velocity]=0.
                    pred.qvel[vel]=(cmd-last_joint)/dt
                    last_joint=cmd
                    mujoco.mj_step(sim,pred)
                    if np.any(pred.warning.number>data.warning.number) or pred.time<data.time:
                        cost=1.e6
                        break
                    if k%10==9:
                        goal=(1-w)*positions[ix]+w*positions[ix+1]
                        err=np.linalg.norm(pred.body("bandage_spool").xpos-goal)
                        slip_rot=Rotation.from_matrix((pred.body(wrist).xmat.reshape(3,3)@relative.T)@pred.body("bandage_spool").xmat.reshape(3,3).T).magnitude()
                        contacts=set()
                        for c in pred.contact:
                            if handle_id in c.geom and c.dist<=0:
                                other=c.geom[1] if c.geom[0]==handle_id else c.geom[0]
                                if other in digit_for_geom: contacts.add(digit_for_geom[other])
                        cost+=(1+k/100)*(err+.008*slip_rot+.004*(0 not in contacts or len(contacts)<2))
                costs.append(cost+.001*np.linalg.norm(offset))
                del pred
            choice=int(np.argmin(costs))
            forecast_bias=np.asarray(proposals[choice]).copy()
            forecast_history.append(dict(t_s=t,choice=choice,costs=costs,bias=forecast_bias.tolist()))
        data.ctrl[forecast_acts]=np.clip(nominal_ctrl+forecast_bias,*sim.actuator_ctrlrange[forecast_acts].T)
    mujoco.mj_step(sim,data)
    if any(data.warning[int(w)].number for w in (mujoco.mjtWarning.mjWARN_BADQACC,mujoco.mjtWarning.mjWARN_BADQVEL,mujoco.mjtWarning.mjWARN_BADQPOS)) or data.time<t:
        numerical_failure=t
        break
    if args.dynamic_arms:
        actual_q=data.qpos[motor_q].copy()
        actual_v=data.qvel[motor_dofs].copy()
    if args.force_feedback:
        load=np.zeros(len(grip_digits))
        for ci,c in enumerate(data.contact):
            if handle_id not in c.geom: continue
            other=c.geom[1] if c.geom[0]==handle_id else c.geom[0]
            if other in digit_for_geom:
                wrench=np.zeros(6)
                mujoco.mj_contactForce(sim,data,ci,wrench)
                load[digit_for_geom[other]]+=max(0.,wrench[0])
        filtered_load+=(1-np.exp(-dt/.012))*(load-filtered_load)
        peak_load=np.maximum(peak_load,load)
    if args.contact_grasp and motion_t<5:
        slip=np.linalg.norm(data.body("bandage_spool").xpos-commanded_spool)
        max_grasp_slip=max(max_grasp_slip,slip)
        if slip>.02 and first_grasp_loss is None:
            first_grasp_loss=t
    rows=fabric_rows(data)
    arm_axis=data.body("training_forearm_dynamic").xmat.reshape(3,3) @ np.array([.34,-.17,-.04])
    arm_axis/=np.linalg.norm(arm_axis)
    x=np.cross([0.,0.,1.],arm_axis)
    x/=np.linalg.norm(x)
    y=np.cross(arm_axis,x)
    delta=rows[:args.clasp_row+1].mean(axis=1)-data.geom("manikin_forearm").xpos
    angle=np.unwrap(np.arctan2(delta@y,delta@x))
    turns=(angle[-1]-angle[0])/(2*np.pi)
    arc_increment=0.
    if args.contact_grasp and motion_t<5 and first_grasp_loss is None:
        arm=data.body("training_forearm_dynamic")
        tool_local=arm.xmat.reshape(3,3).T@(data.body("bandage_spool").xpos-data.geom("manikin_forearm").xpos)
        tool_angle=np.arctan2(tool_local@local_y,tool_local@local_x)
        if t>=.25+transfer_duration or not args.preload:
            if previous_spool_angle is not None:
                change=tool_angle-previous_spool_angle
                arc_increment=np.arctan2(np.sin(change),np.cos(change))
                carried_arc+=arc_increment
            carried_turns_peak=max(carried_turns_peak,abs(carried_arc)/(2*np.pi))
            material_turns_before_slip=max(material_turns_before_slip,abs(turns))
            previous_spool_angle=tool_angle
    if motion_t<5.:
        max_turns=max(max_turns,abs(turns))
    gap=1000*np.linalg.norm(rows[0]-rows[args.clasp_row],axis=1).max()
    radii=np.hypot(delta@x,delta@y)
    observe_release=(real_release_s is not None and t-real_release_s>=.25) if args.contact_finish else motion_t>=5.25
    if observe_release:
        release_observation_s+=dt
        free_hold_gap=max(free_hold_gap,float(np.max(abs(radii-.048))))
        free_hold_error=max(free_hold_error,abs(abs(turns)-1))
    if 2.<motion_t<5. and step%10==0:
        line=rows.mean(axis=1)-data.geom("manikin_forearm").xpos
        winding=np.unwrap(np.arctan2(line@y,line@x))
        candidates=np.flatnonzero((abs(winding-winding[0])>1.9*np.pi)&(np.arange(len(rows))<110))
        if candidates.size:
            gaps=np.linalg.norm(rows[candidates]-rows[0],axis=2).max(axis=1)
            ix=int(np.argmin(gaps))
            if nearest_material is None or 1000*gaps[ix]<nearest_material["gap_mm"]:
                nearest_material=dict(time_s=t,row=int(candidates[ix]),gap_mm=1000*gaps[ix],
                                      material_turns=float((winding[candidates[ix]]-winding[0])/(2*np.pi)))
    normal=0.
    tab=rows[args.clasp_row]
    snap_press=0.
    segment=tab[1]-tab[0]
    hands=set()
    role_loads=np.zeros(2)
    pad_skin_load=right_pad_load=0.
    hand_on_strip=False
    digit_load=np.zeros(2)
    brace_loaded=False
    digit_normals=[None,None]
    contact_axes=[]
    for ci,c in enumerate(data.contact):
        if min(c.geom)>=0 and handle_id in c.geom:
            other=c.geom[1] if c.geom[0]==handle_id else c.geom[0]
            if other in digit_for_geom:
                reaction=np.zeros(6)
                mujoco.mj_contactForce(sim,data,ci,reaction)
                if reaction[0]>.1:
                    contact_axes.append((digit_for_geom[other],c.frame[:3].copy()*(1 if c.geom[0]==handle_id else -1)))
        if args.snap and min(c.geom)>=0 and any(sim.geom(g).name=="snap_button" for g in c.geom):
            if any(sim.body(sim.geom_bodyid[g]).name.startswith("g1_b/wuji_right/") for g in c.geom):
                reaction=np.zeros(6)
                mujoco.mj_contactForce(sim,data,ci,reaction)
                snap_press+=reaction[0]
        if args.snap and c.dist<=0 and min(c.geom)>=0:
            pair=[sim.body(sim.geom_bodyid[g]).name for g in c.geom]
            if any(n.startswith("snap_") for n in pair) and any(n.startswith(hand_prefixes) for n in pair):
                hand_on_strip=True
        if args.moving_brace and handle_id in c.geom and min(c.geom)>=0:
            if any(sim.body(sim.geom_bodyid[g]).name.endswith("wuji_right/r_index_finger_distal") for g in c.geom):
                load=np.zeros(6)
                mujoco.mj_contactForce(sim,data,ci,load)
                brace_loaded|=bool(load[0]>.01)
        if args.finger_stop_mm and min(c.geom)>=0 and any(sim.geom(g).name.startswith("handle_stop_") for g in c.geom):
            if any(sim.body(sim.geom_bodyid[g]).name.startswith("g1_b/wuji_left/") for g in c.geom):
                stop_hand_pen=max(stop_hand_pen,-1000*c.dist)
                if step==0: stop_initial_pen=max(stop_initial_pen,-1000*c.dist)
                reaction=np.zeros(6)
                mujoco.mj_contactForce(sim,data,ci,reaction)
                stop_force=max(stop_force,reaction[0])
        if args.finger_saddle and min(c.geom)>=0 and any(g in saddle_geoms for g in c.geom):
            hook=next(g for g in c.geom if g in saddle_geoms)
            other=c.geom[1] if c.geom[0]==hook else c.geom[0]
            digit=saddle_geoms[hook][7:].rsplit("_",1)[0]
            intended=sim.body(sim.geom_bodyid[other]).name.startswith("g1_b/wuji_left/l_"+digit+"_")
            slot=0 if intended else 1
            if step==0: saddle_initial_pen[slot]=max(saddle_initial_pen[slot],-c.dist*1000)
            if first_grasp_loss is None: saddle_preloss_pen[slot]=max(saddle_preloss_pen[slot],-c.dist*1000)
            if -c.dist*1000>saddle_penetration[slot]:
                saddle_worst[slot]=dict(t_s=t,geom=sim.geom(other).name,other=sim.body(sim.geom_bodyid[other]).name,rail=saddle_geoms[hook])
            saddle_penetration[slot]=max(saddle_penetration[slot],-c.dist*1000)
            wrench=np.zeros(6)
            mujoco.mj_contactForce(sim,data,ci,wrench)
            saddle_peak_force=max(saddle_peak_force,float(wrench[0]))
        if min(c.geom)>=0 and -c.dist>peak_self_pen:
            bnames=[sim.body(sim.geom_bodyid[g]).name for g in c.geom]
            if all(n.startswith("g1_b/") for n in bnames):
                peak_self_pen=-c.dist
                worst_self=dict(time_s=t,bodies=bnames)
        if min(c.geom)>=0 and -c.dist>middle_spool_pen:
            bodies=[sim.body(sim.geom_bodyid[g]).name for g in c.geom]
            if any(n in ("bandage_spool","payout_drum") for n in bodies) and any(n.startswith("g1_b/wuji_right/r_middle") for n in bodies):
                middle_spool_pen=-c.dist
        if args.contact_grasp and sim.geom("bandage_handle_prototype").id in c.geom and min(c.geom)>=0:
            for digit_index,digit in enumerate(("thumb","index_finger")):
                if any(sim.body(sim.geom_bodyid[g]).name.startswith(f"g1_b/wuji_left/l_{digit}_") for g in c.geom):
                    wrench=np.zeros(6)
                    mujoco.mj_contactForce(sim,data,ci,wrench)
                    digit_load[digit_index]+=max(0.,wrench[0])
                    digit_normals[digit_index]=c.frame[:3].copy()*(1 if c.geom[0]==sim.geom("bandage_handle_prototype").id else -1)
        if c.dist<=0:
            body_names=[sim.body(sim.geom_bodyid[g]).name for g in c.geom if g>=0]
            if args.verify_roles:
                if audited_pad in c.geom and (audited_skin in c.geom or any(n.startswith("g1_a/wuji_right/") for n in body_names)):
                    measured=np.zeros(6)
                    mujoco.mj_contactForce(sim,data,ci,measured)
                    if audited_skin in c.geom: pad_skin_load+=max(0.,measured[0])
                    else: right_pad_load+=max(0.,measured[0])
                support=any(n.startswith("g1_a/wuji_left/") for n in body_names) and "training_forearm_dynamic" in body_names
                dressing=any(n.startswith("g1_a/wuji_right/") for n in body_names) and ("dressing_pad" in body_names or not cloth_ids.isdisjoint(c.flex))
                if support or dressing:
                    wrench=np.zeros(6)
                    mujoco.mj_contactForce(sim,data,ci,wrench)
                    role_loads[int(dressing)]+=max(0.,wrench[0])
            on_bandage=not cloth_ids.isdisjoint(c.flex) or any(n.startswith("snap_") for n in body_names)
            if on_bandage and any(n.startswith(hand_prefixes) for n in body_names):
                hand_on_strip=True
            if on_bandage or any(n.startswith(("training_","bandage_spool","payout_drum","dressing_pad")) for n in body_names):
                hands.update(i for i,prefix in enumerate(hand_prefixes) if any(n.startswith(prefix) for n in body_names))
        if min(c.geom)>=0 and -c.dist>peak_pen:
            pair=[sim.body(sim.geom_bodyid[g]).name for g in c.geom]
            cross=any(n.startswith("g1_b/") for n in pair) and any(n.startswith(("g1_a/","training_")) for n in pair)
            roll=any(n in ("payout_drum","bandage_spool") for n in pair) and any(
                n.startswith(("training_","g1_")) and not n.startswith("g1_b/wuji_left/") for n in pair)
            if roll or cross:
                peak_pen,worst_pair=-c.dist,pair
        if cloth_ids.isdisjoint(c.flex) or not any(g>=0 and sim.body(sim.geom_bodyid[g]).name.startswith("g1_b/wuji_right/") for g in c.geom):
            continue
        point=tab[0]+segment*np.clip((c.pos-tab[0])@segment/max(segment@segment,1.e-12),0,1)
        if np.linalg.norm(c.pos-point)<.006:
            wrench=np.zeros(6)
            mujoco.mj_contactForce(sim,data,ci,wrench)
            normal+=max(0.,wrench[0])
    for i in hands:
        hand_frames[i]+=1
    prior_opposition=opposition
    opposition=any(a!=b and u@v<-.5 for k,(a,u) in enumerate(contact_axes) for b,v in contact_axes[k+1:])
    if receiving: receiving.observe(sim,data,dt,opposition and first_grasp_loss is None)
    if args.verify_roles:
        loaded=first_grasp_loss is None and abs(arc_increment)>1.e-8 and opposition and min(role_loads)>.1
        if args.follow_dressing: previous_dressing_load+=min(1.,dt/.02)*(role_loads[1]-previous_dressing_load)
        roles_streak=roles_streak+dt if loaded else 0.
        roles_longest=max(roles_longest,roles_streak)
        _,_,covers_wound=skin_in_pad(sim,data,role_wound)
        placed_streak=placed_streak+dt if loaded and right_pad_load>.1 and pad_skin_load>.01 and covers_wound else 0.
        placed_longest=max(placed_longest,placed_streak)
    if opposition and prior_opposition:
        arc_in_opposition+=arc_increment
    if args.contact_grasp and t>=.25 and motion_t<5.:
        arm=data.body("training_forearm_dynamic")
        tool_local=arm.xmat.reshape(3,3).T@(data.body("bandage_spool").xpos-data.geom("manikin_forearm").xpos)
        observed_angle=np.arctan2(tool_local@local_y,tool_local@local_x)
        if opposition and prior_opposition and last_observed_angle is not None:
            delta_angle=observed_angle-last_observed_angle
            delta_angle=np.arctan2(np.sin(delta_angle),np.cos(delta_angle))
            held_arc+=delta_angle
            sum_loaded_arc+=delta_angle
            longest_held_arc=max(longest_held_arc,abs(held_arc))
        else:
            held_arc=0.
        last_observed_angle=observed_angle
    if first_grasp_loss is None:
        preloss_peak_pen=peak_pen
        preloss_middle_pen=middle_spool_pen
    if brace_loaded and motion_t>=.25 and first_grasp_loss is None:
        brace_time+=dt
    if args.snap:
        socket=data.body("snap_socket")
        relative_head=socket.xmat.reshape(3,3).T@(data.geom("snap_head").xpos-socket.xpos)
        lateral=np.linalg.norm(relative_head[:2])
        height=relative_head[2]
        snap_peak_press=max(snap_peak_press,snap_press)
        snap_seated=lateral<.001 and -.001*args.snap_profile<height<.003*args.snap_profile
        if abs(turns)>.95:
            error=np.linalg.norm(relative_head-[0.,0.,.002*args.snap_profile])
            if snap_best is None or error<snap_best["error_m"]:
                snap_best=dict(time_s=t,error_m=error,lateral_mm=1000*lateral,height_mm=1000*height,press_n=snap_press)
            if lateral<.005 and height>.004*args.snap_profile: snap_ever_outside=True
            if snap_seated and snap_ever_outside and snap_press>.01 and engaged is None: engaged=t
    if observe_release and tail_released:
        if engaged is not None and (not args.snap or snap_seated) and not hand_on_strip and abs(abs(turns)-1)<=.05 and np.max(abs(radii-.048))<=.005:
            last_clean_hold+=dt
            longest_clean_hold=max(longest_clean_hold,last_clean_hold)
        else:
            last_clean_hold=0.
    if args.patch_stiffness and step%10==0 and .24<=t<=1.8:
        patch_log.append(dict(time_s=t,tracking_mm=1000*slip,force_n=np.linalg.norm(patch_wrenches,axis=1).tolist(),
                              previous_step_handle_normal_n=pad_load.copy().tolist()))
    peak_digit_load=np.maximum(peak_digit_load,digit_load)
    if min(digit_load)>.05 and digit_normals[0]@digit_normals[1]<-.5:
        opposed_s+=dt
        if not args.preload or motion_t>=.25:
            free_opposed_s+=dt
    if motion_t<5 and abs(turns)>.95:
        if gap_best is None or gap<gap_best["gap_mm"]:
            gap_best=dict(time_s=t,gap_mm=gap,force_n=normal)
            gap_best.update(edge_axial_mm=(1000*(tab-rows[0])@arm_axis).tolist(),
                            radial_error_mm=float(1000*np.max(abs(radii-.048))))
        if not args.snap and gap<=3 and normal>.01 and engaged is None:
            data.eq_active[clasp_ids]=1
            engaged=t
    if step%(10 if args.test_hold and args.force_feedback else 100)==0:
        samples.append(dict(time_s=t,turns=turns,gap_mm=gap,tab_normal_n=normal,
                            forearm_displacement_mm=1000*np.linalg.norm(data.geom("manikin_forearm").xpos-initial_center)))
        if args.force_feedback:
            body=data.body("bandage_spool")
            samples[-1].update(grasp_offset_mm=(1000*(body.xpos-commanded_spool)).tolist(),
                               orientation_error_deg=float(np.rad2deg(Rotation.from_matrix(orient@body.xmat.reshape(3,3).T).magnitude())),
                               digit_load_n=filtered_load.tolist())
report=dict(scope="Prescribed robot joints and spool grasp, dynamic forearm and uncut cloth; initial end fixtures released at 5 s",
            source=args.trajectory.name,initial_grasp_registration_error_mm=1000*registration_error,closest_wrapped_seam=gap_best,engaged_s=engaged,
            maximum_material_turns_before_release=max_turns, peak_rigid_penetration_mm=1000*peak_pen,worst_pair=worst_pair,
            nearest_material_overlap=nearest_material,hand_object_contact_s=dict(zip(hand_prefixes,hand_frames*dt)),
            free_hold_radial_error_mm=1000*free_hold_gap,free_hold_winding_error_turns=free_hold_error,
            spool_right_middle_penetration_mm=1000*middle_spool_pen,
            peak_b_self_penetration_mm=1000*peak_self_pen,worst_b_self_contact=worst_self,
            warnings=data.warning.number.tolist(),samples=samples)
report.update(numerical_failure_s=numerical_failure,completed_rollout=numerical_failure is None)
report["release_observation_s"]=release_observation_s
if release_observation_s==0.:
    report.update(free_hold_radial_error_mm=None,free_hold_winding_error_turns=None)
if args.contact_grasp:
    report.update(longest_unassisted_clasped_fit_s=longest_clean_hold)
    report.update(net_turns_during_opposed_handle_contact_before_slip=abs(arc_in_opposition)/(2*np.pi),
                  longest_continuous_opposed_arc_turns=longest_held_arc/(2*np.pi),net_opposed_arc_all_turns=abs(sum_loaded_arc)/(2*np.pi),
                  preloss_peak_rigid_penetration_mm=1000*preloss_peak_pen,preloss_middle_penetration_mm=1000*preloss_middle_pen,
                  tail_fixtures_released=tail_released)
    report.update(spool_turns_before_first_20mm_slip=carried_turns_peak,
                  material_turns_before_first_20mm_slip=material_turns_before_slip)
    report.update(scope="Prescribed robot joints, freely moving spool, dynamic forearm and uncut cloth",
                  max_spool_tracking_error_mm=1000*max_grasp_slip,first_20mm_tracking_error_s=first_grasp_loss,
                  opposed_handle_contact_s=opposed_s,peak_thumb_index_normal_n=peak_digit_load.tolist())
    report["static_gravity_wrench_screen"]=static_grasp
    if args.preload:
        report.update(stand_release_s=.25+transfer_duration,opposed_after_stand_release_s=free_opposed_s)
suffix="_guide" if args.guide_tab else ""
if args.verify_roles:
    suffix+="_woundroles"
    report["longest_loaded_support_dressing_and_carry_s"]=roles_longest
    report.update(initial_dressing_to_skin_gap_mm=initial_pad_to_skin_mm,longest_loaded_dressing_on_wound_during_carry_s=placed_longest)
if args.follow_dressing:
    suffix+="_followpad"
    report.update(dressing_contact_body=sim.body(touch_body).name,initial_dressing_surface_gap_mm=1000*initial_gap)
if receiving:
    suffix+="_receive_armclear_confirm"
    if args.receiving_onset: suffix+=f"_at{args.receiving_onset:g}"
    report.update(receiving_source=args.receiving_approach.name,receiving_pad_contact_s=receiving.pad_seconds,
                  longest_simultaneous_dual_grip_s=receiving.longest_dual_grip,receiving_transfer_ready=receiving.transfer_ready,
                  receiving_opposed_contact_s=receiving.opposed_seconds)
if args.opposite_handle and args.receiver_mass_g!=30:
    suffix+=f"_handle{args.receiver_mass_g:g}g"
if args.arm_anchor:
    suffix+="_armhold"
if args.follow_forearm:
    suffix+="_follow"
if args.protected_guide:
    suffix+="_clear"
    if args.gate_guide:
        suffix+="_phase"
        report["active_seam_guidance_s"]=guide_active_time
    if args.guard_step:
        suffix+="_guardstep"
        if args.clearance_watch:
            suffix+="_watch"
        report["reduced_guide_steps"]=guard_reduced_steps
if args.support_feedback:
    suffix+="_support"
    if args.settle_palm:
        suffix+="_settle"
if args.steer_roll:
    suffix+="_steer"
if args.contact_grasp:
    suffix+="_freegrasp"
    if args.opposite_handle: suffix+="_opposite"
if args.precut:
    report["scope"]=report["scope"].replace("uncut cloth","perforated cloth")
    suffix+="_precut"
if args.snap:
    suffix+="_snap"
    if args.contact_finish:
        suffix+="_seatpress"
        report.update(actual_cloth_fixture_release_s=real_release_s,distal_button_control_s=finish_pad_time)
    if args.grip_clock: suffix+="_paced"
    if args.backing_window: suffix+="_window"
    if args.snap_profile!=1: suffix+=f"_thin{args.snap_profile:g}"
    report.update(snap_closest_after_wrap=snap_best,snap_peak_right_hand_press_n=snap_peak_press,
                  ideal_seam_constraints_active=data.eq_active[clasp_ids].tolist(),snap_seated_at_end=bool(snap_seated))
if args.arm_load_compensation:
    suffix+="_armload"
    if args.forecast_grip:
        suffix+="_forecast"
        report["loaded_grip_forecasts"]=forecast_history
    if args.reaction_cap is not None: suffix+=f"_cap{args.reaction_cap:g}"
    report.update(arm_motor_count=len(arm_motors),arm_saturated_s=saturated_steps*dt)
    report["motor_saturation_s"]=dict(zip(motor_names,saturation_counts*dt))
    if args.dynamic_arms:
        suffix+="_dynamic"
        report.update(scope="Torque-driven arms, waist and spool-grasp fingers; prescribed remainder of robot poses; dynamic cloth and free spool",
                      peak_motor_tracking_error_rad=max_tracking)
if args.registered:
    suffix+="_registered"
if args.search_reference:
    suffix+="_refsearch"
    if args.patch_stiffness:
        suffix+=f"_patch{args.patch_stiffness:g}"
        if args.patch_damping: suffix+=f"_damp{args.patch_damping:g}"
        if args.restore_load:
            suffix+=f"_normal{args.restore_load:g}"
        if args.pad_reach_mm:
            suffix+=f"_reach{args.pad_reach_mm:g}"
            if args.switch_reach:
                suffix+="_switch"
                report["recovery_switches_first_1p5s"]=switch_events
        report.update(patch_feedback_trace=patch_log,patch_stiffness_n_m=args.patch_stiffness)
    if args.fit_loaded:
        suffix+="_loadedfit"
    if args.reference_record:
        suffix+="_transfer"+hashlib.sha256(args.reference_record.read_bytes()).hexdigest()[:8]
    report["reduced_grasp_search"]=search_result
if args.loaded_grip_n:
    suffix+=f"_grip{args.loaded_grip_n:g}N"
if args.band_prestrain:
    suffix+=f"_strain{args.band_prestrain:g}"
    report["longitudinal_rest_shortening"]=args.band_prestrain
if args.orbit_seconds!=4.:
    suffix+=f"_orbit{args.orbit_seconds:g}s"
    report["orbit_duration_s"]=args.orbit_seconds
if args.release_proof_seconds!=1.75:
    suffix+=f"_proof{args.release_proof_seconds:g}s"
    report["requested_release_observation_s"]=args.release_proof_seconds
if args.roll_trim_deg:
    suffix+=f"_rolltrim{args.roll_trim_deg:g}"
    report["palm_shaft_roll_trim_deg"]=args.roll_trim_deg
if args.reel_servo:
    suffix+=f"_reelservo{args.reel_servo:g}"
    report.update(reel_servo_gain=args.reel_servo,final_wrist_trim_mm=(1000*reel_trim).tolist())
if args.palm_follow:
    suffix+=f"_palm{args.palm_follow:g}"
if args.finger_stop_mm:
    suffix+=f"_stop{args.finger_stop_mm:g}"
    report.update(stop_radius_mm=args.finger_stop_mm,stop_axial_m=stop_z,stop_initial_hand_penetration_mm=stop_initial_pen,
                  stop_peak_hand_penetration_mm=stop_hand_pen,stop_peak_normal_n=stop_force)
if args.test_hold:
    suffix+="_holdonly"
    report.update(test="stationary grasp only",free_hold_radial_error_mm=None,free_hold_winding_error_turns=None)
if args.power_grasp:
    suffix+="_power"
if args.shouldered_handle:
    suffix+="_lipped"
if args.isolate_handle:
    suffix+="_unloaded"
if args.pickup_grip:
    suffix+="_pickup"
if args.regrip_deg:
    report["regrip_center_error_mm"]=regrip_error
    suffix+=f"_spin{args.regrip_deg:g}"
if args.transverse_grasp:
    suffix+=f"_transverse{args.transverse_grasp}"
if args.wrench_grip:
    suffix+="_wrench"
if args.preload:
    suffix+="_preload"
if args.force_feedback:
    suffix+="_loadservo"
    report["digit_peak_normal_n"]=dict(zip(digits,peak_load))
if args.seat_mm:
    suffix+=f"_seat{args.seat_mm:g}"
    report["seat_registration_error_mm"]=regrip_error
if args.shear_feedback:
    suffix+="_shear"
if args.gradual_transfer:
    suffix+="_ramp"
    report.update(support_wrench_at_unlock=support_wrench.tolist(),support_fully_removed_s=.25+transfer_duration)
if args.soft_contact:
    suffix+="_soft"
    report["handle_torsional_friction_m"]=float(sim.geom_friction[handle_id,1])
if args.balance_preload:
    suffix+="_balance"
    report.update(preload_balance_trace=balance_trace,stand_wrench_at_release=support_wrench.tolist())
if args.finger_saddle:
    suffix+="_saddle"
    if args.route_support:
        suffix+="_routed"
        report["support_routing"]=routing
    if args.support_arc!=250.: suffix+=f"_arc{args.support_arc:g}"
    if args.support_gap_mm!=3.: suffix+=f"_gap{args.support_gap_mm:g}"
    if args.upper_rail:
        suffix+="_upper"
    report.update(handle_variant=f"Two open {args.support_arc:g}-degree finger supports, initially seated",support_radius_mm=saddle_sizes,
                  support_initial_penetration_mm=saddle_initial_pen.tolist(),support_preloss_penetration_mm=saddle_preloss_pen.tolist(),support_worst=saddle_worst)
    if args.closed_loops:
        suffix+="_loops"
        report["handle_variant"]="Two closed prototype loops with the fingers initially inserted; no insertion path tested"
    report.update(support_intended_penetration_mm=saddle_penetration[0],support_other_penetration_mm=saddle_penetration[1],
                  support_peak_single_contact_n=saddle_peak_force)
if args.enclose:
    suffix+="_enclose"
if args.brace_handle:
    report["initial_right_index_support_error_mm"]=brace_error
    suffix+="_brace"
    if args.moving_brace:
        suffix+="_moving"
        report["loaded_support_before_grasp_loss_s"]=brace_time
if args.centered_yoke:
    suffix+="_yoke"
if args.fit_yoke_arm:
    report["refitted_yoke_center_error_mm"]=float(1000*np.linalg.norm(spool_pos-nominal_spool))
    suffix+="_refit"
if layout["base_yaw_deg"]:
    suffix+=f"_yaw{layout['base_yaw_deg']:g}"
if args.clasp_row!=85:
    suffix+=f"_row{args.clasp_row}"
suffix+="_elbowfix"
if "_self" in args.trajectory.stem:
    suffix+="_"+hashlib.sha256(args.trajectory.read_bytes()).hexdigest()[:10]
filename=f"dual_spool_integrated_cloth_replay{suffix}.json"
if len(filename)>245:
    label=hashlib.sha256(filename.encode()).hexdigest()[:12]
    report["full_configuration_label"]=filename
    filename=f"dual_spool_integrated_cloth_replay_refsearch_patch_run_{label}.json"
report["arguments"]={name:(str(value) if isinstance(value,Path) else value) for name,value in vars(args).items()}
(OUT/filename).write_text(json.dumps(report,indent=2)+"\n")
