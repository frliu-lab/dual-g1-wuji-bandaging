# G1 whole-body dynamics and two tactile Sharpa hands

[Full robot video](../../outputs/video_retarget/fullbody/robot_preview.mp4) · [Foot loads and torque](../../outputs/video_retarget/fullbody/WBC_support.mp4) · [Grip feedback](../../outputs/video_retarget/fullbody/WBC_feedback.mp4) · [Shearing and pressing](../../outputs/video_retarget/fullbody/WBC_close.mp4)

[Six full trials](../../outputs/video_retarget/fullbody/results.json) · [Two reduced-friction trials](../../outputs/video_retarget/fullbody/stress.json) · [Ankle meshes](../../outputs/video_retarget/fullbody/ankles.json) · [Causal checks](../../outputs/video_retarget/fullbody/response.json) · [Movie verification](../../outputs/video_retarget/fullbody/verification.json)

## Outcome

A floating-base G1 picks up a roll, secures a pressure-sensitive leader on a bare cylindrical forearm, winds a spiral through four exchanges, lifts spring scissors, cuts 11 columns of cloth, returns the tools and presses the tail with a thumb. Each 32 s trial runs continuously after an initial 120 ms of settling. No checkpoint is inserted at a handover or cut. The retained sheet keeps at least nine of eleven edge bonds during the final 3.796 s.

The controller uses the project's [JointWBC direct QP backend](../wuji_multiagent/direct_wbc_qp.py) through a [single-G1 formulation](wbc_balance.py). The earlier dual-G1 wrapper has different task dimensions and contacts. No separately supplied learned policy or checkpoint was identified or evaluated. This is an offline simulation with a model-based controller, reference motion and synthetic tactile feedback.

| Test | 0.5 ms | 0.25 ms |
|---|---:|---:|
| Nominal | Pass | Pass |
| Scissors load and terminal sheet pull | Pass | Pass |
| Lateral torso push | Pass | Pass |
| Reduced handle friction, 0.55 | Pass | Pass |
| Minimum foot load across conditions | 76.49 N | 75.68 N |
| Smallest individual pressure-center margin | 20.07 mm | 20.04 mm |
| Highest G1 torque fraction before limits | 68.85% | 69.27% |
| Shortest loaded overlap | 198 ms | 200 ms |

The 0.5 ms nominal trial winds 2.20 turns and advances 43.33 mm. Roll tension during winding is 0.19–1.21 N. The maximum loaded axial offset is 1.09 mm. Tool grip saturation is zero from first touch through touchdown in every active-feedback trial. With the tool supported, unloading at nominal friction produces 0.79, 0.67 and 0.79 ms of clipping on the three fingers. The smallest blade clearance to the forearm proxy over all trials is 12.875 mm or more. This geometric metric subtracts a 2 mm blade envelope and the 46 mm cylinder radius. It establishes no safe margin for a person.

Five additional runs provide controls. Leaving out the thumb sweep at either step produces zero end bonds and about 27 mm of terminal lift. With only the scissor feedback disabled and identical right arm and finger commands, the index saturates for 55.92 and 57.04 ms at reduced friction. With nominal friction it stays within the cone in both modes. The left hand remains closed-loop, so its reference can change slightly after the right hand touches the handle.

## Control and contact model

* The complete state contains 79 generalized velocities, six for the base, 29 for the G1 and 44 for both hands. Reference curves from the [finger experiment](SERVO.md) feed the controller. All joint positions and the floating pose evolve through torque-driven semi-implicit integration. The reference kinematics and collision replay use scratch poses. They never replace the integrated state.
* At 100 Hz the QP optimizes body accelerations, 29 bounded motor torques and admissible point forces at five locations on each sole. Predicted finger dynamics enter the reduced body equations. Between updates, inverse dynamics tracks the changing body reference using the last QP torque correction. Every policy tick is checked against the applied motor torques. The published time scale counts 3,201 updates including the trial endpoints plus 12 settling updates. The requested rate is simulation time.
* [WholeDrive](wbc_drive.py) incorporates roll, tool and fabric reactions. It uses the previous generalized contact load for inverse dynamics. The 500 Hz tactile controller continues to compute finger feedback while the arm servo is active. The forward solve uses the newly computed reactions and bounded motor outputs. There is no motor on the floating root. Model-based feedforward, ideal state observations and stiff local tracking explain the small reference errors.
* Both soles are assumed to remain in rigid, sticking contact with the ground. The forward system solves for all accelerations and the two reaction wrenches jointly. A loss of support or insufficient friction invalidates the trial. This formulation does not simulate a step, impact, compliant sole or recovery after contact loss. [Foot verification](wbc_audit.py) checks each wrench using inscribed 16-sided friction cones at the five support points, including yaw torque. Required friction stays below 0.282 for an assumed coefficient of 0.8. The sampled replay also reconstructs limiting point forces with a linear program. [Dynamics verification](wbc_verify.py) independently recomputes Newton–Euler residuals.
* The knee bend is 0.38 rad. Joint torque limits use the G1 XML and the [earlier finger assumptions](SERVO.md). [Stance and armature setup](wbc_model.py) documents reflected inertia estimates. Blending the shear-return clock at both boundaries removed an acceleration spike near 23.66 s that previously pushed a foot's pressure center to its edge.

## Perturbations and model limits

At video time 18.48 s a separate trial applies a 2 N lateral force at the torso for 120 ms without disturbance feedforward. Relative to the nominal trial at 0.5 ms, peak motor changes are 0.666 Nm in the legs, 0.469 Nm at the waist and 0.021 Nm in the arms. Peak pelvis displacement is 0.0132 mm. The tool perturbation adds 0.1 N downward for 160 ms, followed by a distributed 0.1 N outward pull on the released sheet for 160 ms. The retained cloth moves at most 0.826 mm. Tool and textile substeps remain at 24 kHz when halving the outer step.

The source ankle assembly has an existing pin/rod intersection at XML zero pose and at the chosen stance. The sampled pin depth is about 3 mm. The visual sole extends 0.409 mm below the sole-sphere plane. The support model uses the ten sole points. [Independent triangle checks](wbc_ankle.py) bound the remaining shin/foot surface gap above 2.59 mm throughout each logged 32 s trial. The imported overlap remains present. These results cannot certify mesh-perfect geometry. The collision checks cover designated robot pairs every dynamics step, tool/table proxies at 500 Hz and the separate ankle study.

The forearm is fixed. The custom scissor grip, lumped slider, geometric blade tests, cut spring links, adhesion and touch signals are simulation assumptions. There is no hardware or clinical validation. The rendered wrap uses the simulated cloth mesh. Only the eight-second winding interval is matched to the [reference excerpt](https://www.bilibili.com/video/BV1F94y1L7Mg/). The pickup, leader, cut and final press extend the task in simulation. The human source and local comparison are excluded from this archive.

## Reproduction

Use the model assets and compiled dependencies in [SERVO.md](SERVO.md). The separate ankle check uses libigl 2.6.3. Run from the directory containing `work` and `outputs`.

```powershell
python work/spiral/wbc_check.py --parallel --rerun
python work/spiral/wbc_stress.py --rerun
python work/spiral/wbc_evidence.py
python work/spiral/wbc_log.py
python work/spiral/wbc_movie.py --detail
python work/spiral/wbc_support.py
python work/spiral/wbc_close.py
python work/spiral/wbc_compare.py
```

With the local excerpt run `wbc_movie.py` without flags, then `verify_wbc.py` and `wbc_archive.py`. The combined movie uses frames 140–339 for the 200 human frames. The remaining 24 s show the robot from two angles.

* [Whole-body policy trace](../../outputs/video_retarget/fullbody/wbc_100Hz.npz) contains nominal and torso-push runs. The 29 motor entries are left leg, right leg, waist, right arm, left arm. The 35 acceleration entries start with the free root and continue in motor order. Predicted forces are normal, world x and world y at each foot point. Actual wrenches are world xyz force and moment about each ankle projected onto the ground. Position and velocity use MuJoCo order.
* [25 Hz replay](../../outputs/video_retarget/fullbody/replay.npz) extends the earlier replay with full poses, velocities, arm references, body torques and support wrenches. Add 5.6 s to the recorded task time for movie time.
* [Contact samples](../../outputs/video_retarget/fullbody/contacts.csv) and [high-rate friction records](../../outputs/video_retarget/fullbody/friction.npz) follow the [preceding schema](SERVO.md).

