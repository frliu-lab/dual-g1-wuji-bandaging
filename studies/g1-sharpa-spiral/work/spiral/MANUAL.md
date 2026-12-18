# From a bare forearm to a released wrap

[Quarter-speed cut and thumb comparison](../../outputs/video_retarget/manual/Sharpa_close.mp4) | [Robot video](../../outputs/video_retarget/manual/robot_preview.mp4) · [Numerical checks](../../outputs/video_retarget/manual/results.json) · [25 Hz replay](../../outputs/video_retarget/manual/replay.npz) · [Video checks](../../outputs/video_retarget/manual/verification.json)

A stationary G1 with two Sharpa Wave models uses an upright roll and a pair of offset spring scissors lying on a flat worktop. The simulation starts without a grasp, adhesive bonds, a pre-wrapped layer or an attached tool. It runs for 32 s plus a 120 ms settling period. The forearm cylinder is stationary. There is no roll holder, cutting station or external press.

## What the video compares

The local comparison pairs 200 frames from 01:15–01:23 of the [reference](https://www.bilibili.com/video/BV1F94y1L7Mg/) with frames 140–339 of the simulation (zero based). Hand assignment and orbit phase are estimated as described in the [original study](README.md). The reference already has underlying layers. Table pickup, attaching the leader, the shear operation, replacing both objects and pressing the end are planned simulation extensions. The public archive contains only the robot render. Underneath views omit the worktop and parked scissors to expose the contact surface. Both sides of each cloth mesh are rendered.

## Results from this run

| Measure | 0.5 ms | 0.25 ms |
|---|---:|---:|
| Transfers | 4 | 4 |
| Shortest continuous shared grip (ms) | 198 | 200 |
| Maximum loaded axial deviation (mm) | 1.083 | 1.057 |
| Midline turns after release | 2.124 | 2.124 |
| Attached edge samples with thumb stroke | 9/11 | 9/11 |
| Attached edge samples without stroke | 0/11 | 0/11 |
| Maximum excursion under test load (mm) | 0.709 | 0.671 |

The baseline run lifts off at 1.618 s. All eleven leader samples are engaged at 4.26 s. Progressive separation occurs from 20.482 to 20.599 s. The right thumb makes contact at 26.594 s and the first recorded terminal bond appears at 26.63 s. The last 3.832 s show retention without hand contact. The matched no-press trial ends with the outer edge up to 5.33 mm above the arm surface. With the thumb stroke, all retained material stays within 1.59 mm of the model surface after release in the nominal unperturbed trial.

The smallest estimated gap between the blade proxy and the cylinder is only 1.71 mm. This is a narrow simulated clearance. There is no deployment or patient-safety validation.

## Model and limitations

* The arms and fingers follow fitted joint paths with contact-dependent fingertip corrections. The body stance, mount transform, object starting locations and work sequence are specified. This study does not test perception, whole-body balance, joint torque tracking or hardware. This is a synthetic forearm experiment only.
* A 25 g fixed-radius roll has gravity, inertia, direct compliant fingertip contact and distributed tabletop reactions. Its pose is integrated. The model uses less circumferential resistance during payout than transport. Six simulated pad loads are quantized and filtered. The 500 Hz grip controller checks that all three receiving pads have been loaded for at least 80 ms before allowing release. The axial metric is deviation from the target grip band on the roll. It does not measure all surface slip during unwinding.
* The leader is a short strip on the roll until sustained contact starts the textile solver. The 11-column sheet uses axial, shear, bending and damping terms with 24 kHz substeps, a pressure-sensitive leader, breakable self-adhesion, transverse end reinforcement and a release backing beyond the marked trim line. Finger contacts use sampled proxies. Additional samples resolve the left fingers against the loose supply flap once the cut is complete. The two cut parts remain in the calculation. Self-contact, friction and adhesion are approximations. No empirical material calibration is available.
* A custom spring pair is pinched between the thumb and opposing fingers. During the pickup interval, the three fingertip positions determine the tool frame and handle opening. At rest the tool pose is prescribed on the table. A separate quasi-static force balance includes inertial correction, spring resistance and a cutting load estimate. The assumed mass is 38 g and the assumed handle friction coefficient is 0.78. This test cannot predict a dropped tool. The blades progressively disconnect links where their sweep crosses the 11 material segments at the trim line. There is no fracture model, deformable tissue or feedback of blade forces into the hands.
* Enabled rigid contact pairs are checked at the roll timestep, with intended roll pad contacts treated separately. Scissors and worktop proxies are also checked at 500 Hz. The handle decorations, small feet and some connecting details are visual. Blade clearance uses a 2 mm radius around each center segment and the radius of the synthetic cylinder. These checks cannot certify continuous separation or safe human use.

## Experiment design

The nominal and halved roll steps are 0.5 and 0.25 ms. Both are also run with a 0.1 N outward load distributed over the terminal edge for 160 ms beginning at elapsed 30.25 s. Each run starts from the table. The report checks first contact, pickup, anchor persistence, simultaneous grip intervals, axial alignment, tension, winding on every material column, cutting, thumb contact, joint limits, contacts and retention. Retention uses the maximum excursion of every retained node relative to its position just after the last contact. The height above the cylinder includes the cloth itself.

Two matched controls omit the final thumb stroke. Their joint and sheet samples are checked for equality with the corresponding nominal runs up to elapsed 24.84 s. The comparison tests whether the cloth edge would have attached on its own. First thumb contact uses the first nonzero computed normal force. Loaded duration counts only samples above 10 mN.

## Reproduction on Windows

Use the [study assets](README.md). Run from the study root. Two inherited libraries are loaded by the planning code. Only the manual solver advances the cloth here. Use a separate process per concurrent trial because the C state is process-local.

```powershell
zig cc -O3 -fno-math-errno -shared work/spiral/websim.c -o work/spiral/websim.dll
zig cc -O3 -fno-math-errno -shared work/spiral/whole.c -o work/spiral/whole.dll
zig cc -O3 -fno-math-errno -shared work/spiral/manual.c -o work/spiral/manual.dll
python work/spiral/manual_check.py --rerun
python work/spiral/manual_movie.py --detail
python work/spiral/manual_close.py
```

The fitted paths are included. With the original local excerpt in the location specified in the study README, run `manual_movie.py` without flags and then `verify_manual.py` and `manual_archive.py`. Both 1080p videos are decoded and checked against rendered samples. All 200 comparison frames are also compared with the cropped reference. Replay time is relative to the start of the reference segment, so add 5.6 s for elapsed time. Each replay frame stores poses, force samples, active rows and both textile portions. Rows 0–53 stay on the arm. The supply side begins at row 54 after cutting.


