# Two torque-controlled Sharpa hands on one G1

[32 s robot film](../../outputs/video_retarget/servo/robot_preview.mp4) · [Feedback experiment](../../outputs/video_retarget/servo/Grip_feedback.mp4) · [Cut and thumb close-up](../../outputs/video_retarget/servo/Servo_close.mp4)

[Full trials](../../outputs/video_retarget/servo/results.json) · [Low-friction trials](../../outputs/video_retarget/servo/stress.json) · [Response test](../../outputs/video_retarget/servo/response.json) · [Frame checks](../../outputs/video_retarget/servo/verification.json)

A simulated G1 takes the roll from the table and starts a self-adherent sheet on a bare cylindrical forearm. Four handovers form a spiral. The right hand lifts a pair of spring scissors with three fingertips, closes the blades, returns them to the table and releases them. After the left hand sets the supply roll down, a thumb presses the cut edge onto the prior layer. This is one continuous trial from rest after a 120 ms settling interval.

## What is controlled

* The arms follow reference trajectories. Each finger joint starts at its initial angle and is subsequently integrated from torque and velocity. The hand state drives contacts and rendering. There are 22 joints per hand. No joint hit its hard stop in the accepted runs.
* [Finger integration](finger_dynamics.py) restores armature, damping and friction loss from the Sharpa XML defaults. The finger block of the MuJoCo mass matrix includes joint coupling. The equation includes prescribed arm accelerations, bias, smooth joint friction and reactions from the roll, cloth and scissors. The drive uses inverse dynamics feedforward, proportional and derivative tracking, partial friction compensation and bounded motor torque. Targets are used for control and never copied to the integrated finger state after initialization.
* [Scissor contact](touchshear.c) integrates a free tool body and spring slider under gravity, table support, fingertip reactions and an estimated 0.45 N cutting resistance. Shallow seats on the handles locate the three contact patches. There is no weld or tool pose command. Reaction forces and moments are sent back to the finger joints. [Cloth contact](touchcloth.c) likewise returns reactions to the hands.
* The feedback loop uses filtered simulated wrench projections, sampled and held at 500 Hz with 0.0005 Nm quantization. Normal and shear magnitude readings use 0.01 N increments for the scissors. The controller compensates external load and adjusts pressure distribution using the previous measurements. It retains a nominal friction estimate of 0.78 in all trials. The roll has a separate squeeze controller. A receiver must be loaded for 80 ms before the donor can release during winding.
* [Reference optimization](seat_opt.py) retimes two fast moves and regularizes joint acceleration and jerk while keeping pad targets. Its inexpensive kinematic checks apply only during offline fitting. [Full trials](servo_sim.py) use the integrated states. A dwell and a slow approach to zero pressure unload the fingers after the table supports the scissors.

## Measurements

The friction demand is the norm of the unconstrained tangential trial force divided by the Coulomb limit at the same 24 kHz contact substep. The ratio is defined for a positive normal force. The saturation count includes every substep that clips the trial, even at zero normal force. Loaded results span the first contact through elapsed 23.87 s, including pickup, the entire unsupported flight, closing and touchdown. The later unloading is scored separately. Both the maximum clipped substep normal and the largest outer-step mean normal containing a clip must stay below 0.1 N during release.

| Scissors contact | Friction coefficient | Peak demand | Index saturation during grasp |
|---|---:|---:|---:|
| Previous kinematic trajectory | 0.78 | Unlogged before limiting | 116.46 ms during flight |
| Revised trajectory and torque drive, scissors feedback off | 0.78 | 75.63% | 0 ms |
| Revised trajectory and torque drive, scissors feedback on | 0.78 | 51.78% | 0 ms |
| Same comparison with feedback off | 0.55 | 100.11% | 55.92 ms |
| Same comparison with feedback on | 0.55 | 73.44% | 0 ms |

The table uses a 0.5 ms outer step. The [earlier trial](../../outputs/video_retarget/dynamic/results.json) also saturated the middle finger for 134.58 ms. Retiming, drive dynamics and touch all changed since that trial. The paired controls isolate the effect of switching off only the scissors feedback. The complete right-hand reference is identical in each pair. Left-hand roll feedback stays active and can adjust its targets slightly after blade contact. Short saturation events in these controls do not by themselves imply a dropped tool.

At nominal friction, releasing the already supported tool gives 0.79, 0.67 and 0.79 ms of friction limiting on the thumb, index and middle fingers respectively. At the clipped substeps the largest normal force is 0.050 N or less. These small unloading events are included in the logs. The largest requested motor torque across both hands is 68.4% of its assumed joint-specific cap, measured before the actuator limiter.

The nominal trial winds 2.20 turns at the middle of the strip, advances 43.3 mm and maintains at least 198 ms of dual support per exchange. The largest loaded axial offset on the roll is 1.09 mm. All 11 columns separate during closure. The smallest nominal blade gap to the cylinder envelope is 12.88 mm. The end retains at least 9 of 11 bonds during 3.796 s after release. Omitting the thumb sweep leaves zero end bonds and a maximum final tail height of 27.1 mm above the cylinder.

The 0.5 and 0.25 ms outer steps are each tested at nominal settings, with disturbances, and with reduced scissors friction. Tool and cloth substeps stay at 24 kHz. The disturbance pair applies 0.1 N downward at the tool for 160 ms, then 0.1 N outward on the released edge for 160 ms. The largest observed retained-sheet motion under these perturbations is 0.834 mm or less. In the paired load test the first changed motor command follows the measured reaction by one 2 ms sensor period. Reference commands remain identical.

## Scope and limits

The base is stationary and arm motion prescribed. Torque capacities, gains, sensor model, contact stiffness, 38 g scissors mass, pressure-sensitive leader and layer adhesion are simulation assumptions. The fingers use simplified contacts and the tool uses lumped inertia. The elastic cloth disconnects links at the blade crossing. The simulation does not model material fracture or fully coupled blade reactions. Geometry tests use enabled rigid proxies at the outer step, plus a 500 Hz tool and table audit. The blade metric uses the cylinder and a 2 mm blade envelope. It supports comparisons within this model only. No hardware, human safety or clinical validation was performed.

The local comparison uses the 200 source frames from 01:15–01:23 of the [demonstration](https://www.bilibili.com/video/BV1F94y1L7Mg/) at movie frames 140–339. The human starts over existing layers. The robot starts bare. The remaining 24 seconds extend the task in simulation. The source and composite stay local.

## Reproduction on Windows

Start at the study root. Follow [model setup](README.md) and the build instructions for the inherited libraries in [DYNAMIC.md](DYNAMIC.md) and its dependencies. The fitted `seat_best.npz` is included. To refit, run `python work/spiral/seat_opt.py` before the trials.

```powershell
zig cc -O3 -fno-math-errno -shared work/spiral/touchshear.c -o work/spiral/touchshear.dll
zig cc -O3 -fno-math-errno -shared work/spiral/touchcloth.c -o work/spiral/touchcloth.dll
python work/spiral/servo_check.py --parallel --rerun
python work/spiral/servo_stress.py --rerun
python work/spiral/servo_evidence.py
python work/spiral/servo_movie.py --detail
python work/spiral/servo_close.py
python work/spiral/servo_compare.py
```

With a local copy of the matching excerpt, run `servo_movie.py` without flags, then `verify_servo.py` and `servo_archive.py`. The checks decode both 1080p films, compare all 200 human frames to their corresponding source frames, test luma variation and compare sampled robot frames with new renders.

* [Replay](../../outputs/video_retarget/servo/replay.npz) provides 800 frames at 25 Hz. Add 5.6 s to `t` for elapsed movie time. Each 29-column half of `q` has seven arm angles then 22 actual finger angles, right hand first. The seven rows of `finger_trace` give finger targets, updated velocities, motor torques, net contact torques, feedback torques, filtered tool load projections and accelerations. The contact log has three normals, three shear magnitudes and three correction factors.
* [Sampled contacts](../../outputs/video_retarget/servo/contacts.csv) gives a 500 Hz view. It can miss short saturation events.
* [Every outer step around pickup and return](../../outputs/video_retarget/servo/friction.npz) stores nine trials. Columns are elapsed seconds, three mean normal forces in N, three maximum raw ratios, three clipped durations in ms, three maximum instantaneous normal forces at clipping in N and table support in N. Triples use thumb, index, middle order. Time and forces are stored as float32 for replay. Gate values use full precision.

