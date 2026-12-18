# Grasping free spring scissors during a two-handed spiral wrap

[Robot video](../../outputs/video_retarget/dynamic/robot_preview.mp4) · [Release test](../../outputs/video_retarget/dynamic/Grasp_release.mp4) · [Cut and thumb close-up](../../outputs/video_retarget/dynamic/Scissors_close.mp4) · [Results](../../outputs/video_retarget/dynamic/results.json) · [500 Hz contact trace](../../outputs/video_retarget/dynamic/contacts.csv) · [25 Hz replay](../../outputs/video_retarget/dynamic/replay.npz)

A stationary G1 with two Sharpa Wave models completes the simulated task in 32 s. The initial roll and scissors rest separately on a flat table. Both hands start empty. The left hand starts the pressure-sensitive leader on the bare cylinder. Four transfers wind the self-adherent sheet. The right hand picks up the scissors, closes them, sets them down, then sweeps across the longer free edge. The final 3.80 s show the released wrap.

## What changed

The [previous experiment](MANUAL.md) inferred a tool pose from three positions. Here the only assigned scissors pose is the initial one. The simulation integrates gravity, inertia, three compliant fingertip contacts, tangential friction and worktop contact. The contact force uses both fingertip translations and angular velocities from hand forward kinematics. Each pad has a designated shallow concave seat on the custom handle. The tangential displacement state relaxes as the patch rolls and is limited by Coulomb friction. The blade angle follows a moving spring-loaded slider with inertia, damping, travel limits and an estimated cutting resistance. No weld, pose servo, grasp-state switch or load-bearing stand carries the scissors. Display and collision replay read the simulated pose.

The tool model assumes 38 g and a friction coefficient of 0.78. A fixed inertia approximation for the tool body and effective inertia for the slider omit internal inertial coupling. The arm and finger motions remain kinematic commands. The roll controller uses filtered synthetic pad forces. The scissors trajectory is an open-loop finger maneuver with contact dynamics. There is no tactile hardware, torque-level tracking, whole-body feedback or visual replanning here.

The shear path moves away from the forearm. The marked cut is two material rows farther along the sheet, adding 23 mm of nominal length. Each of eleven material columns must intersect the closing blades before the seam is complete. The thumb path follows the resulting flap. The cloth uses discrete springs, a pressure-sensitive leader, breakable layer contacts, reinforcement near the cut and a release backing on the supply side. The simulation approximates cutting by disconnecting links. It does not resolve fabric fracture or general blade-to-cloth reactions. Segmented finger contacts and simplified handle, blade and table proxies do not capture every mesh detail.

## Acceptance and controls

| Measured quantity | 0.5 ms | 0.25 ms |
|---|---:|---:|
| Shortest simultaneous roll grasp (ms) | 198 | 200 |
| Final turns at the sheet center | 2.201 | 2.201 |
| Longest continuous scissors carry without table support (s) | 6.622 | 6.622 |
| Minimum blade clearance to the cylinder (mm) | 12.884 | 12.884 |
| Largest in-plane fingertip offset from its seat (mm) | 1.335 | 1.335 |
| Attached edge samples with thumb sweep | 9/11 | 9/11 |
| Attached edge samples without thumb sweep | 0/11 | 0/11 |
| Maximum retained sheet displacement during the loaded release test (mm) | 0.803 | 0.830 |

The nominal cut lasts from elapsed 20.479 to 20.614 s. The three normal loads stay between 0.74 and 6.96 N during the unsupported carry. Friction reaches saturation intermittently on the index and middle fingers. The seat offset quantifies alignment, not total sliding distance. The reported clearance subtracts a 2 mm blade envelope and the cylinder radius from centerline distance. It covers the transport and cutting interval at the outer timestep and the remaining motion at 500 Hz. This study uses 10 mm as a simulation comparison threshold. It establishes no safe operating distance for a person.

The two disturbance runs add a downward 0.1 N load at the scissors center of mass for 160 ms during transport, then apply a distributed 0.1 N outward load to the terminal cloth row for 160 ms after release. The smallest clearance over all four full trials is 12.879 mm. Two additional runs omit the thumb motion. With the nominal step, the first terminal bond appears at 26.73 s after the thumb starts contacting the cloth at 26.448 s.

The isolated grip test uses the same free body with prescribed right-hand joint commands. An alternate inverse kinematics path opens the fingers in transit. At elapsed 18.75 s the pivot is 117.75 mm lower than in the reference and contact loads have fallen to zero. The test ends at the drop. Separate sensitivity checks change the mass to 42 g or the friction coefficient to 0.55. These isolated checks do not exercise the entire wrapping sequence.

## Reproduction on Windows

Use the [study assets](README.md) and compile the inherited libraries from the [prior experiment](MANUAL.md). The shared geometry and planning modules import those libraries. The current cloth and scissors solvers use the following two additional libraries. Run commands from the study root.

```powershell
zig cc -O3 -fno-math-errno -shared work/spiral/scissors.c -o work/spiral/scissors.dll
zig cc -O3 -fno-math-errno -shared work/spiral/longstrip.c -o work/spiral/longstrip.dll
python work/spiral/dynamic_check.py --parallel --rerun
python work/spiral/dynamic_movie.py --detail
python work/spiral/dynamic_close.py
python work/spiral/grip_demo.py
```

The fitted joint references are included. To refit them use `dynamic_path.py`, `press_arc.py` and `arc_adjust.py` in order. Each full trial starts from the initial scene, including the 120 ms settling interval. The outer step is halved for the second resolution. Cloth and tool substeps remain at 24 kHz and the grip controller at 500 Hz.

The local comparison uses frames 140–339 for the 200 frames from 01:15–01:23 of the [reference video](https://www.bilibili.com/video/BV1F94y1L7Mg/). The reference begins over existing layers. The other 24 s are simulation extensions. With the local source excerpt, run `dynamic_movie.py` without flags, then `verify_dynamic.py` and `dynamic_archive.py`. Only robot movies are redistributed. In the replay add 5.6 s to simulation time for elapsed video time. Rows 0–55 form the retained sheet after cutting. Tool data contain the pivot, rotation matrix in row-major order, opening in radians and a diagnostic grasp flag. The CSV reports elapsed time, three normal loads, three tangential load magnitudes, table reaction, opening, clearance and the cut counter.


