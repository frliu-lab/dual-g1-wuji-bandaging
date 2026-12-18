# Direct grasp and release of a flexible wrap

[Robot views](../../outputs/video_retarget/cloth/robot_preview.mp4) · [Metrics](../../outputs/video_retarget/cloth/results.json) · [25 Hz replay](../../outputs/video_retarget/cloth/replay.npz) · [Verification](../../outputs/video_retarget/cloth/verification.json)

The first 200 frames use the timeline of the [source demonstration](https://www.bilibili.com/video/BV1F94y1L7Mg/) from 01:15 to 01:23. The roll schedule comes from manually identified phases and IK, with local timing corrections for transfers. Occluded fingers are estimated. The next 80 frames show a simulation-only release. Source footage stays local.

## Findings

The hands exchanged the roll four times. The shortest continuous six-pad overlap was 214 ms. The film adds 2.06 turns and about 42 mm of axial advance. All pads unload by 8.844 s. The retained web was observed for another 2.318 s with no applied pull. Halving the roll time step changed the roll centre trajectory by at most 0.414 mm.

In the [quarter-speed edge test](../../outputs/video_retarget/cloth/Sharpa_edge_load.mp4), the peak sampled displacement was 21.74 mm for the uniform self-adherent strip and 0.67 mm for the reinforced end. The half-step reinforced test reached 0.71 mm. The uniform textile also held without the disturbance. Turning off interlayer adhesion before applying the pull led to loss of retention. These were development tests used to tune the simulated end material and grip. They cannot predict the performance of a commercial product.

## Model and boundaries

* A fixed-stance G1 tracks prescribed joint references. Each Sharpa hand closes its thumb, index and middle fingers around the outside of a single plain roll, 118 mm wide. The roll has no grip handles or pose servo. The rigid transform copied into MuJoCo for contact queries and rendering comes from integrating the roll's forces and torques separately.
* Simulated pad loads are filtered, quantized at 0.025 N and fed to a 500 Hz squeeze controller. Transfer requires receiver load on three pads for 80 ms. The spherical pad proxies, 25 g roll with fixed effective radius 27 mm and directional friction limits (0.90 along the axis, 0.25/6 around the roll) are assumptions. The material must slide circumferentially to dispense. The reported axial deviation measures a loaded pad's error relative to its target axial station.
* The C solver integrates a damped spring sheet at 24 kHz, including gravity, warp and weft, shear, bending, arm friction and breakable layer contacts. The active peel row advances with roll rotation and exchanges force and torque with the roll. The renderer reads the node positions. The last 34.5 mm have higher transverse bending and twist stiffness and extra damping. The squeeze target increases by up to 18% during the last transfer away from the lower crossing. Elastic links to the previous turn are formed by proximity and broken by separation. This is a model of a self-adherent textile. There are no pinned nodes on the forearm.
* The excerpt begins with 42 intervals of material already wound. At 7.96 s an ideal cut removes the free span beyond row 94. Cutting hardware and disposal of the offcut are outside this experiment. A sliding stand supports the remaining roll after cutting. The retained cloth has 95 rows of 11 nodes. The support has no attachment to those nodes.
* Rigid collision counts cover enabled pairs involving upper limbs, excluding the six intended pad contacts with the roll. The fabric uses approximate node and sphere contact near the free span. Phalanges are kinematic obstacles. Discrete contacts cannot rule out local interpenetration between samples or mesh nodes. Interlayer contact is local to adjacent turns. The forearm is a rigid cylinder. Sensor values, attachment stiffness and material parameters have no hardware calibration. This is an offline robotics study with no clinical or hardware validation.

## Interpretation

`wrap3` is the filmed run. `checkA` halves the roll integration interval while retaining the same cloth substep and controller rates. `checkB` applies a total outward load of 0.10 N across the final edge from 9.40 to 9.56 s. `probeHalf` repeats this test at half step. `checkC` removes layer adhesion at 9 s before the same disturbance. `plainRest` and `plain` use uniform cloth with adhesion, respectively without and with the load. The control runs are retained even on failure.

Handovers count continuous intervals with all six normal loads above 0.8 N in 500 Hz logs. Motion after release is the largest Euclidean node displacement relative to the first unloaded 100 Hz sample. Radial height includes the thickness of all layers. Turns are measured from the settled textile along each column, excluding the initial wrap. The nominal acceptance flag covers the two unperturbed step sizes and their roll trajectory agreement. Separate flags report the additional experiments.

## Reproduction

Use the [assets and dependencies](README.md) from the initial study. From the study root on Windows run the following commands with a C compiler and the Python environment active.

```powershell
zig cc -O3 -fno-math-errno -shared work/spiral/websim.c -o work/spiral/websim.dll
python work/spiral/cloth_check.py --rerun
python work/spiral/cloth_movie.py --detail
python work/spiral/cloth_probe.py
```

The inputs are `curl.npz` and `withdraw.npz` under `outputs/video_retarget/cloth`. They store the fitted joint references, including the tucked left little finger, before tactile correction. The solver has process-local static state. Run concurrent tests in separate processes. With a local copy of the original excerpt, run `cloth_movie.py` without flags, then `verify_cloth.py` and `cloth_archive.py`. The public replay uses SI units, 25 fps, and NaN padding beyond each frame's last active row. Right precedes left in joint and force arrays. Full-rate solver files are regenerated locally.

