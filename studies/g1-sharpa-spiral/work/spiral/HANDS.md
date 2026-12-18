# Sharpa hand motion and contact audit

This branch revisits the hands in the [G1 full-body spiral study](WBC.md). The robot is simulated. Rigid contact, deformable cloth and visibility checks are reported separately. The earlier WBC metrics alone missed visible finger intersections. No patient, physical robot or clinical outcome is modeled.

## Interpreting the diagnostic

The robot-only film compares the previous and revised simulations at the same elapsed times, with a common camera following the task. The green contact caps represent model forces at three fingertips per hand. Yellow bars show the largest sampled intrusion of a cloth surface into the hand meshes in each movie frame. The grip rim follows the scissor barrel in the revised viewer. The earlier protruding decorative rim is retained in the left view. The scissor contact solver is unchanged.

## What changed

* The offline reference fitter optimizes finger spread, curl, approach and release with link clearance and temporal regularization. It couples the wrist to the thumb for pressing. A separate correction covers a third-transfer collision shorter than one 25 Hz movie frame.
* The left wrist rotates about the roll axis. A subsequent fit can use the finger joints to move the contact triangle farther from the departing web, subject to torso clearance.
* The simulated fingers remain torque-driven. Delayed, quantized fingertip signals modulate contact commands. The floating-base model uses the project's direct QP controller and the same assumed foot support as the WBC study. No external learned checkpoint was available.
* The cloth solver supports a second contact pass on the two triangles of each free-span cell. Each contact scatters force back to the barycentric nodes and to the hand. Its stiffness and the axial coefficient of friction are experimental. The winding peel line at the roll remains prescribed. Coarse cloth samples and grip overlap near this boundary remain a limitation.
* The mesh audit distinguishes finger-to-finger, finger-to-palm, joint hardware, tool, elbow, forearm and cloth. Elastic pad compression is reported separately. A 25 Hz sample cannot exclude all between-frame events. Rigid collision proxies are also checked at simulation rate.

## Measurement

Static time counts adjacent movie frames in which all 22 joints of a hand move below 1 degree per second. A steady loaded grasp can legitimately be static. The acceleration and range statistics help identify side effects. No human naturalness score is inferred.

For the cloth test, each visible triangle is sampled on a barycentric grid with 10 subdivisions per side. Signed distance is evaluated against each nearby visual mesh. Penetration estimates are sampled lower bounds on the worst depth. A millimetre threshold in the report describes severity only. Any detected penetration remains visible in the diagnostic. The hand assembly has overlapping surfaces at some mechanical pivots and they are reported explicitly.

The archive contains synthetic robot data only. Building and rerunning the simulation requires the local prerequisites, robot assets and intermediate references described in the earlier studies. Source video and external assets are excluded.

## Reproduction

Use the Python environment for the WBC study plus libigl 2.6.3 and embreex 4.4.0. The paths below are relative to the study root. The Windows build also uses the same C compiler as the baseline.

```powershell
zig cc -O3 -fno-math-errno -shared work/spiral/dexcloth.c -o work/spiral/dexcloth.dll
```

The archived reference arrays under `outputs/video_retarget/dex` skip the slow fit. To rebuild them from a local baseline simulation, run these commands in order. The QP uses the baseline's simulated state as a linearization point. The resulting reference offsets are applied before integrating the new trajectory.

```powershell
python work/spiral/dex_fit.py
python work/spiral/dex_shape.py
python work/spiral/dex_check.py contact9 --simulate
python work/spiral/dex_pivot.py 7
python work/spiral/dex_arc.py
python work/spiral/dex_lift.py
python work/spiral/dex_cup.py
```

The 25 Hz archive stores frame-aligned robot configurations, forces, scissor and roll states and the first 80 rows of the cloth grid. Only indices up to and including the current `rows` value are active. The full 500 Hz simulation logs stay local. The 25 Hz file supports scrutiny of the rendered poses. Full simulation is required to reproduce the substep gates.

## Recorded comparison

[32 second diagnostic](../../outputs/video_retarget/dex/review_preview.mp4) · [Paired report](../../outputs/video_retarget/dex/summary.json) · [25 Hz robot states](../../outputs/video_retarget/dex/robot_25Hz.npz) · [Screened trials](../../outputs/video_retarget/dex/sweep.json)

Both pick7 trials passed the original per-trial WBC criteria. Neither passed the stricter visual contact review. The baseline and revised runs use the same nominal 118 mm strip. The revised contact model uses a quadrature spring of 7.0 N/m and axial friction coefficient 1.17 in place of the baseline assumption of 0.90. The comparison includes motion, contact modeling and friction changes. It cannot isolate the effects of any one change.

| Metric | Earlier motion | Revised 0.50 ms | Revised 0.25 ms |
|---|---:|---:|---:|
| Longest near-static interval, right hand (s) | 5.600 | 1.720 | 1.720 |
| Longest near-static interval, left hand (s) | 7.640 | 4.360 | 4.360 |
| Peak finger/palm intersection (mm) | 4.580 | 0.768 | 0.768 |
| Peak joint hardware/palm overlap (mm) | 1.000 | 1.000 | 1.000 |
| Frames with any visual hand/cloth overlap | 331 | 127 | 128 |
| Frames with visual hand/cloth overlap above 1 mm | 289 | 96 | 96 |
| Maximum visual hand/cloth intrusion (mm) | 7.041 | 4.857 | 4.871 |
| Mean over 800 frame maxima (mm) | 1.183 | 0.336 | 0.337 |
| Minimum visual finger/tool gap (mm) | -2.326 | 0.279 | 0.277 |
| Minimum visual hand/elbow gap (mm) | -1.636 | 0.692 | 0.692 |

The paired WBC check, including timestep consistency, returned **True**. The two step sizes had at least 220 ms of overlapping loaded grip at each exchange and a maximum loaded axial deviation of 1.131 mm. The end retained at least 9 of 11 edge bonds for at least 3.796 s after release.

Peak web tension reached 1.499975 N at the smaller step against a 1.5 N limit. This leaves negligible margin. At 12.80 s the largest sampled intersection involves the left distal thumb and the emerging web. The compliant cap is assessed separately from that mesh. The closest cap/cloth overlap is 5.711 mm across the pair.

Intersections remain near the moving feed line during the four exchanges. Internal joint geometry also overlaps. The timing and contact figures do not establish human-like motion, safe forces or real-world readiness. The two step sizes differ by up to 0.095 mm in roll position and 0.039 mm at the scissor endpoints.

A separate grasp test exposed premature disturbance of the upright roll near 1.19 s, before steady pinch. The `pick` variants complete the left preshape earlier and preserve the original approach until the roll clears the table. The comparison uses the full episode, including this approach. The near-static measure decreases for both hands. Peak acceleration and smoothness do not improve uniformly, especially on the right hand.

The selected trial uses the archived reference offsets. To regenerate references from scratch use the fitting steps above, followed by `python work/spiral/dex_cup.py` and `python work/spiral/dex_pick.py`. The commands below run the paired simulations and audits from the existing local prerequisites.

```powershell
python work/spiral/dex_audit.py original
python work/spiral/dex_check.py pick7 --simulate --hands
python work/spiral/dex_check.py pick7Half --simulate --hands
python work/spiral/dex_review.py pick7
python work/spiral/dex_review.py pick7Half --measure
python work/spiral/dex_moviecheck.py
python work/spiral/dex_report.py pick7 pick7Half
```

