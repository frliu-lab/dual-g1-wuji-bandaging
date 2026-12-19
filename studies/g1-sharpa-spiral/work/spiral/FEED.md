# Sharpa handoffs and cloth clearance

This folder contains research simulations of a single G1 with two Sharpa hands. It has no hardware certification. All distances and forces below come from the simulation. The subject is a cylindrical test fixture. This work has no clinical validation.

[中文复核与逐项结果](HANDOFF_CN.md)

**Earlier trials failed acceptance.** The subsequent [mesh4v1 study](NIP_CN.md) passed the paired simulation checks. The hand and roll contact checks apply to the same two independent runs. Results under different contact settings are reported separately. The earlier trials did not qualify for a synchronized movie.

## Test protocol

The two 32 s runs for each paired candidate start from rest at 0.50 ms and 0.25 ms. Both include the pickup, leading edge contact, winding, four regrips, scissors operation, pressing and release. Neither run restores a checkpoint. Simulation uses torque control, tactile estimates with delay and quantization, and the existing numerical whole-body controller. No learned WBC weights or hardware tactile samples were identified. The trajectories use the previously fitted reference. Only the eight seconds of winding have an aligned human source.

* `feed_pose.py` staggers preshaping and finger release. `seat_audit.py` fits the metacarpal posture while preserving loaded contacts. `feed_edge.py` and `feed_shape.py` prepare joint offsets. The corrections enter the controller upstream of dynamics.
* `feedcloth.c` integrates a mass-spring web with a moving peel boundary. It distributes the force of triangle samples to material nodes and returns the opposite force to the finger model. `feed_sim.py` apportions the target force among digits and reduces opposing grip during transfer. Contact stiffness, friction and the adhesive model are assumptions. No pressure or tension setting here is a treatment recommendation.
* `feed_validate.py` applies the same numerical gates used in the previous study. It tests visible hand geometry every 40 ms against the web with ten subdivisions per cell edge. `feed_exact.py` also checks the actual left thumb faces and independently checks all visual links on both hands against deployed web triangles at all 3,201 saved cloth states, using CGAL predicates. The tests do not interpolate collisions between stored cloth samples. Soft cap compression and the manufacturer's embedded root hinge are recorded separately.
* Paired numerical acceptance requires both individual tests and a maximum difference below 0.5 mm for each of the roll and scissors. Remaining visual intersections veto complete acceptance. A loaded contact that shifts more than the allowed 5 mm from the grip target at any integration step vetoes a run even if the 500 Hz log misses the event.
* `feed_record.py` measures how far deployed nodes in the first eight released rows enter the nominal 27 mm radius at 100 Hz. The roll is represented by a constant radius. A negative clearance between web and winding cannot be interpreted as a calibrated deformation of the roll. `feed_cylinder.py` also checks the faces across twelve rows at each of the 796 winding samples. It clips against both ends of the cylinder and checks the triangle interior and the clipped edges. A penetration above 0.01 mm vetoes acceptance even if all nodes are outside. The calculation is regression-tested against an independent polygon clipper. These trajectories must not be used as a clean reference for a real robot.

## What happens when the roll resists the sheet

The earlier configurations let the free sheet move into the volume of the roll during payout. The numerical improvement in cover3 is conditional on this approximation. A second group of trials uses unilateral normal contact on the finite cylinder. Each inner step returns the opposing impulse and its moment to the roll and represents the new material point on the outside at subdivision. The outer edge can still fold around a cap and leave a triangle across the solid cylinder. The independent surface test rejects these cases.

The [coupled screens](../../outputs/video_retarget/feed/screens.json) include shorter runs, aborted motion and changes to the pressure-sensitive terminal strip. Each log records whether it covers the entire timeline. The screening file grants no acceptance. Terminal bonds at the last state of a truncated run have no bearing on retention. No candidate may inherit a passing phase from another run. Stronger support on the entire width or an enforced departure tangent catches the cloth, interrupts the transfer, or drives the fingers into other surfaces.

`feed_sweep.py` extends the left middle finger during withdrawal using a local normal Jacobian computed on an earlier run. The correction targets a second contact at 10.596 s that was absent in the 500 Hz sample log. `feed_close.py` stages a separate bend in the little finger. Neither changes recorded states. The 80 ms loaded receiver interlock remains active. The transfer check halted one run in each curlfit variant, one in edgefit0, and the finer runs in flux2 and flux3. These do not qualify as paired trajectories. They have no full comparison record. The screen collection contains only logs actually written by the solver.

The following column pairs count intersecting left and right hand meshes separately. Both use 3,201 samples per run. Each trial starts from rest. All distances are in mm and projected tension is in N. Each terminal strip has 11 possible bonds.

| Trial | Step ms | Left thumb | Left / right | Tension range | Loaded axial offset | Roll tracking error | Cloth inside roll | Overlap ms | End bonds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [lip0](../../outputs/video_retarget/feed/lip0_record.json) | 0.50 | 52 | 52 / 8 | 0.034 to 0.829 | 25.00 | 4.30 | 4.51 | 224 | 9 |
| [lip0](../../outputs/video_retarget/feed/lip0_record.json) | 0.25 | 49 | 50 / 8 | 0.013 to 0.830 | 25.01 | 4.24 | 4.51 | 226 | 9 |
| [float2](../../outputs/video_retarget/feed/float2_record.json) | 0.50 | 53 | 53 / 8 | 0.040 to 0.829 | 4.14 | 5.87 | 4.51 | 224 | 9 |
| [float2](../../outputs/video_retarget/feed/float2_record.json) | 0.25 | 50 | 51 / 8 | 0.005 to 0.830 | 4.16 | 5.68 | 4.51 | 226 | 9 |
| [edgefit1](../../outputs/video_retarget/feed/edgefit1_record.json) | 0.50 | 0 | 0 / 15 | -0.079 to 0.833 | 4.14 | 5.73 | 4.70 | 228 | 9 |
| [edgefit1](../../outputs/video_retarget/feed/edgefit1_record.json) | 0.25 | 0 | 1 / 14 | -0.082 to 0.834 | 4.12 | 5.71 | 4.70 | 228 | 9 |
| [land2](../../outputs/video_retarget/feed/land2_record.json) | 0.50 | 11 | 11 / 13 | 0.024 to 0.831 | 4.14 | 3.49 | 4.64 | 228 | 9 |
| [land2](../../outputs/video_retarget/feed/land2_record.json) | 0.25 | 10 | 11 / 13 | -0.023 to 0.828 | 4.12 | 3.50 | 4.64 | 226 | 9 |
| [flux1](../../outputs/video_retarget/feed/flux1_record.json) | 0.50 | 11 | 11 / 13 | 0.024 to 0.830 | 4.14 | 3.42 | 4.64 | 228 | 9 |
| [flux1](../../outputs/video_retarget/feed/flux1_record.json) | 0.25 | 10 | 11 / 13 | -0.026 to 0.826 | 4.15 | 3.60 | 4.64 | 224 | 9 |

The land2 trial is used for the [detailed report](HANDOFF_CN.md). Both time grids finish the 32 seconds. At 0.25 ms the projected winding load becomes negative for one integration step. The follow-up flux1 run did not remove that excursion. Both trials exhibit visible crossings. The [full case comparison](../../outputs/video_retarget/feed/contact_comparison.json) is available for the baseline and all thirteen pairs.

A contact can last less than one 2 ms logging interval. In lip0 a second contact of the left middle pad at 10.596 s explains the 25 mm loaded axial offset on both grids. Extending that finger locally reduces the offset to about 4.15 mm in float2. The peak tracking error now occurs near 24.29 s after the reel returns to the table. The roll tracking gate still includes that interval. The land series changes the approach to the tabletop through a small common translation of the left pad targets. The trajectory used for evaluation is unchanged.

The edgefit series adds surface samples to both thumb metacarpals and increases normal compliance travel on the left thumb. An apparently better finger fit can have a nonpositive projected reel load, particularly near 12.4 s. A negative projection is a failed winding check. It is not a measurement of compressive force in a real bandage. Force thresholds and the motion of the peel line have not been validated on hardware.

The next geometric limitation is the 11.5 mm by 11.8 mm material grid near the edge of the 54 mm diameter roll. A node can move past a flat end cap while its neighboring facet passes through the roll. More radial stiffness at those nodes alone did not fix this. The simulation needs a conforming payout patch or a contact solver acting on the full edges and faces, with its reaction applied to the moving reel and fingers.

### Reading the final winding checks

In [land2](../../outputs/video_retarget/feed/land2_record.json), both runs wind more than 2.17 turns. The shortest shared grip lasts 228 and 226 ms. The cut leaves nine terminal bonds intact for about 3.79 seconds after release. At 0.25 ms there is one nonpositive load sample at 11.746 s, coincident with subdivision near the peel boundary. The 0.50 ms winding check passes. The 0.25 ms check fails. The sample is retained in the reported minimum.

The dense mesh check is decisive. [Coarse](../../outputs/video_retarget/feed/land2_detail.json) and [fine](../../outputs/video_retarget/feed/land2Half_detail.json) estimates use thirty subdivisions per edge at every CGAL-positive timestamp, including timestamps between presentation frames. The left distal thumb intrusions reach about 0.027 and 0.030 mm around 8.02 s. The right thumb metacarpal reaches 2.18 and 2.23 mm at 7.79 s. Depth estimates are lower bounds from sampled locations. Even a single exact crossing vetoes presentation.

A check limited to the centreline would miss the end-cap defect. Checking the sheet faces across the entire width reveals about 4.64 mm of intrusion at 8.17 s in the first released row near the outer edge. This remaining problem is substantially larger than the left thumb defect.

The `flux` runs test whether transporting the velocity of a newly released node through the cylindrical projection can address the brief force excursion. Mode 1 updates projected nodes. Mode 2 additionally differentiates the material coordinate as free length changes. The original signed load check is unchanged. The `curlfit` runs test an offline thumb rotation while preserving the fitted pad centre. A geometrically valid rotation alone does not establish a dynamically stable handoff.

## Comparison with the earlier payout approximation

The [cover3 pair](../../outputs/video_retarget/feed/cover3_record.json) completes the timeline and passes the numerical whole-body checks. It fails geometric acceptance. The hand and tool traces are archived for diagnosis. No synchronized demonstration has been released.

| Measurement | 0.50 ms | 0.25 ms |
| --- | ---: | ---: |
| Integration checks including settling | 64,241 | 128,481 |
| Left thumb crossings out of 3,201 saved web states | 0 | 0 |
| Left hand crossing samples, any link | 4 | 4 |
| Right hand crossing samples, any link | 22 | 21 |
| Projection of the web load, peak N | 0.801 | 0.801 |
| Norm of the web load, peak N | 0.963 | 0.965 |
| Shortest sustained overlap across four transfers, ms | 250 | 250 |
| Peak loaded axial offset, mm | 2.991 | 2.978 |
| Minimum completed turns across width | 2.183 | 2.183 |
| Minimum terminal bonds out of eleven after pressing | 9 | 9 |
| Time under observation after release, s | 3.80 | 3.80 |
| Worst hand intrusion on the 25 Hz depth grid, mm | 0.487 | 0.503 |
| Worst sheet intrusion into nominal roll, mm | 10.941 | 11.086 |

The hand grid has seven positive frames at each rate. The exact triangle test catches brief events between those frames. The left middle and little fingers still touch the wrong side of the material during release. The right thumb clips the moving sheet around 12.1 s, and the right little finger crosses the terminal flap around 26.2 s. A small mesh overlap remains between the left thumb metacarpal and palm. A nominally clear roll-to-finger check alone misses the web passing through the reel.

A second [pressure-sensitive trial](../../outputs/video_retarget/feed/press2_record.json) reduces visible crossings at 25 Hz to four frames at both rates. It fails the integration-rate recontact check at 0.25 ms with a 23.56 mm axial offset. The sampled 500 Hz value is only 3.09 mm. This is a position error during a renewed contact and does not establish that the material slid that distance.

## Earlier trials

| Measurement | Earlier pick7 | smooth | align3 |
| --- | ---: | ---: | ---: |
| Peak projected tension at 0.50 ms (N) | 1.338 | 1.013 | 0.797 |
| Peak projected tension at 0.25 ms (N) | 1.500 rounded | 1.012 | 0.796 |
| Samples with a left thumb mesh crossing at 0.50 ms | 245 | 0 | 0 |
| Samples with a left thumb mesh crossing at 0.25 ms | 244 | 0 | 0 |
| Winding exchanges | 4 | 4 | 4 |
| Shortest simultaneous grip (ms) | 220 | 230 | 242 |

The baseline thumb counts were recomputed from its archived full solver states. The tension is the signed tangential projection of the resultant web load at the reel in the winding window, evaluated every integration step. The peak resultant norm is also stored. Neither value is an estimate of pressure on skin. A loaded axial deviation measures how far a loaded contact lies from its planned axial position. It does not count the intended circumferential rolling as slip.

The `smooth` branch preserves the nominal departure tangent. It reduces the total nearly still time on the right and left hands to 0.84 and 2.00 seconds. The loose edge still crosses the returning hand and the web intersects loaded fingers during winding. The [paired record](../../outputs/video_retarget/feed/smooth_record.json) includes all measured failures.

The `align3` branch changes the peel angle by up to 33 degrees, adds a fitted wrist and tripod correction, and biases normal force when the receiving hand closes. Axial friction is assumed to be 1.34 in this configuration versus 1.17 in the baseline. The change in peak tension therefore reflects both controller and contact model changes. The [paired record](../../outputs/video_retarget/feed/align3_record.json) reports the same tests. A large late crossing at the right little finger makes this branch unsuitable for presentation.

The exploratory pressure and mandrel-contact settings in the code are switchable. Both of these comparative runs use the original roll contact approximation before the cut. Several settings with a radial reaction produced nonpositive projected tension or excessive force in screening. No run is certified for complete wrap or hardware use. A full synchronization video has been withheld.

## How to interpret the measurements

The [cross-case comparison](../../outputs/video_retarget/feed/contact_comparison.json) counts the union of both hands' intersecting samples once per 10 ms timestamp. The baseline and cover3 have 522 versus 26 at 0.50 ms and 520 versus 25 at 0.25 ms. The peak change in a tripod's normal force over one 2 ms sample falls from 1.64 to 0.91 N on the coarser grid. Neither measure establishes human likeness. The same comparison shows that the worst sheet intrusion into the roll increases from 6.21 to 10.94 mm at 0.50 ms. This is why the reductions in hand collisions and peak tension do not justify showing a finished wrap.

The local comparison renderer can be invoked with `wbc_movie.py --feed CASE` only after both runs pass. `feed_release.py` checks the two solver log hashes against the separate body, surface, and mesh reports before the renderer accesses a human frame. The human winding segment has 200 frames. The remaining 600 frames would contain robot views only. Human footage is excluded from this repository.

## Why this is still a research result

The fitting and contact parameters were tuned on this one motion. The paired test evaluates discretization sensitivity on the same task. It does not measure generalization. A nearly still interval counts frames with all 22 joints of one hand below one degree per second. This statistic cannot establish whether the gesture looks human. Inspect joint speed and acceleration as well as static duration. In particular, some withdrawals are faster and the left hand has higher RMS acceleration after refitting.

The fitting stages use nominal grip poses, geometric offsets and corrections fitted to earlier simulations. The reel is driven by the hand and cloth forces. The moving peel point remains a boundary assumption. The material has no calibrated compressibility, tearing or viscoelastic identification. The task is a single fitted spiral with one roll and tool configuration.


## Reproduction

Use the existing local project layout and environment described in [the previous hand study](HANDS.md), including the robot meshes, solver modules, fitted reference and tool assets. Build the Windows cloth kernel in the study directory with the supplied source and a local C compiler. The example assumes Zig on PATH. Execute the commands from the project root.

```powershell
zig cc -O3 -fno-math-errno -shared work/spiral/feedcloth.c -o work/spiral/cloth_feed.dll
python work/spiral/test_feed_cylinder.py
python work/spiral/feed_pair.py land2 --rerun
```

The reference arrays under `outputs/video_retarget/feed` contain 801 controller knots. The supplied arrays can be used directly. Optional fit stages include `feed_shape.py --rebuild`, `feed_final.py`, `feed_close.py`, `feed_sweep.py` and `feed_thumb.py`. The thumb fitting script uses a previous local land2 trace. Candidates are listed in `feed_cases.json`. The paired runner writes a new local `summary.json` and `robot_25Hz.npz` for the selected case, plus a case-specific paired record and robot trace. The comparison record checks SHA-256 against both full logs. The archive contains compact numerical traces and diagnostic records. The full solver logs, local compiler, shared libraries, human footage and model assets are excluded.

Use `python work/spiral/feed_trials.py --rerun lane2` for a coupled screening example. The exploratory runs are intentionally kept apart from full acceptance. `feed_trials.py` without arguments expects all local screening logs listed in `feed_trials.json`.

The fast scripts `feed_replay.py`, `feed_quick.py` and `feed_press.py` are for screening on frozen robot states. They cannot certify closed-loop performance.

