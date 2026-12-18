# From bare forearm to a released spiral wrap

[Robot-only video](../../outputs/video_retarget/complete/robot_preview.mp4) · [Mechanical checks](../../outputs/video_retarget/complete/results.json) · [Replay](../../outputs/video_retarget/complete/replay.npz) · [Video checks](../../outputs/video_retarget/complete/verification.json)

A single G1 with two Sharpa Wave hands operates an assisted wrapping station in simulation. The left hand already holds the exposed roll at frame zero. The simulated forearm starts bare, with the free leader roughly 39 mm away. The simulation executes one continuous episode across all phases. Only the middle 8 seconds have corresponding frames from the [human demonstration](https://www.bilibili.com/video/BV1F94y1L7Mg/). That demonstration already has a base layer. The source and local comparison are excluded from this public archive.

| Time in video | Control and contact |
| --- | --- |
| 0–2 s | The left hand raises the roll. Roller pressure initiates a short pressure-sensitive leader, with breakable elastic contacts. Insufficient attachment aborts winding. |
| 2–10 s | Four handovers, each gated on sustained simulated receiver fingertip forces. Estimated human timing and optimized grip trajectories drive the arms and fingers. |
| 10–11.92 s | The right index presses the station switch while the left hand holds the roll. The guarded motorized press loads the final layer, checks the cut mark and sweeps across the strip. |
| 11.92–15.60 s | The press retracts. The receiving stand takes the supply roll. The hands withdraw. Both pieces remain in the simulation. |

## What passed

The centre column of the settled sheet makes 2.085 turns with 41.6 mm of axial advance. In the nominal run the six fingertip loads overlapped above 0.8 N for at least 200 ms at each transfer. The shortest overlap at the smaller roll step was 198 ms. The two roll trajectories differed by at most 0.154 mm. A separate 0.10 N radial edge pull lasting 160 ms caused less than 0.85 mm of peak displacement at either time step. Without leader adhesion the controller stopped before winding. With the right-hand key motion disabled, the cut did not fire and the controller inhibited release.

## Assumptions and limitations

* The fixed stance, known arm location, preset hand paths, contact proxies and directional friction assumptions from [the cloth study](CLOTH.md) still apply. The contact controller uses simulated loads. There is no closed-loop visual localization, balance controller, hardware calibration or clinical validation.
* The leader initially rides with the roll. The press-on transfer is a reduced model. The leader edge becomes dynamic after contact pressure is established. Local compression at the initial contact is approximated. The sheet uses 11 columns with a dynamically growing row count. The 53 rows on the arm include 583 nodes after cutting.
* The consumable has a pressure-sensitive start, self-adherent layers, a reinforced end and a release backing beyond its marked cut line. The end bonds can begin forming as the roll advances. A separate powered fixture consolidates the end and cuts it. The robot actuates the fixture through a spring key. The tool motion is parameterized and uses simulated state for registration. Cutting is modeled by progressively disconnecting spring links across the marked row. Blade penetration, cutting forces, tissue deformation and real guarding are outside the model.
* Rigid collision checks cover enabled upper-limb contacts each roll step and three fixture proxies at 500 Hz, with intended index contact and the oversized forearm guard excluded from fixture counts. Display supports have no collision model. Cloth contacts are discretized. These checks cannot certify continuous separation or safety. This study is restricted to a synthetic forearm.
* The simulation clock starts at −2 s relative to the human clip. The JSON report and video display elapsed time. The replay stores simulation time in seconds and uses SI units. After the cut, rows 0–52 and 53 through the active last row are separate surfaces. A single render mesh is split into two at the end of the 170 ms cutter sweep.

## Reproduce on Windows

Use the [study dependencies and assets](README.md). Run these commands from the study root. Both DLLs are required because the shared IK routines also import the previous solver. Only the new solver advances the sheet in these runs. The C solver uses process-local state, so run simultaneous experiments in separate Python processes.

```powershell
zig cc -O3 -fno-math-errno -shared work/spiral/websim.c -o work/spiral/websim.dll
zig cc -O3 -fno-math-errno -shared work/spiral/whole.c -o work/spiral/whole.dll
python work/spiral/complete_check.py --rerun
python work/spiral/complete_movie.py --detail
```

The archive includes the fitted start and switch joint paths in `intro.npz` and `press.npz`. Regenerate them with `bare_start.py` and `press_key.py` if desired. With the original local 200-frame excerpt available, run `complete_movie.py` without flags, then `verify_complete.py` and `complete_archive.py`. The verification decodes the local videos, checks frame count and brightness variation, compares all 200 source frames and re-renders selected simulation frames.

