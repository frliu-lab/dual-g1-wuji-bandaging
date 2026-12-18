# Spiral wrap with simulated fingertip feedback

[Robot views](../../outputs/video_retarget/tactile/robot_preview.mp4) · [Force traces](../../outputs/video_retarget/tactile/forces.png) · [Nominal log](../../outputs/video_retarget/tactile/nominal.npz) · [Tests](../../outputs/video_retarget/tactile/checks.json)

The study uses the same eight-second excerpt and the same G1 and Wave assets described in [the initial retargeting study](README.md). The arms and fingers track a fitted motion with corrections from simulated pad forces. The dispenser moves under gravity, finger contact forces and tension. The video is rendered from one continuous nominal log. The source and comparison containing third-party footage stay local.

## What the result establishes

The nominal 54 g simulation routed the tape through 2.069 turns, advancing 47.5 mm along the arm. Four exchanges had all six pad loads above 0.8 N for at least 234 ms each. Web tension ranged from 0.103 to 0.730 N. The largest displacement of the roll centre from its retimed reference was 1.69 mm. The nominal and half-step roll centres differed by at most 0.005 mm at matching log times. Force readings are simulated and all parameters and acceptance limits are engineering assumptions. They have no clinical interpretation.

The hardware concept includes a custom 42 mm wide roll between two independently rotating grip sleeves, a friction brake at each end, and spherical soft pads of 9.5 mm radius centred on the simulated thumb, index and middle elastomers. No physical prototype or calibrated Sharpa sensor was used. This is a test of the reduced model with this dispenser. A bare roll or the unmodified Wave contact surfaces would need new validation.

## Dynamics and feedback

- The 58 upper limb joints follow an optimized command path. Joint corrections come from a fingertip Jacobian and are clamped to model limits. A 500 Hz controller uses filtered forces quantized to 0.025 N and the simulated axle direction and centre. The controller combines individual and common pressure error, with a receiver-load interlock of 80 ms. The nominal grasp is initialized at the first frame with a 250 ms settling interval. The original clip begins during wrapping.
- MuJoCo supplies forward kinematics and geometric contact checks. The custom integrator in `touch.py` evolves translation, axle orientation, two sleeve speeds and central roll speed. Contact uses unilateral normal spring-dampers, tangential bristles and a friction limit. Finger velocities use pad-centre motion. The pads and cylindrical sleeve sides approximate the deformable contact patch. MuJoCo mocap coordinates carry the computed object pose to collision checks and rendering only. Gravity, contact and the span force determine the next centre. There is no attachment between the hand and spindle.
- The span uses a unilateral spring of 185 N/m and a damper of 0.6 N s/m. The internal tangent model assumes nearly parallel cylinder axes. Independent friction clutches couple the roll to both sleeves. Each nominal clutch is rated at 0.25 N equivalent tangential force. The web has a constant roll radius and constant mass. The logged `paid` variable measures rim rotation distance. `unwound` corrects for the changing departure point. The renderer draws the deposited spiral from the measured winding and axial history.
- The arm is a rigid proxy. Laid turns are assumed to remain in place. No cloth wrinkling, tissue pressure, adhesive fixation or post-release retention is simulated. There is no full-body balance control, motor torque limit validation or real hand data. No picking up, fastening or final release is part of this excerpt.

## Tests and reproduction

Use the asset locations and dependencies in [README.md](README.md). From the study root, run the following in order.

1. `python work/spiral/bench.py --rerun` loads the archived pre-feedback command file `precise.npz`, simulates four test cases and two controls, then evaluates `checks.json`. The two integration steps are 0.5 ms and 0.25 ms. The additional cases use 46 g and 62 g with different friction and brake settings. The collision screen checks enabled upper-limb pairs at each integration step, allowing only the intended cap-to-own-sleeve contacts. The scope excludes lower-body contacts. Surface approach of the intended pair is evaluated by the separate compliant model. The contact force, tension and axial displacement extrema are evaluated at the simulation step. Intervals, joint and pose metrics use the 500 Hz logs.
2. `python work/spiral/forces.py` requires Matplotlib. The program plots the force history and estimates integrated tangential excursion in the moving sleeve frame during each uninterrupted contact above 0.8 N. It includes elastic deflection. The separate axial metric in the checks measures distance from the designated grip station at loads above 0.5 N.
3. `python work/spiral/show_touch.py --detail` renders only the simulated robot. The archived nominal log supports this step directly. For the source comparison, provide the original clip locally as in the earlier study, run `python work/spiral/show_touch.py` and then `python work/spiral/verify_touch.py`. Verification decodes both videos, checks synchronization against all 200 source frames, tests panel brightness variation and motion, and compares eight sampled frames to fresh renders.
4. `grip.py` and `release.py` retain experimental trajectory fitting routines. The archived `arc.npz` is an intermediate seed. The reported controller runs start with `precise.npz`. Repeating experimental optimization can produce a different trajectory and requires a new audit.

The force feedback ablation runs the same planned motion with pressure correction and interlock disabled. Its largest error was 22.01 mm near the end. Switching off all finger forces after 1 s in a separate control produced 47.42 mm centre error by 1.096 s and triggered the domain exit. These are single-run diagnostic comparisons. The video does not show the controls. The tests were set during development and are not an independent benchmark.

![Simulated force history](../../outputs/video_retarget/tactile/forces.png)

