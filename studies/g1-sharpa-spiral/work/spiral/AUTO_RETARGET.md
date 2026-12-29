# From an eight-second hand demonstration to G1

The camera shows an operator winding a spiral around a forearm. The input starts at 75 seconds of BV1F94y1L7Mg and contains 200 frames at 25 Hz. The robot simulation lasts 32 seconds. Source frame k corresponds to simulation frame 140 + k. Only the 8-second winding interval has a human reference. The simulator supplies the bare-arm start, tools and final pressing sequence.

## What the camera determines

* [Detection and tracking](auto_landmarks.py) runs the MediaPipe hand landmarker on 32 rotations, crops and contrast variants of the same image. These are all views of the same pixels. The camera framing and operator entry sides are specific to this clip. Wrist position, image orientation, handedness, bone geometry and temporal continuity help reject the stationary patient's hand. Missing landmarks are explicitly masked. The output is wrist-relative, with model-estimated depth and scale.
* [Sharpa fitting](auto_sharpa.py) fits two separate 22-joint chains to palm-local bone directions, thumb opposition and tip targets after scaling individual links. Link lengths, joint limits and elastomer centres come from the hand geometry. A temporal solve constrains velocity and acceleration. The fit can be evaluated without loading any robot motion. Its target residual measures agreement with an estimated skeleton. No calibrated ground truth is available.
* [Motion conditioning](auto_plan.py) uses the prior bte1 contact schedule and the same clip clock. During unloaded reaches it tracks bounded differences from the Sharpa fit. Image-plane palm travel drives a damped arm IK correction with palm orientation regularization. A single uncalibrated view cannot recover absolute hand depth. The camera contributes no human torso, knee or leg measurements.
* [Clearance and smoothness](auto_guard.py) restrict the correction using forearm, reel, opposite-hand and finger geometry. A third-derivative penalty acts on the reference before simulation. A residual can be suppressed near uncertain reaches. During contact the prior and tactile controller determine the grip. A separate option tests small adjustments projected to preserve the three loaded pad positions.
* The single G1 uses the project's [JointWBC QP](wbc_balance.py), 29 body motors and 44 simulated finger axes. The 100 Hz body controller and the 500 Hz simulated tactile loop run inside each dynamics trial. The forearm is fixed. Cloth, roll, tools and contacts are reduced-order models. The posture reference and handover timings come from the existing task. No learned checkpoint or hardware is involved.

## Verification

[Trial launcher](auto_trials.py) runs independent 0.5 ms and 0.25 ms simulations from pickup. The 16 task checks, stance, continuity, measured contact overlap and the two motion traces are audited separately. The script never edits the bte1 cases. Camera proposals are screened on both solver rates before choosing a candidate for the expensive mesh checks.

[Quality checks](auto_quality.py) compute full-run hand jerk on a common 500 Hz grid and the fourth left-hand peak at each native integration rate. We use a 5% regression budget against the saved control for these jerk metrics. This is an engineering choice for this study. It has no clinical or hardware interpretation. The record also reports native onset force, 10 and 20 ms impulses, tension and loaded axial slip. The [paired gate](auto_accept.py) excludes unchanged replays by measuring actual motion in both hands and arms and checking the error to the unconstrained fit on all observed free samples. The checks compare measured states before rendering, with no smoothing of output states.

Triangle checks on the recorded states and the physics contacts have different scopes. The model permits deformation in simplified fingertip contact proxies. The render-mesh checks sample the actual simulated poses and cloth. Numerical tolerances, sampling and the model assumptions limit the conclusions.

## Local reproduction

Use the project's prepared Python environment, the matching G1 and Sharpa assets, cloth native library, bte1 raw traces and reference splines. Keep the original 1280 by 720 excerpt at outputs/video_retarget/forearm_spiral_75s_83s.mp4 and the licensed detector at work/spiral/hand.task. From work/spiral in a clean trial folder, run `python auto_pipeline.py avx41`. On an existing delivery use `python auto_pipeline.py avx41 --verify-only`. The individual stages below use avx41 for KEY and avx17 for MOTION.

```text
python -m unittest discover -p "test_auto*.py"
python auto_landmarks.py
python auto_plan.py --map MOTION KEY
python auto_trials.py KEY --jobs 2
python auto_quality.py KEY
python auto_trials.py KEY --audit --jobs 1
python auto_accept.py KEY
python auto_results.py KEY
python auto_movie.py KEY
python auto_movie.py KEY --verify-only
python auto_focus.py KEY
```

The public archive excludes reference footage, per-frame human landmarks, model assets and locally encoded comparison videos. Local playback identifies missing observations. Automated retargeting in this experiment means a video-conditioned adjustment to an existing physically controlled task. Contact planning for a new task remains open.
