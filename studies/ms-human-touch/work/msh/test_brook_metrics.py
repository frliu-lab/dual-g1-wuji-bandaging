"""Brook target selection and geometric, tactile and replay invariants."""

import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

if __package__:
    from . import brook_clearance
    from . import brook_metrics as bm
    from .test_glade_metrics import fixture as glade_fixture
else:
    import brook_clearance
    import brook_metrics as bm
    from test_glade_metrics import fixture as glade_fixture


def pair(hz):
    z = glade_fixture(hz)
    z["ctrl"][:, 161] = 0.3 + 0.004 * (-1.0) ** np.arange(len(z["t"]))
    ref = bm.metrics(z, hz)
    z["q"][-1, -7:-5] = bm.CENTER[:2] + [0.002, 0.003]
    z["slip_speed"] *= 0.9
    if hz == 2000:
        z["v"][:, 62:84] *= 0.93
    else:
        z["ctrl"] *= 0.94
    return ref, bm.metrics(z, hz)


class BrookTest(unittest.TestCase):
    def test_exact_clock_goals(self):
        for h in bm.RATES:
            before, after = pair(h)
            goals = [
                "roll_horizontal_max_offset_mm",
                "sum_digit_slip_mm",
                "jerk_left_rms" if h == 2000 else "excitation_hf_rms",
            ]
            self.assertEqual(
                bm.failures(before, before), ["whole_" + key for key in goals]
            )
            self.assertEqual(bm.failures(after, before), [])
            for k in goals:
                for value in (before["whole"][k], np.nan, np.inf, -1.0):
                    bad = deepcopy(after)
                    bad["whole"][k] = value
                    self.assertEqual(bm.failures(bad, before), ["whole_" + k])
            json.dumps(after, allow_nan=False)

    def test_prior_improvements_are_diagnostic(self):
        for h in bm.RATES:
            before, after = pair(h)
            self.assertNotIn("strict_decrease_vs_glade", bm.LIMITS)
            diagnostics = (
                "jerk_both_rms",
                "small_reversals_count",
                "excitation_highpass_50Hz_abs_p95",
                "max_digit_slip_mm",
                "excitation_hf_rms" if h == 2000 else "jerk_left_rms",
            )
            for key in diagnostics:
                after["whole"][key] = before["whole"][key] * 1.001
            self.assertEqual(bm.failures(after, before), [])
            self.assertEqual(after.keys(), before.keys())
            self.assertEqual(after["whole"].keys(), before["whole"].keys())
            after["unloading"]["hz"] = 6000 - h
            self.assertEqual(bm.failures(after, before), ["clock"])

    def test_fine_actual_channel_rms(self):
        before, after = pair(4000)
        self.assertAlmostEqual(
            after["whole"]["excitation_hf_rms"] / before["whole"]["excitation_hf_rms"],
            0.94,
        )
        self.assertEqual(
            after["whole"]["jerk_left_rms"], before["whole"]["jerk_left_rms"]
        )
        before, after = pair(2000)
        self.assertAlmostEqual(
            after["whole"]["jerk_left_rms"] / before["whole"]["jerk_left_rms"], 0.93
        )
        self.assertEqual(
            after["whole"]["excitation_hf_rms"], before["whole"]["excitation_hf_rms"]
        )

    def test_replay_total_and_single_digit_are_independent(self):
        source = {"whole_trace_surface_slip_mm": np.full((2, 6), 1.0)}
        same = deepcopy(source)
        same["whole_trace_surface_slip_mm"][:, 5] = 0.0
        self.assertEqual(bm.cold_failures(same, source), ["cold_sum_digit_slip_mm"])
        same["whole_trace_surface_slip_mm"][:, :5] = 0.3
        same["whole_trace_surface_slip_mm"][1, 4] = 5.0
        self.assertEqual(bm.cold_failures(same, source), [])
        same["whole_trace_surface_slip_mm"][1, 4] = 5.001
        self.assertEqual(bm.cold_failures(same, source), ["cold_max_digit_slip_mm"])
        for bad in (np.nan, -1.0, np.inf):
            same["whole_trace_surface_slip_mm"][1, 4] = bad
            with self.assertRaisesRegex(ValueError, "replayed slip"):
                bm.cold_failures(same, source)

    def test_release_and_slip_limits_preserved(self):
        for h in bm.RATES:
            before, after = pair(h)
            for key in bm.RING_FIELDS:
                bad = deepcopy(after)
                bad["ring"][key] = 0.11
                self.assertEqual(bm.failures(bad, before), ["ring_" + key])
            after["whole"]["max_digit_slip_mm"] = 5.001
            self.assertEqual(bm.failures(after, before), ["whole_max_digit_slip_mm"])
            after["whole"]["max_digit_slip_mm"] = 5.0
            after["unloading"]["recontacts"] = 1
            self.assertEqual(bm.failures(after, before), ["unloading_recontacts"])


class AlignedTest(unittest.TestCase):
    def setUp(self):
        self.shift = {2: 1.45, 3: 1.25, 4: -1.05, 5: -2.75}
        slip = np.full((2, 6), 0.42).tolist()
        self.trial = {
            "hz": 2000,
            "audit": {"steps": 10, "whole_trace_surface_slip_mm": slip},
            "events": {"trace_sha256": "sample"},
        }
        shared = {"hz": 2000, "steps": 10, "trace_sha256": "sample"}
        replay = dict(
            shared,
            resets=0,
            direct_hand_or_roll_torque=False,
            max_abs_qpos_error=0.0,
            max_abs_qvel_error=0.0,
            max_abs_activation_error=0.0,
        )
        shared["local_x_shift_mm"] = {str(k): v for k, v in self.shift.items()}
        self.gap = dict(shared, control_replay=replay)
        for label, pairs in (("right", 90), ("left", 90), ("between", 225)):
            self.gap[label] = {
                "capsule_gap_mm": 0.35,
                "mujoco_gap_mm": 0.35,
                "pairs": pairs,
                "step": 3,
            }
        self.contact = dict(
            shared,
            failures=[],
            unintended_pairs=0,
            solved_steps=10,
            joint_overshoot_rad=0.0,
            penetration_mm=0.11,
            saturated_steps=np.zeros((2, 5), int),
            whole_trace_surface_slip_mm=deepcopy(slip),
        )

    def test_clearance_replay_and_pair_checks(self):
        bm.validate_clearance(self.gap, self.trial, self.shift)
        for side, key, value in (
            ("right", "pairs", 89),
            ("between", "capsule_gap_mm", 0.0),
            ("left", "mujoco_gap_mm", 0.6),
            ("control_replay", "trace_sha256", "other"),
            ("control_replay", "resets", 1),
            ("control_replay", "max_abs_qvel_error", 1.0e-8),
        ):
            changed = deepcopy(self.gap)
            changed[side][key] = value
            with self.assertRaises(ValueError):
                bm.validate_clearance(changed, self.trial, self.shift)

    def test_contact_trace_alignment_and_all_fingers(self):
        bm.validate_contact(self.contact, self.trial, self.shift)
        for k, v in (
            ("trace_sha256", "other"),
            ("local_x_shift_mm", {}),
            ("failures", ["test"]),
            ("unintended_pairs", 1),
            ("penetration_mm", 0.31),
            ("solved_steps", 9),
            ("joint_overshoot_rad", 0.001),
        ):
            changed = dict(self.contact, **{k: v})
            with self.assertRaises(ValueError):
                bm.validate_contact(changed, self.trial, self.shift)
        changed = deepcopy(self.contact)
        changed["saturated_steps"][1, 4] = 1
        with self.assertRaises(ValueError):
            bm.validate_contact(changed, self.trial, self.shift)
        changed = deepcopy(self.contact)
        changed["whole_trace_surface_slip_mm"][0][2] += 0.001
        with self.assertRaises(ValueError):
            bm.validate_contact(changed, self.trial, self.shift)

    def test_original_scan_uses_brook_grasp_and_restores_module_state(self):
        fake = SimpleNamespace(DIR=Path("vale"))
        task = (2000, Path("brook") / "accepted_2000.npz", "sample")
        with patch.dict(sys.modules, {"vale": fake}):

            def callback(pair):
                self.assertEqual(fake.DIR, Path("brook"))
                self.assertEqual(pair, task)
                return 4

            with patch.object(brook_clearance.vale_clearance, "scan", callback):
                self.assertEqual(brook_clearance.scan(task), 4)
            self.assertEqual(fake.DIR, Path("vale"))
            with (
                patch.object(
                    brook_clearance.vale_clearance,
                    "integrate",
                    side_effect=RuntimeError("test"),
                ),
                self.assertRaises(RuntimeError),
            ):
                brook_clearance.integrate(task)
            self.assertEqual(fake.DIR, Path("vale"))


if __name__ == "__main__":
    unittest.main()
