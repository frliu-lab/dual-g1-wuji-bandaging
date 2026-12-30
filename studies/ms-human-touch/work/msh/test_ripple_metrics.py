"""Exercise the native-clock terminal load, excitation and contact checks."""

import json
import unittest
from copy import deepcopy

import numpy as np

if __package__:
    from . import ripple_metrics as rm
    from .test_silk_metrics import fixture
else:
    import ripple_metrics as rm
    from test_silk_metrics import fixture


def trial(hz):
    z = fixture(hz)
    sep = round(z["rerelease_start"] * hz)
    z["raw"][sep:, 0, :5] = 0.0
    return z


class RippleTest(unittest.TestCase):
    def test_last_sample_included_no_force_threshold(self):
        for hz in rm.RATES:
            z = trial(hz)
            sep = round(z["rerelease_start"] * hz)
            n = hz // 50
            z["raw"][sep - n - 1, 0, 3] = 9.0
            z["raw"][sep - n, 0, 3] = 0.6
            z["raw"][sep - 1, 0, 3] = 1e-10
            # Tactile feedback and other sensor channels must not substitute
            # for this raw right ring force.
            z["fb"] = np.zeros_like(z["raw"])
            result = rm.metrics(z, hz)
            r = result["ring"]
            self.assertEqual(r["last_step"], sep - 1)
            self.assertEqual(r["last_N"], 1e-10)
            self.assertEqual(r["separation_step"], sep)
            self.assertEqual(r["separation_s"], sep / hz)
            self.assertEqual(r["first_step_20ms"], sep - n)
            self.assertEqual(r["positive_steps_20ms"], n)
            self.assertEqual(r["peak_20ms_N"], 0.6)
            total = 0.6 + (n - 2) * 0.2 + 1e-10
            self.assertAlmostEqual(r["mean_20ms_N"], total / n)
            self.assertAlmostEqual(r["impulse_20ms_Ns"], total / hz)
            json.dumps(result, allow_nan=False)

    def test_rebound_and_contact_window(self):
        for hz in rm.RATES:
            z = trial(hz)
            sep = round(z["rerelease_start"] * hz)
            z["raw"][sep + 1, 0, 3] = 0.001
            result = rm.metrics(z, hz)
            self.assertEqual(result["ring"]["recontact_steps"], [sep + 1])
            self.assertEqual(result["ring"]["positive_steps_20ms"], hz // 50 - 1)
            self.assertEqual(result["whole"]["recontacts"], 1)
            self.assertIn("ring_contact_interruptions", rm.failures(result, result))
            self.assertIn("unloading_recontacts", rm.failures(result, result))
            z["raw"][-1, 0, 3] = 0.01
            with self.assertRaisesRegex(ValueError, "complete terminal"):
                rm.metrics(z, hz)

    def test_initial_touchdown_on_phase_boundary(self):
        for hz in rm.RATES:
            z = trial(hz)
            lo = round(z["reshift_start"] * hz)
            hi = round(z["rewithdraw_start"] * hz)
            force = z["raw"][:, 0, 3]
            force[:lo] = 0.0
            for prior, expected in ((0.0, []), (0.1, [lo])):
                force[lo - 2] = prior
                measured = rm.ring(force, hz, lo, hi)
                review = rm.silk.review._contacts(force, hz, lo, hi)
                self.assertEqual(measured["recontact_steps"], expected)
                self.assertEqual(
                    measured["recontact_steps"], review["unloading_recontacts"]
                )

    def test_invalid_contact_data(self):
        for hz in rm.RATES:
            f = np.zeros(hz)
            lo = hz // 2
            hi = lo + hz // 5
            with self.assertRaisesRegex(ValueError, "No ring"):
                rm.ring(f, hz, lo, hi)
            f[: lo + hz // 50 - 1] = 0.1
            with self.assertRaisesRegex(ValueError, "complete terminal"):
                rm.ring(f, hz, lo, hi)
            for bad in (np.nan, -0.01, np.inf):
                f[lo] = bad
                with self.assertRaisesRegex(ValueError, "Invalid"):
                    rm.ring(f, hz, lo, hi)

    def test_counts_per_motor_and_tick_and_boundary(self):
        for hz in rm.RATES:
            z = trial(hz)
            lo, hi = [round(z[k + "_start"] * hz) for k in ("reshift", "rewithdraw")]
            x = z["ctrl"]
            x[:] = 0.0
            x[:, 43] = 0.86
            x[lo:, 80] = 0.5
            x[lo:, 124] = 0.51
            x[lo:, 161] = 0.6
            x[hi:, 161] = 0.0
            x[-1, 43] = 0.01
            s = rm.metrics(z, hz)
            u = s["unloading"]
            self.assertEqual(u["excitation_change_step"], lo)
            self.assertEqual(u["excitation_change_motor"], 161)
            self.assertEqual(u["excitation_peak_change"], 0.6)
            self.assertAlmostEqual(u["excitation_peak_rate_per_s"], 0.6 * hz)
            self.assertEqual(u["excitation_jumps_gt_0_5"], 2)
            self.assertEqual(u["excitation_jump_steps_gt_0_5"], 1)
            self.assertEqual(u["excitation_jumps_gt_0_25"], 3)
            w = s["whole"]
            self.assertEqual(w["excitation_change_step"], hz)
            self.assertEqual(w["excitation_change_motor"], 43)
            self.assertAlmostEqual(w["excitation_peak_change"], 0.85)
            self.assertEqual(w["initial_peak_from_zero"], 0.86)
            self.assertEqual(w["excitation_jumps_gt_0_5"], 4)
            self.assertEqual(w["excitation_jump_steps_gt_0_5"], 3)

    def test_all_five_goals_and_jerk_limits(self):
        for hz in rm.RATES:
            before = rm.metrics(trial(hz), hz)
            self.assertEqual(len(rm.failures(before, before)), 5)
            after = deepcopy(before)
            for phase, fields in rm.CHECKS.items():
                for field in fields:
                    after[phase][field] *= 0.9
            self.assertEqual(rm.failures(after, before), [])
            for phase, fields in rm.CHECKS.items():
                for field in fields:
                    for bad in (before[phase][field], np.nan, -0.01, np.inf):
                        invalid = deepcopy(after)
                        invalid[phase][field] = bad
                        self.assertEqual(
                            rm.failures(invalid, before), [phase + "_" + field]
                        )
            limits = {
                k: after["unloading"][k] for k in ("jerk_right_rms", "jerk_both_rms")
            }
            self.assertFalse(rm.jerk_failures(after, limits))
            after["unloading"]["jerk_right_rms"] += 0.1
            self.assertEqual(
                rm.jerk_failures(after, limits), ["unloading_jerk_right_rms"]
            )
            after["whole"]["hz"] = hz * 2
            self.assertEqual(rm.failures(after, before), ["clock"])

    def test_independent_timing_and_digit_order(self):
        for hz in rm.RATES:
            z = trial(hz)
            e = {k: z[k + "_start"] for k in rm.silk.review.gate.native.EVENTS}
            motion = rm.silk.review.gate.soft.motion(z["v"], hz, e)
            a = {
                "steps": len(z["t"]),
                "events_s": e,
                "soft": {"current": {"motion": motion}},
                "channels": ["thumb", "index", "middle", "ring", "little", "palm"],
                "hand_order": ["right", "left"],
            }
            s = rm.metrics(z, hz)
            rm.cross_check(s, a, hz)
            for key in (
                "first_step_20ms",
                "steps_20ms",
                "last_s",
                "separation_step",
                "impulse_20ms_Ns",
            ):
                changed = deepcopy(s)
                changed["ring"][key] += 1
                with self.assertRaisesRegex(ValueError, "force window"):
                    rm.cross_check(changed, a, hz)
            a["hand_order"].reverse()
            with self.assertRaisesRegex(ValueError, "channel order"):
                rm.cross_check(s, a, hz)


if __name__ == "__main__":
    unittest.main()
