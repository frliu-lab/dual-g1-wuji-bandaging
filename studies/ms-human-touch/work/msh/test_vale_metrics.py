"""Vale target selection and geometric, tactile and replay invariants."""

import json
import unittest
from copy import deepcopy

import numpy as np

if __package__:
    from . import vale_metrics as vm
    from .test_glade_metrics import fixture as glade_fixture
else:
    import vale_metrics as vm
    from test_glade_metrics import fixture as glade_fixture


def pair(hz):
    z = glade_fixture(hz)
    z["ctrl"][:, 161] = 0.3 + 0.004 * (-1.0) ** np.arange(len(z["t"]))
    ref = vm.metrics(z, hz)
    z["q"][-1, -7:-5] = vm.CENTER[:2] + [0.002, 0.003]
    z["slip_speed"] *= 0.9
    if hz == 2000:
        z["v"][:, 62:84] *= 0.93
    else:
        z["ctrl"][:, 161] = 0.3
    return ref, vm.metrics(z, hz)


class ValeTest(unittest.TestCase):
    def test_exact_clock_goals(self):
        for h in vm.RATES:
            before, after = pair(h)
            goals = [
                "roll_horizontal_max_offset_mm",
                "sum_digit_slip_mm",
                "jerk_left_rms" if h == 2000 else "small_reversals_count",
            ]
            self.assertEqual(
                vm.failures(before, before), ["whole_" + key for key in goals]
            )
            self.assertEqual(vm.failures(after, before), [])
            for k in goals:
                for value in (before["whole"][k], np.nan, np.inf, -1.0):
                    bad = deepcopy(after)
                    bad["whole"][k] = value
                    self.assertEqual(vm.failures(bad, before), ["whole_" + k])
            json.dumps(after, allow_nan=False)

    def test_prior_improvements_are_diagnostic(self):
        for h in vm.RATES:
            before, after = pair(h)
            self.assertNotIn("strict_decrease_vs_haven", vm.LIMITS)
            diagnostics = (
                "jerk_both_rms",
                "excitation_hf_rms",
                "excitation_highpass_50Hz_abs_p95",
                "max_digit_slip_mm",
                "small_reversals_count" if h == 2000 else "jerk_left_rms",
            )
            for key in diagnostics:
                after["whole"][key] = before["whole"][key] * 1.001
            self.assertEqual(vm.failures(after, before), [])
            self.assertEqual(after.keys(), before.keys())
            self.assertEqual(after["whole"].keys(), before["whole"].keys())
            after["unloading"]["hz"] = 6000 - h
            self.assertEqual(vm.failures(after, before), ["clock"])

    def test_fine_reversal_count_uses_actual_last_channel(self):
        before, after = pair(4000)
        self.assertEqual(
            before["whole"]["small_reversals_count"]
            - after["whole"]["small_reversals_count"],
            3999,
        )
        self.assertEqual(
            before["whole"]["jerk_left_rms"], after["whole"]["jerk_left_rms"]
        )
        before, after = pair(2000)
        self.assertAlmostEqual(
            after["whole"]["jerk_left_rms"] / before["whole"]["jerk_left_rms"], 0.93
        )
        self.assertEqual(
            before["whole"]["jerk_right_rms"], after["whole"]["jerk_right_rms"]
        )

    def test_replay_total_and_single_digit_are_independent(self):
        source = {"whole_trace_surface_slip_mm": np.full((2, 6), 1.0)}
        same = deepcopy(source)
        same["whole_trace_surface_slip_mm"][:, 5] = 0.0
        self.assertEqual(vm.cold_failures(same, source), ["cold_sum_digit_slip_mm"])
        same["whole_trace_surface_slip_mm"][:, :5] = 0.3
        same["whole_trace_surface_slip_mm"][1, 4] = 5.0
        self.assertEqual(vm.cold_failures(same, source), [])
        same["whole_trace_surface_slip_mm"][1, 4] = 5.001
        self.assertEqual(vm.cold_failures(same, source), ["cold_max_digit_slip_mm"])
        for bad in (np.nan, -1.0, np.inf):
            same["whole_trace_surface_slip_mm"][1, 4] = bad
            with self.assertRaisesRegex(ValueError, "replayed slip"):
                vm.cold_failures(same, source)

    def test_release_and_slip_limits_preserved(self):
        for h in vm.RATES:
            before, after = pair(h)
            for key in vm.RING_FIELDS:
                bad = deepcopy(after)
                bad["ring"][key] = 0.11
                self.assertEqual(vm.failures(bad, before), ["ring_" + key])
            after["whole"]["max_digit_slip_mm"] = 5.001
            self.assertEqual(vm.failures(after, before), ["whole_max_digit_slip_mm"])
            after["whole"]["max_digit_slip_mm"] = 5.0
            after["unloading"]["recontacts"] = 1
            self.assertEqual(vm.failures(after, before), ["unloading_recontacts"])


if __name__ == "__main__":
    unittest.main()
