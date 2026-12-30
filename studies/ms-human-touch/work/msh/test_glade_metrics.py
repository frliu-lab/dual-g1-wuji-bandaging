"""Checks for Glade's native-clock reporting and strict per-rate goals."""

import json
import unittest
from copy import deepcopy

import numpy as np

if __package__:
    from . import glade_metrics as gm
    from .test_haven_metrics import fixture as haven
else:
    import glade_metrics as gm
    from test_haven_metrics import fixture as haven


def fixture(hz):
    z = haven(hz)
    z["q"] = np.zeros((hz + 1, 91))
    z["q"][:, -7:-4] = gm.CENTER
    z["q"][-1, -7:-5] += [0.003, 0.004]
    z["ctrl"][:, gm.MOTORS] = (0.3 + 0.04 * np.sin(2 * np.pi * 200 * z["t"]))[:, None]
    return z


def improved(z, hz):
    changed = deepcopy(z)
    changed["v"] *= 0.9
    changed["ctrl"] *= 0.9
    changed["slip_speed"] *= 0.9
    if hz == 2000:
        changed["q"][-1, -7:-5] = gm.CENTER[:2]
    return gm.metrics(changed, hz)


class GladeTest(unittest.TestCase):
    def test_absolute_percentile_pools_channels_and_all_ticks(self):
        for hz in gm.RATES:
            u = np.zeros((hz // 10, 76))
            u[:, 0] = -1.0
            u[:, 1] = 2.0
            u[:, 2] = 3.0
            u[:, 3] = -0.25
            result = gm.highpass_summary(u, hz)
            self.assertEqual(result["excitation_highpass_50Hz_abs_p95"], 0.25)
            self.assertAlmostEqual(
                result["excitation_highpass_50Hz_max_100ms_rms"],
                np.sqrt(np.mean(u * u)),
            )
            self.assertEqual(result["excitation_highpass_50Hz_max_100ms_first_step"], 0)
            n = u.size
            ramp = np.arange(n, dtype=float).reshape(u.shape)
            measured = gm.highpass_summary(-ramp, hz)
            self.assertAlmostEqual(
                measured["excitation_highpass_50Hz_abs_p95"], 0.95 * (n - 1)
            )

    def test_rolling_energy_includes_final_step_and_all_offsets(self):
        for hz in gm.RATES:
            width = hz // 10
            for start in (0, 1, width + 1):
                u = np.zeros((2 * width + 1, 76))
                u[start : start + width, 75] = -0.8
                r = gm.highpass_summary(u, hz)
                self.assertEqual(
                    r["excitation_highpass_50Hz_max_100ms_first_step"], start
                )
                self.assertEqual(
                    r["excitation_highpass_50Hz_max_100ms_last_step"], start + width - 1
                )
                self.assertAlmostEqual(
                    r["excitation_highpass_50Hz_max_100ms_rms"], 0.8 / np.sqrt(76)
                )
            for bad in (u[: width - 1], u[:, :75], np.full_like(u, np.nan)):
                with self.assertRaisesRegex(ValueError, "100 ms"):
                    gm.highpass_summary(bad, hz)

    def test_fixed_world_target_and_no_lift_component(self):
        for hz in gm.RATES:
            z = fixture(hz)
            z["q"][:, -5] += np.linspace(0.0, 0.15, hz + 1)
            z["q"][0, -7] += 0.003
            w = gm.metrics(z, hz)["whole"]
            self.assertAlmostEqual(w["roll_horizontal_max_offset_mm"], 5.0)
            self.assertEqual(w["roll_horizontal_max_offset_step"], hz)
            self.assertAlmostEqual(w["sum_digit_slip_mm"], 2.5)
            self.assertAlmostEqual(w["max_digit_slip_mm"], 1.5)
            json.dumps(w, allow_nan=False)
            z["q"][0, -6] = np.nan
            with self.assertRaisesRegex(ValueError, "configuration"):
                gm.metrics(z, hz)

    def test_strict_only_on_requested_fields_and_rates(self):
        for hz in gm.RATES:
            z = fixture(hz)
            ref = gm.metrics(z, hz)
            after = improved(z, hz)
            fields = ["jerk_both_rms", "sum_digit_slip_mm", "excitation_hf_rms"]
            if hz == 2000:
                fields += [
                    "roll_horizontal_max_offset_mm",
                    "excitation_highpass_50Hz_abs_p95",
                ]
            else:
                for k in (
                    "roll_horizontal_max_offset_mm",
                    "excitation_highpass_50Hz_abs_p95",
                ):
                    after["whole"][k] = ref["whole"][k] * 1.01
            self.assertEqual(gm.failures(ref, ref), ["whole_" + k for k in fields])
            for k in (
                "max_digit_slip_mm",
                "small_reversals_count",
                "jerk_left_rms",
                "excitation_highpass_50Hz_max_100ms_rms",
            ):
                after["whole"][k] = ref["whole"][k] * 1.01
            self.assertEqual(gm.failures(after, ref), [])
            for k in fields:
                for x in (ref["whole"][k], np.inf, np.nan, -0.01):
                    wrong = deepcopy(after)
                    wrong["whole"][k] = x
                    self.assertEqual(gm.failures(wrong, ref), ["whole_" + k])
            after["whole"]["hz"] = 6000 - hz
            self.assertEqual(gm.failures(after, ref), ["clock"])

    def test_slip_ceiling_and_retained_release_gates(self):
        for hz in gm.RATES:
            z = fixture(hz)
            ref = gm.metrics(z, hz)
            after = improved(z, hz)
            after["whole"]["max_digit_slip_mm"] = 5.0
            self.assertEqual(gm.failures(after, ref), [])
            after["whole"]["max_digit_slip_mm"] = 5.001
            self.assertEqual(gm.failures(after, ref), ["whole_max_digit_slip_mm"])
            after = improved(z, hz)
            for k in gm.RING_FIELDS:
                wrong = deepcopy(after)
                wrong["ring"][k] = 0.11
                self.assertEqual(gm.failures(wrong, ref), ["ring_" + k])
            after["whole"]["recontacts"] = 1
            self.assertEqual(gm.failures(after, ref), ["unloading_recontacts"])

    def test_cross_check_step_window_and_slip_total(self):
        for hz in gm.RATES:
            z = fixture(hz)
            score = gm.metrics(z, hz)
            native = gm.haven.ripple.silk.review.gate
            events = {k: z[k + "_start"] for k in native.native.EVENTS}
            totals = z["slip_speed"].sum(axis=0) * 1000.0 / hz
            audit = {
                "steps": len(z["t"]),
                "events_s": events,
                "soft": {"current": {"motion": native.soft.motion(z["v"], hz, events)}},
                "channels": ["thumb", "index", "middle", "ring", "little", "palm"],
                "hand_order": ["right", "left"],
                "whole_trace_surface_slip_mm": totals,
                "max_slip_mm": totals.max(axis=1),
            }
            gm.cross_check(score, audit, hz)
            for k in (
                "sum_digit_slip_mm",
                "excitation_highpass_50Hz_max_100ms_first_step",
                "excitation_highpass_50Hz_max_100ms_last_step",
                "roll_horizontal_max_offset_step",
            ):
                bad = deepcopy(score)
                bad["whole"][k] += 1
                with self.assertRaises(ValueError):
                    gm.cross_check(bad, audit, hz)


if __name__ == "__main__":
    unittest.main()
