"""Haven thresholds and independent ten-digit replay comparisons."""

import json
import unittest
from copy import deepcopy

import numpy as np

if __package__:
    from . import haven_metrics as hm
    from .test_ripple_metrics import trial
else:
    import haven_metrics as hm
    from test_ripple_metrics import trial


def fixture(hz):
    z = trial(hz)
    z["ctrl"][:, 44] = 0.30 + 0.004 * (-1.0) ** np.arange(len(z["t"]))
    z["v"][:, 62] = 0.08 * np.sin(2 * np.pi * 4 * z["t"])
    z["raw"][:, 0, 3] *= 0.45
    v = np.zeros_like(z["raw"])
    v[: hz // 2, 0, 1] = 0.002
    v[hz // 2 : hz, 1, 4] = 0.003
    z["slip_speed"] = v
    return z


def improved(z, hz):
    x = deepcopy(z)
    x["ctrl"] *= 0.90
    x["ctrl"][:, 44] = 0.27
    x["v"] *= 0.90
    if hz == 2000:
        x["slip_speed"] *= 0.90
    return hm.metrics(x, hz)


class HavenTest(unittest.TestCase):
    def test_sum_before_max_and_ignore_palm(self):
        for hz in hm.RATES:
            z = fixture(hz)
            z["slip_speed"][:, :, 5] = 1.0
            w = hm.metrics(z, hz)["whole"]
            # Fingers move at disjoint times. Taking a per-step maximum and
            # integrating would incorrectly give 2.5 mm instead of 1.5 mm.
            self.assertAlmostEqual(w["max_digit_slip_mm"], 1.5)
            self.assertAlmostEqual(w["digit_slip_mm"][0][1], 1.0)
            self.assertAlmostEqual(w["digit_slip_mm"][1][4], 1.5)
            z["slip_speed"][-1, 0, 0] = 0.002 * hz
            self.assertAlmostEqual(hm.metrics(z, hz)["whole"]["max_digit_slip_mm"], 2.0)
            json.dumps(w, allow_nan=False)

    def test_strict_per_clock_no_tradeoff(self):
        for hz in hm.RATES:
            z = fixture(hz)
            ref = hm.metrics(z, hz)
            now = improved(z, hz)
            self.assertEqual(hm.failures(now, ref), [])
            keys = [
                "excitation_hf_rms",
                "jerk_both_rms",
                "jerk_right_rms",
                "jerk_left_rms",
            ]
            keys.extend(["small_reversals_count", "small_reversals_retraced_sum"])
            if hz == 2000:
                keys.extend(["sum_digit_slip_mm", "max_digit_slip_mm"])
            self.assertEqual(hm.failures(ref, ref), ["whole_" + k for k in keys])
            for k in keys:
                for x in (ref["whole"][k], np.nan, np.inf, -0.02):
                    wrong = deepcopy(now)
                    wrong["whole"][k] = x
                    self.assertEqual(hm.failures(wrong, ref), ["whole_" + k])
            now["unloading"]["hz"] = 6000 - hz
            self.assertEqual(hm.failures(now, ref), ["clock"])

    def test_ring_threshold_and_recontacts(self):
        for hz in hm.RATES:
            z = fixture(hz)
            ref = hm.metrics(z, hz)
            now = improved(z, hz)
            for key in hm.RING_FIELDS:
                for value in (0.0, np.nan, 0.11):
                    bad = deepcopy(now)
                    bad["ring"][key] = value
                    self.assertEqual(hm.failures(bad, ref), ["ring_" + key])
            z["raw"][round(z["shift_start"] * hz) + 1, 1, 0] = 0.0
            self.assertEqual(
                hm.failures(improved(z, hz), ref), ["unloading_recontacts"]
            )
            z["raw"][round(z["rerelease_start"] * hz) - 5, 0, 3] = 0.0
            self.assertIn(
                "ring_contact_interruptions", hm.failures(improved(z, hz), ref)
            )

    def test_small_reversals_by_channel(self):
        samples = np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.006, 1.0e-6, 0.03, 0.001],
                [0.001, 0.0, 0.029, 0.004],
            ]
        )
        count, retraced = hm.reversals(samples)
        self.assertEqual(count, 1)
        self.assertAlmostEqual(retraced, 0.005)
        self.assertEqual(hm.reversals(samples[:2]), (0, 0.0))

    def test_bad_speeds(self):
        z = fixture(2000)
        for bad in (-1.0e-12, np.inf, np.nan):
            z["slip_speed"][-1, 0, 2] = bad
            with self.assertRaisesRegex(ValueError, "slip speeds"):
                hm.metrics(z, 2000)
        z["slip_speed"] = np.zeros((2001, 2, 5))
        with self.assertRaisesRegex(ValueError, "slip speeds"):
            hm.metrics(z, 2000)

    def test_highpass_on_actual_channels(self):
        for hz in hm.RATES:
            z = fixture(hz)
            z["ctrl"][:, 161] = 0.32 + 0.16 * np.sin(2 * np.pi * 190 * z["t"])
            z["act"] = np.zeros_like(z["ctrl"])
            score = hm.metrics(z, hz)
            self.assertAlmostEqual(
                score["whole"]["excitation_hf_rms"],
                np.sqrt(np.mean(hm.highpass(z["ctrl"], hz) ** 2)),
                places=12,
            )

    def test_check_all_digits_not_just_maximum(self):
        for hz in hm.RATES:
            z = fixture(hz)
            score = hm.metrics(z, hz)
            durations = {
                k: z[k + "_start"] for k in hm.ripple.silk.review.gate.native.EVENTS
            }
            motion = hm.ripple.silk.review.gate.soft.motion(z["v"], hz, durations)
            totals = z["slip_speed"].sum(axis=0) * 1000.0 / hz
            audit = {
                "steps": len(z["t"]),
                "events_s": durations,
                "soft": {"current": {"motion": motion}},
                "channels": ["thumb", "index", "middle", "ring", "little", "palm"],
                "hand_order": ["right", "left"],
                "whole_trace_surface_slip_mm": totals,
                "max_slip_mm": totals.max(axis=1),
            }
            hm.cross_check(score, audit, hz)
            totals[0, 3] += 0.012
            with self.assertRaisesRegex(ValueError, "slip disagrees"):
                hm.cross_check(score, audit, hz)


if __name__ == "__main__":
    unittest.main()
