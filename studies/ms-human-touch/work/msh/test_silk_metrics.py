"""Synthetic native-clock tests for the Silk acceptance metrics."""

import json
import unittest
from copy import deepcopy

import numpy as np

if __package__:
    from . import silk_metrics as sm
else:
    import silk_metrics as sm


def fixture(hz):
    n = hz + 1
    t = np.arange(n) / hz
    starts = {
        k + "_start": (i + 1) * 0.07 for i, k in enumerate(sm.review.gate.native.EVENTS)
    }
    z = dict(
        t=t,
        raw=np.zeros((n, 2, 6)),
        ctrl=np.zeros((n, 162)),
        v=np.zeros((n, 90)),
        **starts,
    )
    z["raw"][:, :, :5] = 0.2
    z["v"][:, 20] = 0.1 * np.sin(2 * np.pi * 5 * t)
    z["ctrl"][:, 43] = 0.3 + 0.04 * np.sin(2 * np.pi * 200 * t)
    return z


class SilkTest(unittest.TestCase):
    def test_band_and_muscle_order(self):
        for hz in sm.RATES:
            z = fixture(hz)
            z["ctrl"][:, 161] = 0.2 + 0.1 * np.sin(2 * np.pi * 5 * z["t"])
            z["ctrl"][:, 124] = 0.3
            h = sm.highpass(z["ctrl"], hz)
            self.assertEqual(h.shape, (hz + 1, 76))
            inner = slice(hz // 5, -hz // 5)
            target = z["ctrl"][inner, 43] - 0.3
            np.testing.assert_allclose(h[inner, 0], target, atol=2.0e-6)
            self.assertLess(abs(h[inner, -1]).max(), 1.0e-7)
            self.assertLess(abs(h[:, 38]).max(), 1.0e-10)
            self.assertEqual(sm.MOTORS[37], 80)
            self.assertEqual(sm.MOTORS[38], 124)

    def test_slice_after_filter_and_include_leading_transition(self):
        for hz in sm.RATES:
            z = fixture(hz)
            lo, hi = [round(z[k + "_start"] * hz) for k in ("reshift", "rewithdraw")]
            z["ctrl"][:, 43] = 0.0
            z["ctrl"][lo:hi, 161] = 0.4
            z["ctrl"][hi:, 161] = 0.82
            z["ctrl"][-1, 161] = 0.2
            z["raw"][lo, 0, 0] = 0.0
            z["raw"][hi - 1, 0, 1] = 0.0  # A recontact on the excluded boundary.
            z["raw"][round(z["shift_start"] * hz), 1, 2] = 0.0
            result = sm.metrics(z, hz)
            w = result["unloading"]
            self.assertEqual(w["excitation_tv"], 0.4)
            self.assertEqual(w["excitation_change_motor"], 161)
            self.assertEqual(w["excitation_change_step"], lo)
            self.assertEqual(w["excitation_peak_change"], 0.4)
            self.assertAlmostEqual(result["whole"]["excitation_tv"], 1.44)
            self.assertEqual(w["recontacts"], 1)
            self.assertEqual(result["whole"]["recontacts"], 2)
            band = sm.highpass(z["ctrl"], hz)[lo:hi]
            self.assertAlmostEqual(w["excitation_hf_rms"], np.sqrt(np.mean(band**2)))
            self.assertGreater(w["excitation_hf_rms"], 0.0)
            self.assertAlmostEqual(
                w["jerk_right_rms"], np.sqrt(2.0) * w["jerk_both_rms"]
            )
            self.assertEqual(w["jerk_left_peak"], 0.0)
            json.dumps(result, allow_nan=False)

    def test_strict_per_metric_improvement(self):
        before = sm.metrics(fixture(2000), 2000)
        self.assertEqual(len(sm.failures(before, before)), 6)
        after = deepcopy(before)
        for phase, fields in sm.CHECKS.items():
            for k in fields:
                after[phase][k] *= 0.9
        self.assertEqual(sm.failures(after, before), [])
        for phase, fields in sm.CHECKS.items():
            for k in fields:
                for value in (before[phase][k], np.nan, -1.0, np.inf):
                    bad = deepcopy(after)
                    bad[phase][k] = value
                    self.assertEqual(sm.failures(bad, before), [phase + "_" + k])

    def test_clock_order_and_hidden_actuators(self):
        for hz in sm.RATES:
            z = fixture(hz)
            z["ctrl"][-1, 0] = 0.001
            with self.assertRaisesRegex(ValueError, "Unexpected actuator"):
                sm.metrics(z, hz)
            z["ctrl"][-1, 0] = 0.0
            z["t"][1] = 0.0
            with self.assertRaisesRegex(ValueError, "timebase"):
                sm.metrics(z, hz)
            z = fixture(hz)
            z["reshift_start"] += 0.2 / hz
            with self.assertRaises(ValueError):
                sm.metrics(z, hz)
            z = fixture(hz)
            z["ctrl"][-1, 161] = np.inf
            with self.assertRaises(ValueError):
                sm.metrics(z, hz)

    def test_independent_check_rejects_phase_or_jerk_edits(self):
        hz = 2000
        z = fixture(hz)
        e = {k: z[k + "_start"] for k in sm.review.gate.native.EVENTS}
        m = sm.review.gate.soft.motion(z["v"], hz, e)
        audit = {
            "steps": len(z["t"]),
            "events_s": e,
            "soft": {"current": {"motion": m}},
        }
        score = sm.metrics(z, hz)
        sm.cross_check(score, audit, hz)
        for key in ("first_step", "jerk_both_rms", "jerk_right_peak"):
            bad = deepcopy(score)
            bad["unloading"][key] += 1
            with self.assertRaises(ValueError):
                sm.cross_check(bad, audit, hz)


if __name__ == "__main__":
    unittest.main()
