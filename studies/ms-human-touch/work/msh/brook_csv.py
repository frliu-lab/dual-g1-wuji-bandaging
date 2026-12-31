"""Verified native frame measurements and two-clock Brook/Vale comparison.

Each interval includes all simulation samples since the preceding frame,
including the current step. Empty intervals on held frames add no slip.
Cumulative columns represent the integrated slip of the same digit from
the start. Each reversal belongs to the later change in its pair. Counts in
brook_comparison.csv consider only triples entirely inside their given window.
Compare only matching frequencies.
"""

import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from balance_audit import DIGITS, SIDES
from brook_demo import DIR, traces
from brook_demo import PREVIOUS as BASELINE
from brook_metrics import MOTORS, highpass, reversals
from lift_plan import CENTER
from ripple_csv import _write as _base_rows
from transfer_demo import require

DIGIT_NAMES = [side + "_" + digit for side in SIDES for digit in DIGITS]
TOTALS = [name + "_cumulative_slip_mm" for name in DIGIT_NAMES]
CHANGES = [name + "_interval_slip_mm" for name in DIGIT_NAMES]


def _write(fp, trials):
    base = io.StringIO(newline="")
    _base_rows(base, trials)
    base.seek(0)
    src, dst = csv.reader(base), csv.writer(fp)
    header = next(src)
    extra = (
        TOTALS
        + CHANGES
        + [
            "max_digit_cumulative_slip_mm",
            "roll_horizontal_offset_mm",
            "interval_roll_horizontal_peak_mm",
            "sum_digit_cumulative_slip_mm",
            "interval_left_jerk_rms_rad_s3",
            "interval_small_reversals_count",
            "cumulative_small_reversals_count",
        ]
    )
    require(
        len(set(header + extra)) == len(header) + len(extra), "conflicting slip columns"
    )
    dst.writerow(header + extra)
    indices = [header.index(k) for k in ("hz", "interval_start_step", "step")]
    by_hz = {z["hz"]: z["signals"] for z in trials}
    totals = {hz: np.zeros(10) for hz in by_hz}
    running = {hz: 0 for hz in by_hz}
    for row in src:
        hz, first, last = (int(row[i]) for i in indices)
        slip = by_hz[hz]["slip_mm"]
        now = slip[last].ravel()
        previous = slip[first - 1].ravel() if first else np.zeros(10)
        step = now - previous
        require(
            (step >= 0).all()
            and np.allclose(previous, totals[hz], rtol=0, atol=1.0e-9),
            "slip discontinuity",
        )
        vals = [f"{x:.12g}" for x in step]
        totals[hz] += np.array(vals, dtype=float)
        radial = by_hz[hz]["radial_mm"]
        left = by_hz[hz]["jerk_left_rms"][first : last + 1]
        reversals = int(by_hz[hz]["turns"][first : last + 1].sum())
        running[hz] += reversals
        dst.writerow(
            row
            + [f"{x:.12g}" for x in now]
            + vals
            + [
                f"{now.max():.12g}",
                f"{radial[last]:.12g}",
                f"{radial[first : last + 1].max():.12g}" if first <= last else "",
                f"{now.sum():.12g}",
                f"{np.sqrt(np.mean(left**2)):.12g}" if left.size else "",
                reversals,
                running[hz],
            ]
        )
    for hz, sig in by_hz.items():
        require(
            running[hz] == sig["scores"]["whole"]["small_reversals_count"],
            "reversal intervals do not add up",
        )
        require(
            np.allclose(
                totals[hz],
                np.ravel(sig["scores"]["whole"]["digit_slip_mm"]),
                rtol=1.0e-10,
                atol=1.0e-12,
            ),
            "exported slip differs from the contact log",
        )


def _comparison(fp, trials):
    writer = csv.writer(fp)
    header = [
        "hz",
        "step_ms",
        "version",
        "window",
        "first_step",
        "last_step",
        "steps",
        "excitation_highpass_50Hz_rms",
        "both_jerk_rms_rad_s3",
        "excitation_peak_change",
        "max_digit_slip_mm",
        "max_digit",
    ] + [k + "_slip_mm" for k in DIGIT_NAMES]
    header += [
        "right_jerk_rms_rad_s3",
        "left_jerk_rms_rad_s3",
        "sum_digit_slip_mm",
        "excitation_highpass_50Hz_mean_abs",
        "excitation_highpass_50Hz_abs_p95",
        "small_reversals_count",
        "small_reversals_retraced_sum",
        "roll_horizontal_max_offset_mm",
        "post_release_motor_index",
        "post_release_window_start_s",
        "post_release_window_stop_exclusive_s",
        "post_release_motor_highpass_abs_p95",
    ]
    writer.writerow(header)
    from brook_demo import _window

    for z in trials:
        for label, row in (("Vale", z["previous"]), ("Brook", z)):
            sig = row["signals"]
            directory = BASELINE if label == "Vale" else DIR
            with np.load(
                directory / f"accepted_{z['hz']}.npz", allow_pickle=False
            ) as f:
                ctrl = f["ctrl"]
                u = ctrl[:, MOTORS]
                filtered = np.abs(highpass(ctrl, z["hz"]))
                radial = 1000.0 * np.linalg.norm(f["q"][:, -7:-5] - CENTER[:2], axis=1)
                if label == "Vale":
                    j, lo, hi = _window(filtered, z["hz"])
                local = [
                    MOTORS[j],
                    lo / z["hz"],
                    hi / z["hz"],
                    np.percentile(filtered[lo:hi, j], 95),
                ]
                del ctrl
            for part in ("whole", "unloading"):
                w = sig["scores"][part]
                first, last = w["first_step"], w["last_step"]
                span = slice(first, last + 1)
                totals = sig["slip_mm"][last].ravel()
                if first:
                    totals = totals - sig["slip_mm"][first - 1].ravel()
                require(
                    np.isclose(
                        np.sqrt(np.mean(np.square(filtered[span]))),
                        w["excitation_hf_rms"],
                        rtol=1.0e-9,
                        atol=1.0e-12,
                    ),
                    "excitation export differs from the raw signal",
                )
                for name in ("excitation_hf_rms", "jerk_both_rms", "jerk_left_rms"):
                    measure = np.sqrt(np.mean(np.square(sig[name][span])))
                    require(
                        np.isclose(measure, w[name], rtol=1.0e-7, atol=1.0e-10),
                        "RMS mismatch",
                    )
                writer.writerow(
                    [
                        z["hz"],
                        1000.0 / z["hz"],
                        label,
                        part,
                        first,
                        last,
                        w["steps"],
                        w["excitation_hf_rms"],
                        w["jerk_both_rms"],
                        w["excitation_peak_change"],
                        totals.max(),
                        DIGIT_NAMES[totals.argmax()] if totals.max() > 0 else "",
                        *totals,
                        w["jerk_right_rms"],
                        w["jerk_left_rms"],
                        totals.sum(),
                        filtered[span].mean(),
                        np.percentile(filtered[span], 95),
                        *reversals(u[span]),
                        radial[span].max(),
                        *(local if part == "whole" else [""] * 4),
                    ]
                )


def main():
    trials = traces()
    with TemporaryDirectory(dir=DIR) as tmp:
        frames = Path(tmp) / "brook_frames.csv"
        comparison = Path(tmp) / "brook_comparison.csv"
        for path, write in ((frames, _write), (comparison, _comparison)):
            with path.open("w", encoding="utf-8", newline="") as fp:
                write(fp, trials)
        for path in (frames, comparison):
            path.replace(DIR / path.name)


if __name__ == "__main__":
    main()
