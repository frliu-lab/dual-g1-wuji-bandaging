"""Native interval measurements aligned to every frame of the two Silk views.

The contact and support fields follow balance_csv. RMS columns are physical
units (the movie multiplies high-pass amplitudes by 1,000 for readability).
All channels in a signal are included. A frame integrates native samples
from interval_start_step through step inclusive. Unloading fields consider
only the overlap with [reshift, rewithdraw) on this clock. A blank RMS
or peak means there was no such sample, including a held last frame.
"""

import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from balance_csv import _write as contact_rows
from silk_demo import DIR, RMS_KEYS, _rms, traces

COLUMNS = (
    "steps",
    "right_jerk_rms_rad_s3",
    "both_jerk_rms_rad_s3",
    "excitation_highpass_50Hz_rms",
    "excitation_peak_change",
)


def _sample(signals, lo, hi):
    if lo >= hi:
        return [0, "", "", "", ""]
    rms = [_rms(signals[key][lo:hi]) for key in RMS_KEYS]
    peak = signals["excitation_peak_change"][lo:hi].max()
    return [hi - lo, *(f"{x:.12g}" for x in (*rms, peak))]


def _check(trial, counts, energy):
    signals = trial["signals"]
    for part, name in enumerate(("whole", "unloading")):
        verified = signals["scores"][name]
        if counts[part] != verified["steps"]:
            raise ValueError("Missing samples from " + name)
        total = np.sqrt(energy[part] / counts[part])
        if not np.allclose(total, [verified[key] for key in RMS_KEYS], rtol=1.0e-7, atol=1.0e-10):
            raise ValueError("Frame measurements disagree with " + name)


def _write(fp, trials):
    # Reuse the native contact integration and append motion measurements
    # to its exact intervals, even when a release starts between frames.
    base = io.StringIO(newline="")
    contact_rows(base, trials)
    base.seek(0)
    src, dst = csv.reader(base), csv.writer(fp)
    header = next(src)
    suffix = [prefix + name for prefix in ("interval_", "unloading_interval_") for name in COLUMNS]
    if len(set(header + suffix)) != len(header + suffix):
        raise ValueError("Conflicting measurements")
    dst.writerow(header + suffix)
    by_hz = {z["hz"]: z for z in trials}
    counts = {hz: np.zeros(2, dtype=np.int64) for hz in by_hz}
    energy = {hz: np.zeros((2, len(RMS_KEYS))) for hz in by_hz}
    indices = [header.index(k) for k in ("hz", "interval_start_step", "step")]
    for row in src:
        hz, start, last = (int(row[i]) for i in indices)
        signals = by_hz[hz]["signals"]
        release, stop = signals["unload"]
        intervals = [(start, last + 1), (max(start, release), min(last + 1, stop))]
        for part, (a, b) in enumerate(intervals):
            vals = _sample(signals, a, b)
            if vals[0]:
                counts[hz][part] += vals[0]
                energy[hz][part] += vals[0] * np.square(np.asarray(vals[1:-1], dtype=float))
            row.extend(vals)
        dst.writerow(row)
    for hz, trial in by_hz.items():
        _check(trial, counts[hz], energy[hz])


def main():
    trials = traces()
    with TemporaryDirectory(dir=DIR) as tmp:
        dest = Path(tmp) / "silk_frames.csv"
        with dest.open("w", encoding="utf-8", newline="") as fp:
            _write(fp, trials)
        dest.replace(DIR / dest.name)


if __name__ == "__main__":
    main()
