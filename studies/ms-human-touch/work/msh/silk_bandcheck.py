"""Sensitivity check for reported changes in muscle commands.

Independent frequency-domain check. Use the entire interval directly
without filtering or decimation. Rectangular windows and an exact physical
time interval give the same bin spacing on both clocks over unloading.
"""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from silk import DIR
from silk_metrics import BASELINE, MOTORS

CUTOFFS = (25, 50, 100, 200)


def spectral(u, hz):
    """One-sided Parseval energy, ignoring the DC bin."""
    signal = np.asarray(u, dtype=float)
    n = len(signal)
    if signal.ndim != 2 or signal.shape[1] != 76 or not np.isfinite(signal).all():
        raise ValueError("Expected the 76 native actuator channels")
    energy = np.mean(abs(np.fft.rfft(signal, axis=0)) ** 2, axis=1) / n**2
    energy[1 : 1 + (n - 1) // 2] *= 2.0
    if not np.isclose(
        energy[1:].sum(), np.var(signal, axis=0).mean(), rtol=1e-10, atol=1e-14
    ):
        raise ValueError("Inconsistent spectral normalization")
    freq = np.fft.rfftfreq(n, 1.0 / hz)
    return {str(f): float(np.sqrt(energy[freq >= f].sum())) for f in CUTOFFS}


def record(directory, hz, digest, window):
    with (directory / f"accepted_{hz}.npz").open("rb") as fp:
        if hashlib.file_digest(fp, "sha256").hexdigest() != digest:
            raise ValueError("Changed dynamics recording")
        fp.seek(0)
        with np.load(fp, allow_pickle=False) as data:
            u = data["ctrl"][:, MOTORS]
            times = data["t"]
            left = round(float(data["reshift_start"]) * hz)
            right = round(float(data["rewithdraw_start"]) * hz)
    if (left, right) != (
        window["first_step"],
        window["last_step"] + 1,
    ) or not np.array_equal(times, np.arange(len(u)) / hz):
        raise ValueError("Phase or sampling clock mismatch")
    return {"whole": spectral(u, hz), "unloading": spectral(u[left:right], hz)}


def main():
    source = json.loads((DIR / "verified_silk.json").read_text())
    if source["failures"] or sorted(t["hz"] for t in source["trials"]) != [2000, 4000]:
        raise ValueError("Missing required paired audit")
    rows = []
    for item in source["trials"]:
        h = item["hz"]
        s = item["audit"]["silk"]
        if item["audit"]["failures"] or s["failures"]:
            raise ValueError("Failed audit")
        before = record(BASELINE, h, s["baseline_sha256"], s["baseline"]["unloading"])
        after = record(
            DIR, h, item["events"]["trace_sha256"], s["current"]["unloading"]
        )
        changes = {
            p: {f: 100.0 * (after[p][f] / old - 1.0) for f, old in before[p].items()}
            for p in before
        }
        rows.append(
            {"hz": h, "before": before, "after": after, "percent_change": changes}
        )
        print(h, changes, flush=True)
    report = {
        "description": "RMS over 76 channels from one-sided FFT energy at and above each cutoff in Hz. Rectangular window. Negative change indicates lower RMS.",
        "trials": rows,
    }
    with TemporaryDirectory(dir=DIR) as tmp:
        path = DIR / "silk_bands.json"
        new = Path(tmp) / path.name
        new.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        new.replace(path)


if __name__ == "__main__":
    main()
