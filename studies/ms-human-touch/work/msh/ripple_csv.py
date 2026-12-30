"""Export raw ring pressure and 76-channel transitions at each video frame.

Intervals cover [interval_start_step, step], including both endpoints. Peak
changes belong to the later native tick. Motor IDs index the MuJoCo ctrl
array from zero, using the first winning motor and earliest peak in a tie.
The terminal 20 ms columns cover each interval's intersection with the
20 ms ending at the last native sample of positive right-ring load.
An empty mean, maximum, ID or step means that no sample contributed.
"""

import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from ripple_demo import DIR, traces
from silk_csv import _write as motion_rows
from transfer_demo import require

EXTRA = (
    "right_ring_interval_raw_mean_N",
    "right_ring_interval_raw_peak_N",
    "right_ring_terminal_20ms_steps",
    "right_ring_terminal_20ms_raw_impulse_Ns",
    "right_ring_terminal_20ms_raw_peak_N",
    "right_ring_last_loaded_step",
    "right_ring_last_loaded_N",
    "interval_excitation_peak_step",
    "interval_excitation_peak_ctrl_index",
    "interval_excitation_jump_steps_gt_0_5",
    "interval_excitation_jumps_gt_0_5",
)


def _measure(sig, hz, start, end):
    load = sig["ring_load"]
    r = sig["scores"]["ring"]
    lo, hi = max(start, r["first_step_20ms"]), min(end, r["separation_step"])
    last = r["last_step"]
    here = start <= last < end
    forces = load[start:end]
    terminal = load[lo:hi]
    peak = sig["excitation_peak_change"][start:end]
    i = start + int(peak.argmax()) if peak.size and peak.max() > 0 else None
    count = sig["jump_count"][start:end]
    return [
        f"{forces.mean():.12g}" if forces.size else "",
        f"{forces.max():.12g}" if forces.size else "",
        terminal.size,
        f"{terminal.sum() / hz:.15g}",
        f"{terminal.max():.12g}" if terminal.size else "",
        last if here else "",
        f"{load[last]:.12g}" if here else "",
        i if i is not None else "",
        int(sig["peak_motor"][i]) if i is not None else "",
        int(np.count_nonzero(count)),
        int(count.sum()),
    ]


def _check(scores, rows):
    r = scores["ring"]
    w = scores["whole"]
    terminal = [row for row in rows if row[2]]
    last = [row for row in rows if row[5] != ""]
    require(
        sum(row[2] for row in terminal) == r["steps_20ms"]
        and len(last) == 1
        and last[0][5] == r["last_step"]
        and np.allclose(
            [
                sum(float(row[3]) for row in terminal),
                max(float(row[4]) for row in terminal),
                float(last[0][6]),
            ],
            [r["impulse_20ms_Ns"], r["peak_20ms_N"], r["last_N"]],
            rtol=1e-10,
            atol=1e-13,
        ),
        "terminal forces do not reconcile with the raw log",
    )
    require(
        sum(row[9] for row in rows) == w["excitation_jump_steps_gt_0_5"]
        and sum(row[10] for row in rows) == w["excitation_jumps_gt_0_5"],
        "command counts do not reconcile with the raw log",
    )


def _write(fp, trials):
    base = io.StringIO(newline="")
    motion_rows(base, trials)
    base.seek(0)
    src, dst = csv.reader(base), csv.writer(fp)
    header = next(src)
    require(
        len(set(header + list(EXTRA))) == len(header) + len(EXTRA), "duplicate columns"
    )
    dst.writerow(header + list(EXTRA))
    indices = [header.index(k) for k in ("hz", "interval_start_step", "step")]
    by_hz = {z["hz"]: z["signals"] for z in trials}
    rows = {hz: [] for hz in by_hz}
    for row in src:
        hz, start, last = (int(row[i]) for i in indices)
        extra = _measure(by_hz[hz], hz, start, last + 1)
        rows[hz].append(extra)
        dst.writerow(row + extra)
    for hz, sig in by_hz.items():
        _check(sig["scores"], rows[hz])


def main():
    trials = traces()
    with TemporaryDirectory(dir=DIR) as tmp:
        dest = Path(tmp) / "ripple_frames.csv"
        with dest.open("w", encoding="utf-8", newline="") as fp:
            _write(fp, trials)
        dest.replace(DIR / dest.name)


if __name__ == "__main__":
    main()
