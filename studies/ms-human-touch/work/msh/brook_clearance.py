"""Check Brook on Vale's exact aligned collision geometry and controls replay."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

if __package__:
    from . import brook_metrics as measure
    from . import vale_clearance
else:
    import brook_metrics as measure
    import vale_clearance

dot = vale_clearance.dot
segment_gap = vale_clearance.segment_gap


def _with_grasp(fn, pair):
    # Vale's original workers import vale.DIR locally. Scope that lookup to
    # the trace folder in this worker process. No file or model is modified.
    import vale

    with patch.object(vale, "DIR", pair[1].parent):
        return fn(pair)


def scan(pair):
    return _with_grasp(vale_clearance.scan, pair)


def integrate(pair):
    return _with_grasp(vale_clearance.integrate, pair)


def trials(folder):
    manifest = json.loads((folder / "verified_brook.json").read_text(encoding="utf-8"))
    rows = manifest["trials"]
    if (
        manifest["failures"]
        or sorted(r["hz"] for r in rows) != list(measure.RATES)
        or measure._sha(folder / "grasp.npz") != manifest["grasp_sha256"]
    ):
        raise ValueError("Need an intact verified Brook pair")
    for row in rows:
        a = row["audit"]
        b = a["brook"]
        if (
            row["failures"]
            or a["failures"]
            or b["failures"]
            or not a["balance"]["all_ten_clear"]
            or b["hz"] != row["hz"]
            or measure.failures(b["current"], b["baseline"])
        ):
            raise ValueError("Failed primary verification")
    return rows


def write_report(path, rows):
    with TemporaryDirectory(dir=path.parent) as tmp:
        out = Path(tmp) / path.name
        out.write_text(
            json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        out.replace(path)


def main():
    from brook import DIR
    from vale_skin import SHIFT_MM

    verified = trials(DIR)
    cases = [
        (r["hz"], DIR / f"accepted_{r['hz']}.npz", r["events"]["trace_sha256"])
        for r in verified
    ]
    with ProcessPoolExecutor(max_workers=4) as pool:
        replays = [pool.submit(integrate, case) for case in cases]
        result = list(pool.map(scan, cases))
        for trial, gap, replay in zip(verified, result, replays, strict=True):
            gap["control_replay"] = replay.result()
            gap["local_x_shift_mm"] = SHIFT_MM
            measure.validate_clearance(gap, trial, SHIFT_MM)
    write_report(DIR / "brook_clearance.json", result)


if __name__ == "__main__":
    main()
