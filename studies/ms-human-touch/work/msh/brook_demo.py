"""Brook replay with the same-clock Vale comparison.

Only the camera path is interpolated. The hand and roll use native states and
the comparison panels integrate all native samples, including inter-frame
events. Peak cumulative slip is a maximum over ten per-digit integrals.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg as ff
import mujoco as mj
import numpy as np
from alternate_demo import _cameras, _phase
from balance_audit import LIMITS as MOTION_LIMITS
from balance_demo import _attach, _label, _validated, _verify
from brook_metrics import (
    CUTOFF_HZ,
    LIMITS,
    MOTORS,
    ORDER,
    PAD_S,
    RING_CEILING_N,
    RING_FIELDS,
    aligned_reference,
    cold_failures,
    cross_check,
    failures,
    highpass,
    jerk_failures,
    jerk_limits,
    reference,
    reversals,
    validate_clearance,
    validate_contact,
)
from demo import BG, GRID, MUTED, PANEL, TEAL, WHITE, put
from haven_demo import _touch
from haven_demo import _view as _stock_view
from lift_plan import BASE, CENTER
from PIL import Image, ImageDraw
from ripple_demo import _signals as _measured
from scipy.ndimage import gaussian_filter1d
from silk_demo import _contacts, _digest
from soft_demo import _read, step_at, timeline
from transfer_demo import (
    BACK,
    BLUE,
    MAIN,
    SIM_HZ,
    SIZE,
    TOP,
    _gap_label,
    _plate,
    _render,
    _value,
    require,
)

DIR = BASE.parent / "brook"
PREVIOUS = BASE.parent / "vale"
NAME = "MS_Human_Brook"
X0, X1 = 64, 574
Y0, Y1 = 62, 183
PITCH = 615

LINE = "#a2b4cd"


def _view(half):
    """Use exactly the proximal capsules from the second dynamics check."""
    from vale_skin import SHIFT_MM, aligned, place_skin

    doc = json.loads((DIR / "verified_brook.json").read_text(encoding="utf-8"))
    gaps = json.loads((DIR / "brook_clearance.json").read_text(encoding="utf-8"))
    contacts = json.loads((DIR / "brook_contact.json").read_text(encoding="utf-8"))
    require(
        not doc["failures"] and sorted(r["hz"] for r in doc["trials"]) == [2000, 4000],
        "missing accepted skin clocks",
    )
    for trial, gap, contact in zip(doc["trials"], gaps, contacts, strict=True):
        require(
            not trial["failures"] and not trial["audit"]["failures"],
            "failed primary replay",
        )
        validate_clearance(gap, trial, SHIFT_MM)
        validate_contact(contact, trial, SHIFT_MM)
        _, prior = aligned_reference(reference(trial["hz"]), SHIFT_MM)
        require(not cold_failures(contact, prior), "aligned slip comparison failed")
    with aligned():
        return place_skin(_stock_view(half))


def _integration(current):
    doc = json.loads((DIR / "verified_brook.json").read_text(encoding="utf-8-sig"))
    require(
        doc["assumptions"]["active_motor_indices"] == MOTORS.tolist()
        and doc["assumptions"]["unloading"] == "[reshift, rewithdraw)"
        and doc["limits"]["excitation_highpass_Hz"] == CUTOFF_HZ == 50.0
        and doc["limits"]["excitation_filter_order"] == ORDER
        and doc["limits"]["excitation_even_padding_s"] == PAD_S
        and doc["limits"]["ring_window_s"] == 0.020
        and doc["limits"]["ring_ceiling_N"] == RING_CEILING_N
        and np.array_equal(doc["limits"]["roll_center_m"], CENTER)
        and doc["limits"]["strict_decrease_vs_vale"]
        == {k: list(v) for k, v in LIMITS["strict_decrease_vs_vale"].items()}
        and np.array_equal(
            doc["limits"]["small_reversal_step_range"],
            LIMITS["small_reversal_step_range"],
        ),
        "wrong motor channels or high-pass configuration",
    )
    # Local uninterrupted runs take precedence over any resumed search.
    # Do not publish a video from an older audit if a new pair is pending.
    pending = DIR / "settled"
    if doc["source"] == "candidate_replay" and pending.exists():
        for trial in doc["trials"]:
            path = pending / f"candidate_{trial['hz']}.npz"
            require(
                path.is_file() and _digest(path) == trial["events"]["candidate_sha256"],
                "Pending audit for the uninterrupted controller run",
            )
    for path, key in [
        ("integration.json", "integration_sha256"),
        ("brook_review.json", "review_sha256"),
        ("grasp.npz", "grasp_sha256"),
    ]:
        require(_digest(DIR / path) == doc[key], "changed " + path)
    report = json.loads((DIR / "brook_review.json").read_text(encoding="utf-8-sig"))
    for hz, (_, audit, digest, _) in current.items():
        rec = audit["brook"]
        for label, side, checksum in (
            ("vale", "baseline", rec["baseline_sha256"]),
            ("brook", "current", digest),
        ):
            reviewed = report[label][str(hz)]
            require(
                reviewed["trace_sha256"] == checksum
                and reviewed["smoothness"] == rec[side],
                "independent review disagrees with the scores",
            )
            geom = rec["geometry"][side]
            require(
                0 <= geom["cold_max_err_N"] < 1e-6
                and all(
                    abs(geom["cold_" + k] - rec[side]["ring"][k]) < 1e-6
                    for k in RING_FIELDS
                )
                and rec[side]["ring"]["separation_step"]
                <= geom["positive_gap_step"]
                <= rec[side]["ring"]["separation_step"] + hz // 10,
                "unverified ring geometry or cold contact",
            )
        require(
            all(
                0.0 < rec["geometry"]["current"]["cold_" + k] < RING_CEILING_N
                for k in RING_FIELDS
            ),
            "unverified terminal load",
        )
    checks = json.loads((DIR / "integration.json").read_text(encoding="utf-8-sig"))
    require(
        sorted(r["hz"] for r in checks["trials"]) == [2000, 4000]
        and 0 < checks["tolerance"] <= 1.0e-9,
        "missing paired replay",
    )
    for row in checks["trials"]:
        _, audit, digest, _ = current[row["hz"]]
        require(
            row["steps"] == audit["steps"]
            and row["trace_sha256"] == digest
            and row["resets"] == 0
            and not row["direct_hand_or_roll_torque"]
            and all(
                0.0 <= row["max_abs_" + key + "_error"] <= checks["tolerance"]
                for key in ("qpos", "qvel", "activation")
            ),
            "control replay missing or inconsistent",
        )


START = 14.570
WIDTH_MS = 100


def _window(filtered, hz):
    """Select an actuator by total energy, then a window on that actuator."""
    a, b = round(START * hz), len(filtered)
    n = WIDTH_MS * hz // 1000
    require(
        hz in (2000, 4000) and 0 <= a <= b - n and b <= len(filtered),
        "invalid release window",
    )
    power = np.square(filtered[a:b])
    j = int(power.sum(axis=0).argmax())
    windows = np.convolve(power[:, j], np.ones(n), mode="valid")
    require(
        np.isfinite(windows).all() and windows.max() > 0.0, "empty or invalid signal"
    )
    start = a + int(windows.argmax())
    return j, start, start + n


def _turns_per_tick(channels):
    # Credit opposite successive changes to the later tick. The first two
    # samples cannot complete a reversal. No comparisons across actuators.
    d = np.diff(channels, axis=0)
    amp = np.maximum(np.abs(d[:-1]), np.abs(d[1:]))
    mask = (d[1:] * d[:-1] < 0.0) & (amp > 1.0e-5) & (amp <= 0.01)
    return np.r_[0, 0, mask.sum(axis=1)]


def _left_jerk(v, hz):
    filtered = gaussian_filter1d(
        v[:, 62:84],
        hz * MOTION_LIMITS["velocity_filter_sigma_s"],
        axis=0,
        mode="nearest",
    )
    jerk = np.gradient(np.gradient(filtered, 1.0 / hz, axis=0), 1.0 / hz, axis=0)
    return np.sqrt(np.mean(np.square(jerk), axis=1))


def _signals(path, hz, data, audit, scores, window=None):
    cross_check(scores, audit, hz)
    _measured(path, hz, data, audit, scores)
    with np.load(path, allow_pickle=False) as f:
        v = f["slip_speed"][:, :, :5]
        ctrl = f["ctrl"]
        turns, amount = reversals(ctrl[:, MOTORS])
        counts = _turns_per_tick(ctrl[:, MOTORS])
        left = _left_jerk(data["v"] if "v" in data else f["v"], hz)
        radial = 1000 * np.linalg.norm(f["q"][:, -7:-5] - CENTER[:2], axis=1)
        filtered = np.abs(highpass(ctrl, hz))
        p95 = np.percentile(filtered, 95)
        if window is None:
            window = _window(filtered, hz)
        j, lo, hi = window
        data["signals"]["local_p95"] = float(np.percentile(filtered[lo:hi, j], 95))
        data["signals"]["window"] = window
        del ctrl, filtered
    whole = scores["whole"]
    require(
        turns == whole["small_reversals_count"]
        and amount == whole["small_reversals_retraced_sum"],
        "changed small-command reversals",
    )
    require(np.isfinite(v).all() and (v >= 0).all(), "invalid slip")
    slip = np.cumsum(v, axis=0) * (1000.0 / hz)
    require(
        np.allclose(
            slip[-1], scores["whole"]["digit_slip_mm"], rtol=1.0e-10, atol=1.0e-12
        ),
        "cumulative digit slip changed",
    )
    require(
        np.allclose(
            [p95, radial.max(), slip[-1].sum()],
            [
                whole["excitation_highpass_50Hz_abs_p95"],
                whole["roll_horizontal_max_offset_mm"],
                whole["sum_digit_slip_mm"],
            ],
            rtol=1.0e-9,
            atol=1.0e-12,
        ),
        "Brook display measures changed",
    )
    require(counts.sum() == turns, "incorrect tick allocation")
    lo, hi = data["signals"]["unload"]
    for name, part in [("whole", slice(None)), ("unloading", slice(lo, hi))]:
        require(
            np.isclose(
                np.sqrt(np.mean(np.square(left[part]))),
                scores[name]["jerk_left_rms"],
                rtol=1e-7,
                atol=1e-10,
            ),
            "left jerk differs from audit",
        )
    data["signals"]["turns"] = counts
    data["signals"]["jerk_left_rms"] = left
    data["signals"]["radial_mm"] = radial
    data["signals"]["slip_mm"] = slip


def traces():
    current = _validated(DIR, "brook")
    previous = _validated(PREVIOUS, "vale")
    _integration(current)
    from brook import verify_commands
    from vale import verify_commands as prior_envelope

    trials = []
    for hz in (2000, 4000):
        path, audit, _, half = current[hz]
        old, prev, digest, _ = previous[hz]
        rec = audit["brook"]
        require(
            rec["hz"] == hz
            and rec["baseline_sha256"] == digest
            and rec["failures"] == []
            and not failures(rec["current"], rec["baseline"])
            and rec["unloading_jerk_limits"] == jerk_limits(hz)
            and not jerk_failures(rec["current"], rec["unloading_jerk_limits"]),
            "unverified improvement over Vale",
        )
        with np.load(path, allow_pickle=False) as f:
            ctrl = f["ctrl"]
            require(
                verify_commands(ctrl, hz) == rec["slew_envelope"],
                "different excitation envelope",
            )
            if prior_envelope is not verify_commands:
                prior_envelope(ctrl, hz)
            del ctrl
        require(not cold_failures(audit, prev), "slip comparison failed on replay")
        z = _attach(_read(path, hz, half, audit), path, previous[hz])
        _contacts(z, audit)
        _contacts(z["previous"], prev)
        _signals(old, hz, z["previous"], prev, rec["baseline"])
        _signals(path, hz, z, audit, rec["current"], z["previous"]["signals"]["window"])
        require(
            abs(z["max_slip"] - z["signals"]["max_slip_mm"]) < 0.001, "slip mismatch"
        )
        # Use the same window as the plotted jerk and excitation metrics.
        z["windows"]["unloading"] = (z["reshift_start"], z["rewithdraw_start"])
        trials.append(z)
    require(
        min(z["t"][-1] for z in trials) > max(z["final_start"] for z in trials),
        "missing common final hold",
    )
    return trials


def _readings(p, trials):
    p.rounded_rectangle((1230, 0, 1855, 226), 14, PANEL)
    put(p, 1250, 23, "Vale   →   Brook", 20, WHITE, True)
    labels = (
        "左手加加速度 / rad/s³",
        "高频 RMS  × 1,000",
        "卷心最大水平偏移 / mm",
        "十指总滑移 / mm",
        "最大单指滑移 / mm",
        "双手加加速度 / rad/s³",
        "小幅指令反转 / 次",
    )
    for i, txt in enumerate(labels):
        put(p, 1250, 57 + 25 * i, txt, 17, MUTED)
    p.line((1248, 43, 1836, 43), GRID, 1)
    for x, z in zip((1530, 1737), trials):
        put(p, x, 23, f"{1000.0 / z['hz']:.2f} ms", 21, WHITE, True, "mm")
        data = []
        for frame in (z["previous"], z):
            sig = frame["signals"]
            w = sig["scores"]["whole"]
            data.append(
                (
                    f"{w['jerk_left_rms']:.4f}",
                    f"{w['excitation_hf_rms'] * 1000.0:.4f}",
                    f"{w['roll_horizontal_max_offset_mm']:.4f}",
                    f"{w['sum_digit_slip_mm']:.4f}",
                    f"{w['max_digit_slip_mm']:.4f}",
                    f"{w['jerk_both_rms']:.4f}",
                    f"{w['small_reversals_count']:,d}",
                )
            )
        for i, values in enumerate(zip(*data)):
            _label(
                p,
                x,
                57 + 25 * i,
                " → ".join(values),
                199,
                TEAL if i == 0 else BLUE if i == 1 else WHITE,
                19,
            )


def _series(data, hz, span, width):
    # Preserve every native sample. The energy-weighted average across
    # pixel columns must reproduce the unbinned full-trial RMS.
    sig = data["signals"]
    col = np.rint(width * data["t"] / span).astype(int)
    n = np.bincount(col)
    require(np.all(n > 0), "undersampled plot")
    require(hz in (2000, 4000), "unexpected plot clock")
    key = "jerk_left_rms" if hz == 2000 else "excitation_hf_rms"
    values = np.sqrt(np.bincount(col, weights=np.square(sig[key])) / n)
    whole = sig["scores"]["whole"]
    require(
        whole["hz"] == hz
        and np.isclose(
            np.sqrt(np.average(np.square(values), weights=n)),
            whole[key],
            rtol=1.0e-7,
            atol=1.0e-10,
        ),
        "graph differs from whole-trial RMS",
    )
    return values if hz == 2000 else 1000.0 * values


def _plot(p, z, end, x, title, color):
    curves = [_series(data, z["hz"], end, X1 - X0) for data in (z["previous"], z)]
    top = max(1.0, np.ceil(max(c.max() for c in curves) / 10.0) * 10)
    p.rounded_rectangle((x, 0, x + 604, 226), 14, PANEL)
    put(p, x + 18, 25, title, 20, WHITE, True)
    for dx, c, txt in [(425, LINE, "上版"), (515, color, "本版")]:
        p.line((x + dx, 25, x + dx + 24, 25), c, 4)
        put(p, x + dx + 31, 25, txt, 17, c, True)
    a, b = x + X0, x + X1
    for val in (0, top / 2, top):
        y = round(Y1 - (Y1 - Y0) * val / top)
        p.line((a, y, b, y), GRID, 1)
        put(p, a - 12, y, f"{val:g}", 17, MUTED, False, "rm")
    for frac in np.linspace(0.0, 1.0, 5):
        put(
            p,
            a + round(frac * (b - a)),
            207,
            f"{end * frac:.1f}s",
            16,
            MUTED,
            False,
            "mm",
        )
    for curve, c in zip(curves, (LINE, color)):
        heights = np.rint(Y1 - (Y1 - Y0) * curve / top).astype(int)
        p.line(
            [(a + i, y) for i, y in enumerate(heights.tolist())], c, 3, joint="curve"
        )
    return heights, color


def _panel(trials):
    end = max(d["t"][-1] for z in trials for d in (z, z["previous"]))
    block = Image.new("RGB", (1856, 227), BG)
    p = ImageDraw.Draw(block)
    left = _plot(p, trials[0], end, 0, "0.50 ms   左手加加速度 RMS  /  rad/s³", TEAL)
    hf = _plot(p, trials[1], end, PITCH, "0.25 ms   指令高频 RMS   × 1,000", BLUE)
    _readings(p, trials)
    return block, end, (left, hf)


def _playhead(p, now, end, plots):
    i = round((X1 - X0) * now / end)
    for k, (curve, color) in enumerate(plots):
        if i >= len(curve):
            continue
        x = 32 + PITCH * k + X0 + i
        y = 802 + int(curve[i])
        p.line((x, 802 + Y0 - 5, x, 802 + Y1 + 3), WHITE, 2)
        p.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color, outline=WHITE, width=2)


def compose(k, times, renderer, cfg, trials, cameras, segments):
    t = times[k]
    i, j = [step_at(z, t) for z in trials]
    primary, secondary = trials
    require(
        (primary["hz"], secondary["hz"]) == (2000, 4000),
        "incorrect camera clock labels",
    )
    _, d, _, _, opt = cfg
    frame = Image.new("RGB", SIZE, BG)
    p = ImageDraw.Draw(frame)
    title, right, left = _phase(primary, primary["t"][i])
    put(p, 32, 43, "MS-Human-700", 37, WHITE, True)
    put(p, 375, 43, "双手交替持卷与卸力", 32, WHITE, True)
    put(p, 763, 44, "两种步长   /   十指摩擦饱和  0 ms", 22, TEAL)
    put(
        p,
        1494,
        44,
        title,
        28,
        BLUE if t >= primary["return_start"] else TEAL,
        True,
        "rm",
    )
    put(p, 1887, 44, f"{t:.2f} / {times[-1]:.2f} s      1.0×", 24, WHITE, False, "rm")
    _touch(cfg, primary, i)
    opt.flags[mj.mjtVisFlag.mjVIS_TENDON] = False
    opt.geomgroup[4] = 1
    frame.paste(Image.fromarray(_render(renderer, d, opt, *cameras[0][k])), MAIN[:2])
    _touch(cfg, secondary, j)
    opt.flags[mj.mjtVisFlag.mjVIS_TENDON] = True
    pose = _render(renderer, d, opt, [0.17, 0.0, 1.268], 146, -12, 1.30)
    frame.paste(
        Image.fromarray(pose[12:-12]).resize(TOP[2:], Image.Resampling.LANCZOS), TOP[:2]
    )
    opt.geomgroup[4] = 0
    opt.flags[mj.mjtVisFlag.mjVIS_TENDON] = False
    reverse = _render(renderer, d, opt, *cameras[1][k])
    frame.paste(
        Image.fromarray(reverse[12:-12]).resize(BACK[2:], Image.Resampling.LANCZOS),
        BACK[:2],
    )
    _plate(
        p,
        51,
        106,
        "右手  ·  " + right + "    支撑力 " + _value(primary["support"][i, 0]),
        TEAL,
    )
    _plate(
        p,
        1231,
        106,
        "左手  ·  " + left + "    支撑力 " + _value(primary["support"][i, 1]),
        BLUE,
        "right",
    )
    ftag, ctag = ["  ·  末帧" if t > z["t"][-1] + 1.0e-9 else "" for z in trials]
    _plate(p, 640, 106, "正面  /  0.50 ms" + ftag, WHITE, "center")
    _plate(p, 1284, 103, "上身  /  0.25 ms" + ctag, WHITE)
    _plate(p, 1284, 459, "拇指侧  /  0.25 ms" + ctag, WHITE)
    _plate(p, 51, 728, "卷底净空   " + _gap_label(primary["gap"][i]) + " mm", WHITE)
    _plate(
        p, 1231, 728, "桌面支撑力   " + _value(primary["support"][i, 2]), WHITE, "right"
    )
    _plate(
        p,
        640,
        728,
        f"卷心水平偏移   {primary['signals']['radial_mm'][i]:.3f} mm",
        WHITE,
        "center",
    )
    block, span, plots = segments
    frame.paste(block, (32, 802))
    _playhead(p, t, span, plots)
    put(
        p,
        33,
        1053,
        "触觉仿真   /   躯干固定，手指肌肉驱动。曲线按时间列计算均方根，表中为全程指标。",
        19,
        MUTED,
    )
    put(
        p,
        1887,
        1053,
        "高频 RMS 来自 76 路兴奋指令经 50 Hz 高通滤波后的信号。卷心偏移相对于固定目标点。",
        19,
        MUTED,
        False,
        "rm",
    )
    return frame


def main(preview=False):
    trials = traces()
    primary = trials[0]
    times = timeline(trials)
    cfg = _view(primary["half"])
    chart = _panel(trials)
    cameras = [
        _cameras(cfg, z, np.minimum(times, z["t"][-1]), j == 0)
        for j, z in enumerate(trials)
    ]
    with mj.Renderer(cfg[0], MAIN[3], MAIN[2], max_geom=6500) as renderer:

        def at(k):
            return compose(k, times, renderer, cfg, trials, cameras, chart)

        if preview:
            stamps = [
                0.0,
                (primary["grip"] + primary["lift_start"]) * 0.5,
                np.mean(primary["windows"]["lift"]),
                primary["shift_start"],
                primary["solo_start"],
                primary["return_start"],
                np.mean(primary["windows"]["receive"]),
                (primary["reshift_start"] + primary["rerelease_start"]) * 0.5,
                primary["signals"]["scores"]["ring"]["last_s"],
                times[-1],
            ]
            shots = [
                np.asarray(
                    at(np.argmin(abs(times - t))).resize(
                        (864, 486), Image.Resampling.LANCZOS
                    )
                )
                for t in stamps
            ]
            out = DIR / (NAME + "_preview.jpg")
            Image.fromarray(
                np.vstack(
                    [np.hstack(shots[i : i + 2]) for i in range(0, len(shots), 2)]
                )
            ).save(out, quality=94, subsampling=0)
            print(out.name)
            return
        with TemporaryDirectory(dir=DIR) as tmp:
            movie = Path(tmp) / (NAME + ".mp4")
            cover = movie.with_suffix(".jpg")
            still = int(
                np.argmin(
                    abs(
                        times
                        - (primary["reshift_start"] + primary["rerelease_start"]) * 0.5
                    )
                )
            )
            writer = ff.write_frames(
                str(movie),
                SIZE,
                fps=SIM_HZ,
                codec="libx264",
                pix_fmt_out="yuv420p",
                macro_block_size=1,
                quality=None,
                output_params=["-crf", "16", "-movflags", "+faststart", "-an"],
            )
            next(writer)
            try:
                for k in range(len(times)):
                    frame = at(k)
                    if k == still:
                        frame.save(cover, quality=95, subsampling=0)
                    writer.send(frame.tobytes())
                    if k % 50 == 0:
                        print(k, "/", len(times), flush=True)
            finally:
                writer.close()
            _verify(movie, len(times))
            movie.replace(DIR / movie.name)
            cover.replace(DIR / cover.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    main(parser.parse_args().preview)
