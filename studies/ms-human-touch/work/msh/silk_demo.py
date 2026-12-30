"""Render the MS-Human-700 handoff only after both Silk clocks pass.

The time axis is physical. Each line segment represents RMS over the native
samples in one pixel column of the fine run. Table values use the entire
indicated interval on the printed clock and the corresponding Balance run.
"""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg as ff
import mujoco as mj
import numpy as np
from alternate_demo import _cameras, _graphics, _phase
from balance_audit import DIGITS, LIMITS, SIDES, compare
from balance_demo import _attach, _label, _validated, _verify
from demo import BG, GRID, MUTED, PANEL, TEAL, WHITE, put
from lift_plan import BASE
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d
from shared_demo import LINE, _percent
from silk_metrics import (
    CUTOFF_HZ,
    MOTORS,
    ORDER,
    PAD_S,
    cross_check,
    failures,
    highpass,
)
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
    _state,
    _value,
    require,
)

DIR = BASE.parent / "silk"
PREVIOUS = BASE.parent / "balance"
NAME = "MS_Human_Silk"
X0, X1 = 64, 574
Y0, Y1 = 62, 183
PITCH = 615
RMS_KEYS = ("jerk_right_rms", "jerk_both_rms", "excitation_hf_rms")


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _integration(current):
    doc = json.loads((DIR / "verified_silk.json").read_text(encoding="utf-8-sig"))
    require(
        doc["assumptions"]["active_motor_indices"] == MOTORS.tolist()
        and doc["assumptions"]["unloading"] == "[reshift, rewithdraw)"
        and doc["limits"]["excitation_highpass_Hz"] == CUTOFF_HZ == 50.0
        and doc["limits"]["excitation_filter_order"] == ORDER
        and doc["limits"]["excitation_even_padding_s"] == PAD_S,
        "wrong motor channels or high-pass configuration",
    )
    # Local uninterrupted runs take precedence over any resumed search.
    # Do not publish a video from an older audit if a new pair is pending.
    if doc["source"] == "candidate_replay" and (DIR / "refined").exists():
        for trial in doc["trials"]:
            path = DIR / "refined" / f"candidate_{trial['hz']}.npz"
            require(
                path.is_file() and _digest(path) == trial["events"]["candidate_sha256"],
                "Pending audit for the uninterrupted controller run",
            )
    for path, key in [
        ("integration.json", "integration_sha256"),
        ("silk_review.json", "review_sha256"),
        ("grasp.npz", "grasp_sha256"),
    ]:
        require(_digest(DIR / path) == doc[key], "changed " + path)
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


def _contacts(data, audit):
    report = audit["balance"]
    decision = compare(report["current"], report["baseline"])
    require(
        report["hand_order"] == list(SIDES)
        and report["digits"] == list(DIGITS)
        and decision["all_ten_clear"]
        and decision["stage_improved"]
        and report["all_ten_clear"]
        and report["stage_improved"]
        and not report["inherited_failures"]
        and not report["strict_failures"]
        and not report["improvement_failures"]
        and not data["saturated"].any(),
        "invalid ten-finger comparison",
    )
    log = report["current"]["logged_whole"]
    require(
        np.array_equal(data["live"].sum(axis=0), log["contact_steps"])
        and np.array_equal(data["counts"], log["saturated_steps"]),
        "contact count changed after audit",
    )


def _rms(x, axis=None):
    return np.sqrt(np.mean(np.square(x), axis=axis))


def _signals(path, hz, data, audit, scores):
    """Calculate curves from the controller log. Filter before splitting windows."""
    n = len(data["t"])
    cross_check(scores, audit, hz)
    require(n == audit["steps"] and audit["balance"]["hz"] == hz, "wrong trace length")
    with np.load(path, allow_pickle=False) as f:
        velocity = data["v"] if "v" in data else f["v"]
        controls = f["ctrl"]
    v = gaussian_filter1d(
        velocity[:, np.r_[20:42, 62:84]],
        hz * LIMITS["velocity_filter_sigma_s"],
        axis=0,
        mode="nearest",
    )
    jerk = np.gradient(np.gradient(v, 1.0 / hz, axis=0), 1.0 / hz, axis=0)
    hf = highpass(controls, hz)
    require(
        hf.shape == (n, 76) and np.isfinite(hf).all(), "invalid excitation channels"
    )
    commands = controls[:, MOTORS]
    change = np.abs(np.diff(commands, axis=0, prepend=commands[:1]))
    signals = {
        "jerk_right_rms": _rms(jerk[:, :22], 1),
        "jerk_both_rms": _rms(jerk, 1),
        "excitation_hf_rms": _rms(hf, 1),
        "excitation_peak_change": change.max(1),
    }
    events = audit["events_s"]
    lo, hi = (round(events[k] * hz) for k in ("reshift", "rewithdraw"))
    require(0 < lo < hi < n, "missing release")
    for key, sl in [("whole", slice(0, n)), ("unloading", slice(lo, hi))]:
        measured = {k: _rms(signals[k][sl]) for k in RMS_KEYS}
        measured.update(
            excitation_peak_change=change[sl].max(),
            excitation_tv=change[sl].sum(0).max(),
            jerk_right_peak=np.abs(jerk[sl, :22]).max(),
            jerk_both_peak=np.abs(jerk[sl]).max(),
        )
        for field, value in measured.items():
            require(
                np.isclose(scores[key][field], value, rtol=1.0e-7, atol=1.0e-10),
                f"plot differs from {key} {field} at {hz} Hz",
            )
    signals["unload"] = (lo, hi)
    signals["scores"] = scores
    signals["max_slip_mm"] = max(audit["max_slip_mm"])
    data["signals"] = signals


def traces():
    current = _validated(DIR, "silk")
    previous = _validated(PREVIOUS, "balance")
    _integration(current)
    trials = []
    for hz in (4000, 2000):
        path, audit, _, half = current[hz]
        old, prev, digest, _ = previous[hz]
        rec = audit["silk"]
        require(
            rec["hz"] == hz
            and rec["baseline_sha256"] == digest
            and rec["failures"] == []
            and not failures(rec["current"], rec["baseline"]),
            "unverified improvement over Balance",
        )
        z = _attach(_read(path, hz, half, audit), path, previous[hz])
        _contacts(z, audit)
        _contacts(z["previous"], prev)
        _signals(path, hz, z, audit, rec["current"])
        _signals(old, hz, z["previous"], prev, rec["baseline"])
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


def _curve(data, key, end, scale):
    # Retain native-step energy. Render no samples past the end of each run.
    col = np.rint((X1 - X0) * data["t"] / end).astype(int)
    n = np.bincount(col)
    require(np.all(n > 0), "undersampled graph")
    sums = np.bincount(col, weights=np.square(data["signals"][key]))
    return scale * np.sqrt(sums / n)


def _graph(p, fine, end, x, key, title, scale, color):
    curves = [_curve(data, key, end, scale) for data in (fine["previous"], fine)]
    top = max(10, 10 * int(np.ceil(max(c.max() for c in curves) / 10)))
    p.rounded_rectangle((x, 0, x + 604, 226), 14, PANEL)
    put(p, x + 18, 25, title, 21, WHITE, True)
    for dx, c, txt in [(425, LINE, "上版"), (515, color, "本版")]:
        p.line((x + dx, 25, x + dx + 24, 25), c, 4)
        put(p, x + dx + 31, 25, txt, 17, c, True)
    x0, x1 = x + X0, x + X1
    shade = [
        x0 + round((X1 - X0) * fine[k] / end)
        for k in ("reshift_start", "rewithdraw_start")
    ]
    p.rectangle((shade[0], Y0 - 3, shade[1], Y1), fill="#2a4e62")
    for val in (0, top // 2, top):
        y = round(Y1 - (Y1 - Y0) * val / top)
        p.line((x0, y, x1, y), GRID, 1)
        put(p, x0 - 12, y, str(val), 17, MUTED, False, "rm")
    for frac in np.linspace(0.0, 1.0, 5):
        xx = x0 + round(frac * (X1 - X0))
        put(p, xx, 207, f"{end * frac:.1f}s", 16, MUTED, False, "mm")
    for curve, c in zip(curves, (LINE, color)):
        heights = np.rint(Y1 - (Y1 - Y0) * curve / top).astype(int)
        p.line(
            [(x0 + i, y) for i, y in enumerate(heights.tolist())], c, 3, joint="curve"
        )
    return heights, color


def _readings(p, trials):
    p.rounded_rectangle((1230, 0, 1855, 226), 14, PANEL)
    put(p, 1250, 23, "上版  →  本版", 20, WHITE, True)
    labels = (
        "卸力双手  /  rad/s³",
        "卸力右手  /  rad/s³",
        "卸力高频  × 1,000",
        "全程高频  × 1,000",
        "全程总变差",
        "最大单指滑移  /  mm",
    )
    for i, txt in enumerate(labels):
        put(p, 1250, 60 + 29 * i, txt, 17, MUTED)
    p.line((1248, 43, 1836, 43), GRID, 1)
    for x, z in zip((1530, 1737), trials):
        put(p, x, 23, f"{1000.0 / z['hz']:.2f} ms", 21, WHITE, True, "mm")
        data = []
        for frame in (z["previous"], z):
            sig = frame["signals"]
            u, w = (sig["scores"][phase] for phase in ("unloading", "whole"))
            data.append(
                (
                    f"{u['jerk_both_rms']:.2f}",
                    f"{u['jerk_right_rms']:.2f}",
                    f"{1000 * u['excitation_hf_rms']:.2f}",
                    f"{1000 * w['excitation_hf_rms']:.2f}",
                    f"{w['excitation_tv']:.2f}",
                    f"{sig['max_slip_mm']:.3f}",
                )
            )
        for i, values in enumerate(zip(*data)):
            _label(
                p,
                x,
                60 + 29 * i,
                " → ".join(values),
                199,
                TEAL if i < 2 else BLUE if i < 4 else WHITE,
                19,
            )


def _panel(trials):
    fine = trials[0]
    end = max(fine["t"][-1], fine["previous"]["t"][-1])
    block = Image.new("RGB", (1856, 227), BG)
    p = ImageDraw.Draw(block)
    jerk = _graph(
        p, fine, end, 0, "jerk_right_rms", "右手各指加加速度  /  rad/s³", 1.0, TEAL
    )
    hf = _graph(
        p,
        fine,
        end,
        PITCH,
        "excitation_hf_rms",
        "肌肉兴奋指令高频分量  × 1,000",
        1000.0,
        BLUE,
    )
    _readings(p, trials)
    return block, end, (jerk, hf)


def _playhead(p, now, end, plots):
    i = round((X1 - X0) * now / end)
    for k, (curve, color) in enumerate(plots):
        x = 32 + PITCH * k + X0 + i
        y = 802 + int(curve[i])
        p.line((x, 802 + Y0 - 5, x, 802 + Y1 + 3), WHITE, 2)
        p.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color, outline=WHITE, width=2)


def compose(k, times, renderer, cfg, trials, cameras, segments):
    t = times[k]
    i, j = [step_at(z, t) for z in trials]
    fine, coarse = trials
    _, d, _, _, opt = cfg
    frame = Image.new("RGB", SIZE, BG)
    p = ImageDraw.Draw(frame)
    title, right, left = _phase(fine, fine["t"][i])
    put(p, 32, 43, "MS-Human-700", 37, WHITE, True)
    put(p, 375, 43, "双手交接与右手卸力", 32, WHITE, True)
    put(p, 763, 44, "两种步长   /   十指摩擦饱和  0 ms", 22, TEAL)
    put(p, 1494, 44, title, 28, BLUE if t >= fine["return_start"] else TEAL, True, "rm")
    put(p, 1887, 44, f"{t:.2f} / {times[-1]:.2f} s      1.0×", 24, WHITE, False, "rm")
    _state(cfg, fine, i)
    opt.geomgroup[4] = 1
    frame.paste(Image.fromarray(_render(renderer, d, opt, *cameras[0][k])), MAIN[:2])
    _state(cfg, coarse, j)
    pose = _render(renderer, d, opt, [0.17, 0.0, 1.268], 146, -12, 1.30)
    frame.paste(
        Image.fromarray(pose[12:-12]).resize(TOP[2:], Image.Resampling.LANCZOS), TOP[:2]
    )
    opt.geomgroup[4] = 0
    reverse = _render(renderer, d, opt, *cameras[1][k])
    frame.paste(
        Image.fromarray(reverse[12:-12]).resize(BACK[2:], Image.Resampling.LANCZOS),
        BACK[:2],
    )
    _plate(
        p,
        51,
        106,
        "右手  ·  " + right + "    支撑力 " + _value(fine["support"][i, 0]),
        TEAL,
    )
    _plate(
        p,
        1231,
        106,
        "左手  ·  " + left + "    支撑力 " + _value(fine["support"][i, 1]),
        BLUE,
        "right",
    )
    ftag, ctag = ["  ·  末帧" if t > z["t"][-1] + 1.0e-9 else "" for z in trials]
    _plate(p, 640, 106, "正面  /  0.25 ms" + ftag, WHITE, "center")
    _plate(p, 1284, 103, "上身  /  0.50 ms" + ctag, WHITE)
    _plate(p, 1284, 459, "拇指侧  /  0.50 ms" + ctag, WHITE)
    _plate(p, 51, 728, "卷底净空   " + _gap_label(fine["gap"][i]) + " mm", WHITE)
    _plate(
        p, 1231, 728, "桌面支撑力   " + _value(fine["support"][i, 2]), WHITE, "right"
    )
    usage = fine["usage"][i]
    high = np.nanmax(usage) if np.isfinite(usage).any() else np.nan
    _plate(p, 640, 728, "十指最高摩擦利用率   " + _percent(high), LINE, "center")
    block, span, plots = segments
    frame.paste(block, (32, 802))
    _playhead(p, fine["t"][i], span, plots)
    put(
        p,
        33,
        1053,
        "仿真   /   躯干固定，触觉反馈，手指肌肉驱动。曲线取 0.25 ms 仿真，蓝色底纹标出右手卸力。",
        19,
        MUTED,
    )
    put(
        p,
        1887,
        1053,
        "加加速度与高频分量均取 RMS。高频采用 50 Hz 高通滤波，总变差取 76 路兴奋指令中的最大值。",
        19,
        MUTED,
        False,
        "rm",
    )
    return frame


def main(preview=False):
    trials = traces()
    fine = trials[0]
    times = timeline(trials)
    cfg = _graphics(fine["half"])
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
                (fine["grip"] + fine["lift_start"]) * 0.5,
                np.mean(fine["windows"]["lift"]),
                fine["shift_start"],
                fine["solo_start"],
                fine["return_start"],
                np.mean(fine["windows"]["receive"]),
                (fine["reshift_start"] + fine["rerelease_start"]) * 0.5,
                fine["rewithdraw_start"],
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
                    abs(times - (fine["reshift_start"] + fine["rerelease_start"]) * 0.5)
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
