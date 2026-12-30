"""Haven replay with the same-clock Ripple comparison.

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
from alternate_demo import _cameras, _graphics, _phase
from balance_demo import _attach, _label, _validated, _verify
from demo import BG, GRID, MUTED, PANEL, TEAL, WHITE, put
from haven_metrics import (
    CUTOFF_HZ,
    MOTORS,
    ORDER,
    PAD_S,
    RING_CEILING_N,
    RING_FIELDS,
    cross_check,
    failures,
    jerk_failures,
    jerk_limits,
    reversals,
)
from lift_plan import BASE
from PIL import Image, ImageDraw
from ripple_demo import _integration as _ripple_integration
from ripple_demo import _signals as _measured
from silk_demo import _contacts, _curve, _digest, _playhead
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

DIR = BASE.parent / "haven"
PREVIOUS = BASE.parent / "ripple"
NAME = "MS_Human_Haven"
X0, X1 = 64, 574
Y0, Y1 = 62, 183
PITCH = 615

LINE = "#a2b4cd"


def _integration(current):
    doc = json.loads((DIR / "verified_haven.json").read_text(encoding="utf-8-sig"))
    require(
        doc["assumptions"]["active_motor_indices"] == MOTORS.tolist()
        and doc["assumptions"]["unloading"] == "[reshift, rewithdraw)"
        and doc["limits"]["excitation_highpass_Hz"] == CUTOFF_HZ == 50.0
        and doc["limits"]["excitation_filter_order"] == ORDER
        and doc["limits"]["excitation_even_padding_s"] == PAD_S
        and doc["limits"]["ring_window_s"] == 0.020
        and doc["limits"]["ring_ceiling_N"] == RING_CEILING_N,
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
        ("haven_review.json", "review_sha256"),
        ("grasp.npz", "grasp_sha256"),
    ]:
        require(_digest(DIR / path) == doc[key], "changed " + path)
    report = json.loads((DIR / "haven_review.json").read_text(encoding="utf-8-sig"))
    for hz, (_, audit, digest, _) in current.items():
        rec = audit["haven"]
        for label, side, checksum in (
            ("ripple", "baseline", rec["baseline_sha256"]),
            ("haven", "current", digest),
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


def _signals(path, hz, data, audit, scores):
    cross_check(scores, audit, hz)
    _measured(path, hz, data, audit, scores)
    with np.load(path, allow_pickle=False) as f:
        v = f["slip_speed"][:, :, :5]
        turns, amount = reversals(f["ctrl"][:, MOTORS])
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
    data["signals"]["slip_mm"] = slip


def traces():
    current = _validated(DIR, "haven")
    previous = _validated(PREVIOUS, "ripple")
    _ripple_integration(previous)
    _integration(current)
    from haven import verify_commands
    from ripple import verify_commands as ripple_envelope

    trials = []
    for hz in (4000, 2000):
        path, audit, _, half = current[hz]
        old, prev, digest, _ = previous[hz]
        rec = audit["haven"]
        require(
            rec["hz"] == hz
            and rec["baseline_sha256"] == digest
            and rec["failures"] == []
            and not failures(rec["current"], rec["baseline"])
            and rec["unloading_jerk_limits"] == jerk_limits(hz)
            and not jerk_failures(rec["current"], rec["unloading_jerk_limits"]),
            "unverified improvement over Ripple",
        )
        with np.load(path, allow_pickle=False) as f:
            ctrl = f["ctrl"]
            require(
                verify_commands(ctrl, hz) == rec["slew_envelope"],
                "different excitation envelope",
            )
            ripple_envelope(ctrl, hz)
            del ctrl
        if hz == 2000:
            require(
                max(audit["max_slip_mm"]) < max(prev["max_slip_mm"]),
                "slip comparison failed on replay",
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


def _graph(p, fine, end, x, key, title, scale, color):
    curves = [_curve(data, key, end, scale) for data in (fine["previous"], fine)]
    top = max(1.0, np.ceil(max(c.max() for c in curves)))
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
    for val in (0, top / 2, top):
        y = round(Y1 - (Y1 - Y0) * val / top)
        p.line((x0, y, x1, y), GRID, 1)
        put(p, x0 - 12, y, f"{val:g}", 17, MUTED, False, "rm")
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
    put(p, 1250, 23, "Ripple   →   Haven", 20, WHITE, True)
    labels = (
        "全程高频  × 1,000",
        "卸力高频  × 1,000",
        "全程加加速度 / rad/s³",
        "卸力加加速度 / rad/s³",
        "最大单指滑移  /  mm",
        "全程指令单步峰值",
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
                    f"{w['excitation_hf_rms'] * 1000.0:.3f}",
                    f"{u['excitation_hf_rms'] * 1000.0:.3f}",
                    f"{w['jerk_both_rms']:.3f}",
                    f"{u['jerk_both_rms']:.3f}",
                    f"{w['max_digit_slip_mm']:.4f}",
                    f"{w['excitation_peak_change']:.4f}",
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
    hf = _graph(
        p, fine, end, 0, "excitation_hf_rms", "兴奋指令高频 RMS   × 1,000", 1000.0, TEAL
    )
    jerk = _graph(
        p, fine, end, PITCH, "jerk_both_rms", "双手加加速度 RMS   /   rad/s³", 1.0, BLUE
    )
    _readings(p, trials)
    return block, end, (hf, jerk)


def _view(half):
    cfg = _graphics(half)
    m, _, _, _, opt = cfg
    m.vis.quality.shadowsize = 3072
    m.vis.map.znear = 0.006
    # Skin and bones keep their original geometry. Hide the overlaid
    # muscle paths in the main camera so the contact area stays visible.
    opt.flags[mj.mjtVisFlag.mjVIS_TENDON] = False
    opt.geomgroup[4] = 1
    m.geom_rgba[m.geom_group == 1] = [0.54, 0.72, 0.82, 0.86]
    return cfg


def _touch(cfg, z, i):
    _state(cfg, z, i)
    m, _, ids, _, _ = cfg
    pressure = np.sqrt(np.clip(z["fb"][i, :, :5] / 2.0, 0.0, 1.0))[:, :, None]
    base = np.array([0.55, 0.73, 0.82, 0.88])
    loaded = np.array([[0.08, 0.81, 0.68, 1.0], [0.20, 0.58, 0.98, 1.0]])[:, None, :]
    m.geom_rgba[ids[:, 2::3]] = base + pressure * (loaded - base)


def compose(k, times, renderer, cfg, trials, cameras, segments):
    t = times[k]
    i, j = [step_at(z, t) for z in trials]
    fine, coarse = trials
    _, d, _, _, opt = cfg
    frame = Image.new("RGB", SIZE, BG)
    p = ImageDraw.Draw(frame)
    title, right, left = _phase(fine, fine["t"][i])
    put(p, 32, 43, "MS-Human-700", 37, WHITE, True)
    put(p, 375, 43, "双手交替持卷与卸力", 32, WHITE, True)
    put(p, 763, 44, "两种步长   /   十指摩擦饱和  0 ms", 22, TEAL)
    put(p, 1494, 44, title, 28, BLUE if t >= fine["return_start"] else TEAL, True, "rm")
    put(p, 1887, 44, f"{t:.2f} / {times[-1]:.2f} s      1.0×", 24, WHITE, False, "rm")
    _touch(cfg, fine, i)
    opt.flags[mj.mjtVisFlag.mjVIS_TENDON] = False
    opt.geomgroup[4] = 1
    frame.paste(Image.fromarray(_render(renderer, d, opt, *cameras[0][k])), MAIN[:2])
    _touch(cfg, coarse, j)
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
    _plate(
        p,
        640,
        728,
        f"单指最大累计滑移   {fine['slip'][i].max():.3f} mm",
        WHITE,
        "center",
    )
    block, span, plots = segments
    frame.paste(block, (32, 802))
    _playhead(p, fine["t"][i], span, plots)
    put(
        p,
        33,
        1053,
        "触觉仿真   /   躯干固定，手指肌肉驱动。曲线取 0.25 ms 原始采样逐列计算 RMS，底纹为右手卸力。",
        19,
        MUTED,
    )
    put(
        p,
        1887,
        1053,
        "高频为 76 路兴奋指令经 50 Hz 高通后的 RMS。滑移按每指累计，再取十指最大值。",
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
    cfg = _view(fine["half"])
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
                fine["signals"]["scores"]["ring"]["last_s"],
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
