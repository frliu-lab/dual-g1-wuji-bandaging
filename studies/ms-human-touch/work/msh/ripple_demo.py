"""Render the full Ripple handoff and verified Silk reference metrics.

The fine-step plots take the native sample maximum in each pixel column.
Excitation is the absolute change from the previous sample, maximized over
the active channels. The summary gives values for both clocks separately.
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
from lift_plan import BASE
from PIL import Image, ImageDraw
from ripple_metrics import (
    CHECKS,
    CUTOFF_HZ,
    MOTORS,
    ORDER,
    PAD_S,
    cross_check,
    failures,
    jerk_failures,
    jerk_limits,
    ring,
)
from silk_demo import _contacts, _digest, _playhead
from silk_demo import _integration as _silk_integration
from silk_demo import _signals as _kinetics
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

DIR = BASE.parent / "ripple"
PREVIOUS = BASE.parent / "silk"
NAME = "MS_Human_Ripple"
X0, X1 = 64, 574
Y0, Y1 = 62, 183
PITCH = 615
AMBER = "#ffc672"
LINE = "#a2b4cd"


def _integration(current):
    doc = json.loads((DIR / "verified_ripple.json").read_text(encoding="utf-8-sig"))
    require(
        doc["assumptions"]["active_motor_indices"] == MOTORS.tolist()
        and doc["assumptions"]["unloading"] == "[reshift, rewithdraw)"
        and doc["limits"]["excitation_highpass_Hz"] == CUTOFF_HZ == 50.0
        and doc["limits"]["excitation_filter_order"] == ORDER
        and doc["limits"]["excitation_even_padding_s"] == PAD_S
        and doc["limits"]["ring_window_s"] == 0.020,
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
        ("ripple_review.json", "review_sha256"),
        ("grasp.npz", "grasp_sha256"),
    ]:
        require(_digest(DIR / path) == doc[key], "changed " + path)
    report = json.loads((DIR / "ripple_review.json").read_text(encoding="utf-8-sig"))
    for hz, (_, audit, digest, _) in current.items():
        rec = audit["ripple"]
        for label, side, checksum in (
            ("silk", "baseline", rec["baseline_sha256"]),
            ("ripple", "current", digest),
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
                    for k in CHECKS["ring"]
                )
                and rec[side]["ring"]["separation_step"]
                <= geom["positive_gap_step"]
                <= rec[side]["ring"]["separation_step"] + hz // 10,
                "unverified ring geometry or cold contact",
            )
        require(
            all(
                rec["geometry"]["current"]["cold_" + k]
                < rec["geometry"]["baseline"]["cold_" + k]
                for k in CHECKS["ring"]
            ),
            "cold release did not improve",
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
    _kinetics(path, hz, data, audit, scores)
    sig = data["signals"]
    lo, hi = sig["unload"]
    with np.load(path, allow_pickle=False) as f:
        raw = data["raw"] if "raw" in data else f["raw"]
        load = raw[:, 0, 3].copy()
        motors = f["ctrl"][:, MOTORS]
    require(ring(load, hz, lo, hi) == scores["ring"], "terminal ring load changed")
    change = np.abs(np.diff(motors, axis=0, prepend=motors[:1]))
    require(
        np.array_equal(change.max(1), sig["excitation_peak_change"])
        and scores["whole"]["initial_peak_from_zero"] == np.abs(motors[0]).max(),
        "command mismatch",
    )
    jumps = (change > 0.5).sum(axis=1)
    for name, segment in (("whole", slice(None)), ("unloading", slice(lo, hi))):
        require(
            int(jumps[segment].sum()) == scores[name]["excitation_jumps_gt_0_5"]
            and int((jumps[segment] > 0).sum())
            == scores[name]["excitation_jump_steps_gt_0_5"],
            "jump count changed",
        )
    sig.update(ring_load=load, peak_motor=MOTORS[change.argmax(1)], jump_count=jumps)


def traces():
    current = _validated(DIR, "ripple")
    previous = _validated(PREVIOUS, "silk")
    _silk_integration(previous)
    _integration(current)
    trials = []
    for hz in (4000, 2000):
        path, audit, _, half = current[hz]
        old, prev, digest, _ = previous[hz]
        rec = audit["ripple"]
        require(
            rec["hz"] == hz
            and rec["baseline_sha256"] == digest
            and rec["failures"] == []
            and not failures(rec["current"], rec["baseline"])
            and rec["unloading_jerk_limits"] == jerk_limits(hz)
            and not jerk_failures(rec["current"], rec["unloading_jerk_limits"]),
            "unverified improvement over Silk",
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


def _curve(data, key, end):
    # Peak pooling preserves even one-tick transitions.
    col = np.rint((X1 - X0) * data["t"] / end).astype(int)
    out = np.full(col[-1] + 1, -np.inf)
    np.maximum.at(out, col, data["signals"][key])
    require(np.isfinite(out).all() and (out >= 0).all(), "invalid native signal")
    return out


def _graph(p, fine, end, x, key, title, color):
    curves = [_curve(data, key, end) for data in (fine["previous"], fine)]
    top = max(0.1, np.ceil(max(c.max() for c in curves) * 10) / 10)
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
    put(p, 1250, 23, "上版  →  本版", 20, WHITE, True)
    labels = (
        "末次法向力  /  N",
        "末 20 ms 均值  /  N",
        "末 20 ms 峰值  /  N",
        "全程指令单步峰值",
        "卸力指令单步峰值",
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
            u, w, ring = (
                sig["scores"][phase] for phase in ("unloading", "whole", "ring")
            )
            data.append(
                (
                    f"{ring['last_N']:.4f}",
                    f"{ring['mean_20ms_N']:.4f}",
                    f"{ring['peak_20ms_N']:.4f}",
                    f"{w['excitation_peak_change']:.4f}",
                    f"{u['excitation_peak_change']:.4f}",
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
                AMBER if i < 3 else BLUE if i < 5 else WHITE,
                19,
            )


def _panel(trials):
    fine = trials[0]
    end = max(fine["t"][-1], fine["previous"]["t"][-1])
    block = Image.new("RGB", (1856, 227), BG)
    p = ImageDraw.Draw(block)
    force = _graph(p, fine, end, 0, "ring_load", "右无名指法向力  /  N", AMBER)
    peak = _graph(
        p, fine, end, PITCH, "excitation_peak_change", "肌肉兴奋指令最大单步变化", BLUE
    )
    _readings(p, trials)
    return block, end, (force, peak)


def _highlight(cfg, z, i):
    _state(cfg, z, i)
    # The distal capsule marks the digit, regardless of force.
    m, _, ids, _, _ = cfg
    m.geom_rgba[ids[0, 11]] = [1.0, 0.61, 0.16, 0.97]


def compose(k, times, renderer, cfg, trials, cameras, segments):
    t = times[k]
    i, j = [step_at(z, t) for z in trials]
    fine, coarse = trials
    _, d, _, _, opt = cfg
    frame = Image.new("RGB", SIZE, BG)
    p = ImageDraw.Draw(frame)
    title, right, left = _phase(fine, fine["t"][i])
    put(p, 32, 43, "MS-Human-700", 37, WHITE, True)
    put(p, 375, 43, "双手交接与无名指卸力", 32, WHITE, True)
    put(p, 763, 44, "两种步长   /   十指摩擦饱和  0 ms", 22, TEAL)
    put(p, 1494, 44, title, 28, BLUE if t >= fine["return_start"] else TEAL, True, "rm")
    put(p, 1887, 44, f"{t:.2f} / {times[-1]:.2f} s      1.0×", 24, WHITE, False, "rm")
    _highlight(cfg, fine, i)
    opt.geomgroup[4] = 1
    frame.paste(Image.fromarray(_render(renderer, d, opt, *cameras[0][k])), MAIN[:2])
    _highlight(cfg, coarse, j)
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
    _plate(p, 640, 728, f"右无名指   {fine['raw'][i, 0, 3]:.4f} N", AMBER, "center")
    block, span, plots = segments
    frame.paste(block, (32, 802))
    _playhead(p, fine["t"][i], span, plots)
    put(
        p,
        33,
        1053,
        "仿真   /   躯干固定，手指肌肉驱动，触觉反馈。曲线按 0.25 ms 步长逐列取峰值，底纹为右手卸力。",
        19,
        MUTED,
    )
    put(
        p,
        1887,
        1053,
        "末 20 ms 含无名指最后受力步。指令单步变化取 76 路相邻采样差的最大绝对值。",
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
    cfg[0].vis.quality.shadowsize = 3072
    cfg[0].vis.map.znear = 0.006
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
