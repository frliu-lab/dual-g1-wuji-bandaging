"""Projector-ready comparison, built only from paired accepted recordings.

The analysis window is selected independently on each Ripple clock. Ranking
uses squared 50 Hz high-pass values, with the filter applied to the full trial
before slicing. The plotted ordinates are unfiltered native muscle commands.
All intervals are half-open. A tie chooses the first channel / earliest time.
"""

import hashlib
import json
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from haven_demo import DIR, PREVIOUS, _graphics, require, traces
from haven_metrics import CUTOFF_HZ, MOTORS, highpass
from PIL import Image, ImageDraw, ImageFont

START, END = 12.480, 13.128
WIDTH_MS = 100
SIZE = 1920, 1080
S = 2
BG = "#091723"
SURFACE = "#122535"
BORDER = "#304657"
GRID = "#2e4555"
BAND = "#1d3647"
PALE = "#b3c8d9"
TEXT = "#eff7fc"
BEFORE = "#ffbe70"
AFTER = "#44e7c1"
WHITE = "#ffffff"
FONT_ROOT = Path("C:/Windows/Fonts")


def _window(filtered, hz):
    """Select an actuator by total energy, then a window on that actuator."""
    a, b = round(START * hz), round(END * hz)
    n = WIDTH_MS * hz // 1000
    require(
        hz in (2000, 4000) and 0 <= a <= b - n and b <= len(filtered),
        "invalid return window",
    )
    power = np.square(filtered[a:b])
    j = int(power.sum(axis=0).argmax())
    windows = np.convolve(power[:, j], np.ones(n), mode="valid")
    require(
        np.isfinite(windows).all() and windows.max() > 0.0, "empty or invalid signal"
    )
    start = a + int(windows.argmax())
    return j, start, start + n


def _sample(ctrl, score, hz, window=None):
    """Cross-check the audited whole-trial RMS before slicing any channel."""
    hf = highpass(ctrl, hz)
    require(
        score["hz"] == hz
        and hf.shape == (score["steps"], 76)
        and np.isclose(
            np.sqrt(np.mean(hf * hf)),
            score["excitation_hf_rms"],
            rtol=1.0e-10,
            atol=1.0e-12,
        )
        and np.isclose(
            2.0 * score["jerk_both_rms"] ** 2,
            score["jerk_right_rms"] ** 2 + score["jerk_left_rms"] ** 2,
            rtol=1.0e-9,
        )
        and score["max_digit_slip_mm"] == np.max(score["digit_slip_mm"]),
        "unexpected whole-trial measures",
    )
    if window is None:
        window = _window(hf, hz)
    j, lo, hi = window
    raw = ctrl[lo:hi, MOTORS[j]].copy()
    require(
        len(raw) == WIDTH_MS * hz // 1000 and np.all((0.0 <= raw) & (raw <= 1.0)),
        "invalid excitation window",
    )
    return {
        "raw": raw,
        "window": window,
        "local": float(np.sqrt(np.mean(hf[lo:hi, j] ** 2))),
        "full": score,
    }


def _load(path, digest, hz, score, window):
    with path.open("rb") as stream:
        require(
            hashlib.file_digest(stream, "sha256").hexdigest() == digest,
            "changed accepted trace",
        )
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as z:
            t = z["t"]
            require(
                np.array_equal(t, np.arange(score["steps"]) / hz),
                "invalid native clock",
            )
            return _sample(z["ctrl"], score, hz, window)


def records():
    runs = {z["hz"]: z for z in traces()}
    manifest = json.loads((DIR / "verified_haven.json").read_text(encoding="utf-8-sig"))
    require(
        sorted(runs) == [2000, 4000] and not manifest["failures"], "unverified clocks"
    )
    panels = []
    for hz in (2000, 4000):
        trial = next(r for r in manifest["trials"] if r["hz"] == hz)
        report = trial["audit"]["haven"]
        z = runs[hz]
        pair = []
        window = None
        for folder, data, side, digest in (
            (PREVIOUS, z["previous"], "baseline", z["baseline_sha256"]),
            (DIR, z, "current", trial["events"]["trace_sha256"]),
        ):
            scores = data["signals"]["scores"]
            require(
                report[side] == scores and not report["failures"], "changed comparison"
            )
            sample = _load(
                folder / f"accepted_{hz}.npz", digest, hz, scores["whole"], window
            )
            window = sample["window"]
            pair.append(sample)
        panels.append((hz, pair))
    return panels


@cache
def _font(size, bold=False):
    return ImageFont.truetype(
        str(FONT_ROOT / ("msyhbd.ttc" if bold else "msyh.ttc")), size * S
    )


def _text(p, x, y, label, size, fill=TEXT, bold=False, align="lm"):
    font = _font(size, bold)
    p.text((x * S, y * S), label, font=font, fill=fill, anchor=align)


def _line(p, x1, y1, x2, y2, color=GRID, width=1):
    p.line((x1 * S, y1 * S, x2 * S, y2 * S), fill=color, width=round(width * S))


def _box(p, x0, y0, x1, y1, r, fill, outline=None):
    p.rounded_rectangle(
        (x0 * S, y0 * S, x1 * S, y1 * S),
        radius=r * S,
        fill=fill,
        outline=outline,
        width=S,
    )


def _delta(a, b):
    return f"{(b / a - 1.0) * 100:+.1f}%" if a > 0 else "—"


def _panel(p, x, hz, pair, model):
    old, new = pair
    require(old["window"] == new["window"], "unmatched raw windows")
    j, lo, hi = old["window"]
    motor = int(MOTORS[j])
    name = model.actuator(motor).name
    require(name, "unknown channel")
    _box(p, x, 136, x + 898, 958, 23, SURFACE, BORDER)
    _text(p, x + 30, 183, f"{1000 / hz:.2f} ms", 40, WHITE, True)
    _text(p, x + 223, 187, "仿真步长", 23, PALE)
    _text(p, x + 862, 184, f"{name}    /    ctrl[{motor}]", 27, TEXT, True, "rm")
    _line(p, x + 30, 224, x + 868, 224)
    _text(p, x + 30, 258, "原始兴奋指令", 23, TEXT, True)
    _text(p, x + 864, 258, f"{lo / hz:.3f} – {hi / hz:.3f} s", 23, PALE, False, "rm")
    left, right = x + 92, x + 851
    bottom, top = 514, 305
    for n in range(6):
        xx = left + (right - left) * n / 5.0
        _line(p, xx, top, xx, bottom, GRID, 0.75)
        _text(p, xx, 542, f"{n * 20} ms", 19, PALE, False, "mm")
    for v in (0.0, 0.25, 0.50, 0.75, 1.0):
        y = bottom - v * (bottom - top)
        _line(p, left, y, right, y, GRID, 1.0)
        _text(p, left - 16, y, f"{v:g}", 19, PALE, False, "rm")
    # Both traces share the physical clock and axis. The last value is at
    # hi - 1, strictly before the 100 ms right edge of this window.
    for entry, color, thick in zip(pair, (BEFORE, AFTER), (1.8, 2.6)):
        points = [
            (
                round(S * (left + (right - left) * i / (hi - lo))),
                round(S * (bottom - v * (bottom - top))),
            )
            for i, v in enumerate(entry["raw"])
        ]
        p.line(points, fill=color, width=round(thick * S), joint="curve")
    _box(p, x + 22, 573, x + 876, 641, 13, BAND)
    _text(p, x + 38, 607, "该通道 100 ms 高频 RMS", 22, TEXT, True)
    _text(p, x + 467, 607, f"{old['local']:.4f}", 26, BEFORE, True, "rm")
    _text(p, x + 508, 607, "→", 26, PALE, False, "mm")
    _text(p, x + 651, 607, f"{new['local']:.4f}", 26, AFTER, True, "rm")
    _text(p, x + 853, 607, _delta(old["local"], new["local"]), 30, WHITE, True, "rm")
    _text(p, x + 35, 681, "全程指标", 24, WHITE, True)
    for xx, label, color in [
        (467, "Ripple", BEFORE),
        (651, "Haven", AFTER),
        (855, "相对变化", PALE),
    ]:
        _text(p, x + xx, 681, label, 22, color, True, "rm")
    _line(p, x + 30, 706, x + 868, 706, BORDER)
    rows = [
        ("76 路指令高频 RMS", "excitation_hf_rms", 5),
        ("双手加加速度 RMS", "jerk_both_rms", 3),
        ("左手加加速度 RMS", "jerk_left_rms", 3),
        ("右手加加速度 RMS", "jerk_right_rms", 3),
        ("最大单指累计滑移", "max_digit_slip_mm", 4),
    ]
    for k, (label, key, precision) in enumerate(rows):
        y = 733 + 47 * k
        _text(p, x + 35, y, label, 22, TEXT)
        a, b = old["full"][key], new["full"][key]
        _text(p, x + 467, y, f"{a:.{precision}f}", 23, PALE, False, "rm")
        _text(p, x + 651, y, f"{b:.{precision}f}", 23, WHITE, True, "rm")
        _text(p, x + 855, y, _delta(a, b), 23, AFTER if b < a else BEFORE, True, "rm")


def chart(panels):
    require(
        [hz for hz, _ in panels] == [2000, 4000] and CUTOFF_HZ == 50.0,
        "wrong clock or filter",
    )
    model = _graphics(0.10)[0]
    image = Image.new("RGB", tuple(s * S for s in SIZE), BG)
    p = ImageDraw.Draw(image)
    _box(p, 48, 34, 56, 109, 4, AFTER)
    _text(p, 80, 47, "MS-Human-700     /     双手交替持卷", 21, PALE, True)
    _text(p, 78, 92, "左手回接时的肌肉兴奋指令", 43, WHITE, True)
    for x, label, color in (
        (1366, "Ripple   上版", BEFORE),
        (1640, "Haven   本版", AFTER),
    ):
        _line(p, x, 77, x + 46, 77, color, 5)
        _text(p, x + 61, 76, label, 26, color, True)
    for x, (hz, pair) in zip((48, 974), panels):
        _panel(p, x, hz, pair, model)
    _text(p, 52, 992, "选窗", 21, AFTER, True)
    _text(
        p,
        130,
        992,
        "每档步长独立选窗。在 Ripple 的 12.480–13.128 s 内先选高频能量最大的肌肉，再选该通道高频能量最高的连续 100 ms。两版使用同一通道和时段。",
        21,
        PALE,
    )
    _text(p, 52, 1034, "计算", 21, AFTER, True)
    _text(
        p,
        130,
        1034,
        "先对全程指令做 50 Hz 高通滤波，再统计高频分量。曲线展示未滤波的原始指令。加加速度单位为 rad/s³，滑移单位为 mm。相对变化以 Ripple 为基准。",
        21,
        PALE,
    )
    return image.resize(SIZE, Image.Resampling.LANCZOS)


def main():
    panels = records()
    result = chart(panels)
    with TemporaryDirectory(dir=DIR) as folder:
        path = Path(folder) / "Haven_Excitation.png"
        result.save(path)
        with Image.open(path) as check:
            require(
                check.size == SIZE and check.mode == "RGB", "wrong chart dimensions"
            )
            check.verify()
        path.replace(DIR / path.name)
        print(DIR / path.name)


if __name__ == "__main__":
    main()
