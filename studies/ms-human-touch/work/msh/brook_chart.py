"""Brook and Vale compared on identical solver clocks and native samples.

The upper graphs show the designated measure for each time step.
Rows below always compare whole-trial values on the same clock.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from brook_demo import DIR, _series, require, traces
from glade_chart import (
    AFTER,
    BAND,
    BEFORE,
    BG,
    BORDER,
    GRID,
    PALE,
    SIZE,
    SURFACE,
    TEXT,
    WHITE,
    S,
    _box,
    _line,
    _text,
)
from PIL import Image, ImageDraw


def _delta(a, b):
    if a == b:
        return "0.0%"
    if a == 0.0:
        return "—"
    change = 100.0 * (b / a - 1.0)
    return f"{change:+.1f}%" if abs(change) >= 0.05 else f"{change:+.3f}%"


def _value(x, precision):
    return f"{x:,.{precision}f}" if precision else f"{x:,d}"


def _release(data, hz, start, end, width):
    """Match both clocks in physical time. Filter the whole trace before binning."""
    lo, hi = round(start * hz), round(end * hz)
    t = data["t"]
    require(
        abs(t[lo] - start) < 1.0e-8 and abs(t[hi] - end) < 1.0e-8,
        "invalid release times",
    )
    sig = data["signals"]
    j = sig["jerk_left_rms"][lo:hi]
    h = sig["excitation_hf_rms"][lo:hi]
    slip = sig["slip_mm"][hi - 1] - sig["slip_mm"][lo - 1]
    scores = {
        "jerk_left_rms": np.sqrt(np.mean(j * j)),
        "excitation_hf_rms": np.sqrt(np.mean(h * h)),
        "roll_horizontal_max_offset_mm": np.max(sig["radial_mm"][lo:hi]),
        "sum_digit_slip_mm": slip.sum(),
        "max_digit_slip_mm": slip.max(),
        "small_reversals_count": int(sig["turns"][lo + 2 : hi].sum()),
    }
    col = np.rint(width * (t[lo:hi] - start) / (end - start)).astype(int)
    n = np.bincount(col)
    v = j if hz == 2000 else 1000 * h
    require(len(n) == width + 1 and np.all(n > 0), "incomplete release interval")
    curve = np.sqrt(np.bincount(col, weights=v**2) / n)
    require(np.isclose(np.average(curve**2, weights=n), np.mean(v**2)), "lost energy")
    return scores, curve


def _panel(p, x, z, local):
    hz = z["hz"]
    coarse = hz == 2000
    pair = (z["previous"], z)
    old, new = [data["signals"]["scores"]["whole"] for data in pair]
    require(old["hz"] == new["hz"] == hz, "different solver clocks")
    end = max(data["t"][-1] for data in pair)
    _box(p, x, 136, x + 898, 958, 23, SURFACE, BORDER)
    _text(p, x + 30, 183, f"{1000 / hz:.2f} ms", 40, WHITE, True)
    _text(p, x + 223, 187, "仿真步长", 23, PALE)
    title = "左手加加速度 RMS   /   rad/s³" if coarse else "指令高频 RMS    × 1,000"
    _text(p, x + 863, 184, title, 24, TEXT, True, "rm")
    _line(p, x + 30, 224, x + 868, 224)
    left, right = x + 85, x + 850
    bottom, top = 507, 266
    start = 0.0
    if local:
        start, end = 14.31, float(z["rewithdraw_start"])
        require(
            all(round(end * hz) == d["signals"]["unload"][1] for d in pair)
            and abs(end - 16.124) < 1.0e-9,
            "changed withdrawal",
        )
        (old, new), curves = zip(
            *[_release(data, hz, start, end, right - left) for data in pair]
        )
    else:
        curves = [_series(data, hz, end, right - left) for data in pair]
    ceiling = max(1.0, np.ceil(max(max(c) for c in curves) / 10.0) * 10)
    for n in range(5):
        xx = left + (right - left) * n / 4.0
        _line(p, xx, top, xx, bottom, GRID, 0.75)
        _text(
            p, xx, 536, f"{start + n * (end - start) / 4:.2f} s", 19, PALE, False, "mm"
        )
    for v in np.linspace(0.0, ceiling, 5):
        y = bottom - v * (bottom - top) / ceiling
        _line(p, left, y, right, y, GRID, 1.0)
        _text(p, left - 16, y, f"{v:g}", 19, PALE, False, "rm")
    for values, color, thick in zip(curves, (BEFORE, AFTER), (3.7, 1.8)):
        points = [
            ((left + i) * S, round(S * (bottom - v * (bottom - top) / ceiling)))
            for i, v in enumerate(values)
        ]
        p.line(points, fill=color, width=round(thick * S), joint="curve")
    # Display the same ×1,000 scale in the high-pass graph, summary and table.
    old, new = ({**w, "hf_scaled": 1000.0 * w["excitation_hf_rms"]} for w in (old, new))
    if coarse:
        key, label, decimals = "jerk_left_rms", "全程左手加加速度 RMS", 4
    else:
        key, label, decimals = "hf_scaled", "全程高频 RMS × 1,000", 4
    if local:
        label = label.replace("全程", "卸力后段")
    _box(p, x + 22, 569, x + 876, 638, 13, BAND)
    _text(p, x + 38, 604, label, 22, TEXT, True)
    _text(p, x + 467, 604, _value(old[key], decimals), 26, BEFORE, True, "rm")
    _text(p, x + 508, 604, "→", 25, PALE, False, "mm")
    _text(p, x + 651, 604, _value(new[key], decimals), 26, AFTER, True, "rm")
    _text(p, x + 853, 604, _delta(old[key], new[key]), 29, WHITE, True, "rm")
    _text(p, x + 35, 679, "时段指标" if local else "全程指标", 24, WHITE, True)
    for xx, name, color in [
        (467, "Vale", BEFORE),
        (651, "Brook", AFTER),
        (855, "相对变化", PALE),
    ]:
        _text(p, x + xx, 679, name, 22, color, True, "rm")
    _line(p, x + 30, 706, x + 868, 706, BORDER)
    rows = [
        ("卷心最大水平偏移 / mm", "roll_horizontal_max_offset_mm", 4),
        ("十指累计滑移之和 / mm", "sum_digit_slip_mm", 4),
        ("最大单指累计滑移 / mm", "max_digit_slip_mm", 4),
        ("左手加加速度 RMS", "jerk_left_rms", 4),
        ("双手加加速度 RMS", "jerk_both_rms", 4),
        ("指令高频 RMS × 1,000", "hf_scaled", 4),
    ]
    if local:
        rows[4] = ("小幅指令反转 / 次", "small_reversals_count", 0)
    for k, (label, key, precision) in enumerate(rows):
        y = 730 + 39 * k
        _text(p, x + 35, y, label, 22, TEXT)
        a, b = old[key], new[key]
        _text(p, x + 467, y, _value(a, precision), 23, PALE, False, "rm")
        _text(p, x + 651, y, _value(b, precision), 23, WHITE, True, "rm")
        color = AFTER if b < a else BEFORE if b > a else PALE
        _text(p, x + 855, y, _delta(a, b), 23, color, True, "rm")


def chart(trials, local=False):
    require([z["hz"] for z in trials] == [2000, 4000], "wrong panel clocks")
    image = Image.new("RGB", tuple(s * S for s in SIZE), BG)
    p = ImageDraw.Draw(image)
    _box(p, 48, 34, 56, 109, 4, AFTER)
    _text(p, 80, 47, "MS-Human-700     /     双手交替持卷", 21, PALE, True)
    _text(
        p,
        78,
        92,
        "右手卸力后段    /    14.310 – 16.124 秒"
        if local
        else "左手动作平稳性与肌肉兴奋指令高频波动",
        42,
        WHITE,
        True,
    )
    for x, label, color in [
        (1366, "Vale   上版", BEFORE),
        (1640, "Brook   本版", AFTER),
    ]:
        _line(p, x, 77, x + 46, 77, color, 5)
        _text(p, x + 61, 76, label, 26, color, True)
    for x, z in zip((48, 974), trials):
        _panel(p, x, z, local)
    _text(p, 52, 992, "左图", 21, AFTER, True)
    _text(
        p,
        130,
        992,
        "加加速度单位为 rad/s³。曲线按时间列计算左手关节的均方根。卷心偏移相对于固定目标点，滑移从图示起点按手指分别累计。",
        21,
        PALE,
    )
    _text(p, 52, 1034, "右图", 21, AFTER, True)
    _text(
        p,
        130,
        1034,
        "对 76 路肌肉兴奋指令做 50 Hz 高通滤波，再按时间列计算均方根。图表中的高频值均放大 1,000 倍。仅在相同步长下比较两版。",
        21,
        PALE,
    )
    return image.resize(SIZE, Image.Resampling.LANCZOS)


def main():
    trials = traces()
    for local, name in [(False, "Brook_Comparison.png"), (True, "Brook_Release.png")]:
        result = chart(trials, local)
        with TemporaryDirectory(dir=DIR) as folder:
            path = Path(folder) / name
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
