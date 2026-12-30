"""Vale and Glade compared on identical solver clocks and native samples.

The upper graphs show the designated measure for each time step.
Rows below always compare whole-trial values on the same clock.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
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
from vale_demo import DIR, _series, require, traces


def _delta(a, b):
    if a == b:
        return "0.0%"
    if a == 0.0:
        return "—"
    change = 100.0 * (b / a - 1.0)
    return f"{change:+.1f}%" if abs(change) >= 0.05 else f"{change:+.3f}%"


def _value(x, precision):
    return f"{x:,.{precision}f}" if precision else f"{x:,d}"


def _panel(p, x, z):
    hz = z["hz"]
    coarse = hz == 2000
    pair = (z["previous"], z)
    old, new = [data["signals"]["scores"]["whole"] for data in pair]
    require(old["hz"] == new["hz"] == hz, "different solver clocks")
    end = max(data["t"][-1] for data in pair)
    _box(p, x, 136, x + 898, 958, 23, SURFACE, BORDER)
    _text(p, x + 30, 183, f"{1000 / hz:.2f} ms", 40, WHITE, True)
    _text(p, x + 223, 187, "仿真步长", 23, PALE)
    title = "左手加加速度 RMS   /   rad/s³" if coarse else "小幅指令反转累计   /   千次"
    _text(p, x + 863, 184, title, 24, TEXT, True, "rm")
    _line(p, x + 30, 224, x + 868, 224)
    left, right = x + 85, x + 850
    bottom, top = 507, 266
    curves = [_series(data, hz, end, right - left) for data in pair]
    ceiling = max(1.0, np.ceil(max(max(c) for c in curves) / 10.0) * 10)
    for n in range(5):
        xx = left + (right - left) * n / 4.0
        _line(p, xx, top, xx, bottom, GRID, 0.75)
        _text(p, xx, 536, f"{n * end / 4:.2f} s", 19, PALE, False, "mm")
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
    if coarse:
        key, label, decimals = "jerk_left_rms", "全程左手加加速度 RMS", 4
    else:
        key, label, decimals = "small_reversals_count", "全程小幅反转次数", 0
    _box(p, x + 22, 569, x + 876, 638, 13, BAND)
    _text(p, x + 38, 604, label, 22, TEXT, True)
    _text(p, x + 467, 604, _value(old[key], decimals), 26, BEFORE, True, "rm")
    _text(p, x + 508, 604, "→", 25, PALE, False, "mm")
    _text(p, x + 651, 604, _value(new[key], decimals), 26, AFTER, True, "rm")
    _text(p, x + 853, 604, _delta(old[key], new[key]), 29, WHITE, True, "rm")
    _text(p, x + 35, 679, "全程指标", 24, WHITE, True)
    for xx, name, color in [
        (467, "Glade", BEFORE),
        (651, "Vale", AFTER),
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
        ("小幅指令反转次数", "small_reversals_count", 0),
    ]
    for k, (label, key, precision) in enumerate(rows):
        y = 730 + 39 * k
        _text(p, x + 35, y, label, 22, TEXT)
        a, b = old[key], new[key]
        _text(p, x + 467, y, _value(a, precision), 23, PALE, False, "rm")
        _text(p, x + 651, y, _value(b, precision), 23, WHITE, True, "rm")
        color = AFTER if b < a else BEFORE if b > a else PALE
        _text(p, x + 855, y, _delta(a, b), 23, color, True, "rm")


def chart(trials):
    require([z["hz"] for z in trials] == [2000, 4000], "wrong panel clocks")
    image = Image.new("RGB", tuple(s * S for s in SIZE), BG)
    p = ImageDraw.Draw(image)
    _box(p, 48, 34, 56, 109, 4, AFTER)
    _text(p, 80, 47, "MS-Human-700     /     双手交替持卷", 21, PALE, True)
    _text(p, 78, 92, "左手动作平稳性与肌肉指令反转", 42, WHITE, True)
    for x, label, color in [
        (1366, "Glade   上版", BEFORE),
        (1640, "Vale   本版", AFTER),
    ]:
        _line(p, x, 77, x + 46, 77, color, 5)
        _text(p, x + 61, 76, label, 26, color, True)
    for x, z in zip((48, 974), trials):
        _panel(p, x, z)
    _text(p, 52, 992, "左图", 21, AFTER, True)
    _text(
        p,
        130,
        992,
        "加加速度单位为 rad/s³。曲线按时间列计算左手关节的均方根，全程值由全部原始步计算。卷心偏移相对于固定目标点，滑移按手指分别累计。",
        21,
        PALE,
    )
    _text(p, 52, 1034, "右图", 21, AFTER, True)
    _text(
        p,
        130,
        1034,
        "同一肌肉指令相邻两次变化方向相反，且较大变化的绝对值大于 0.00001、不超过 0.01 时计一次。共 76 路，仅在相同步长下比较两版。",
        21,
        PALE,
    )
    return image.resize(SIZE, Image.Resampling.LANCZOS)


def main():
    result = chart(traces())
    with TemporaryDirectory(dir=DIR) as folder:
        path = Path(folder) / "Vale_Comparison.png"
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
