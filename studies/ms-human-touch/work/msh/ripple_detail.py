"""Matched, fixed-camera close-up of the two verified fine-step releases."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg as ff
import mujoco as mj
import numpy as np
from alternate_demo import _graphics
from balance_demo import _validated
from demo import BG, GRID, MUTED, PANEL, TEAL, WHITE, put
from PIL import Image, ImageDraw
from ripple_demo import AMBER, DIR, PREVIOUS, _highlight, traces
from soft_demo import _read
from transfer_demo import SIZE, _plate, _render, require

FREQ = 4000
FPS = 50
STEP = FREQ // (4 * FPS)
W, H = 920, 632
LEFTS = (32, 968)
NAME = "MS_Human_Ripple_Release"


LINE = "#a2b4cd"
# Offset zero is the last positive native raw load in each recording.
START, STOP = -4600, 8400
FORCE_START, FORCE_STOP = -240, 80
VIEWS = [(FORCE_START, FORCE_STOP), (START, STOP - 1)]


def records():
    new = traces()[0]
    path, audit, _, half = _validated(PREVIOUS, "silk")[FREQ]
    old = _read(path, FREQ, half, audit)
    old["signals"] = new["previous"]["signals"]
    pair = (old, new)
    require(np.isclose(new["half"], old["half"]), "different roll geometry")
    for z in pair:
        anchor = _origin(z)
        require(
            z["hz"] == FREQ
            and 0 <= anchor + START < anchor + STOP <= len(z["t"])
            and z["raw"][anchor, 0, 3] > 0
            and not np.any(z["raw"][anchor + 1 :, 0, 3] > 0),
            "missing physical event window",
        )
    return pair, np.arange(START, STOP, STEP)


def _origin(z):
    return z["signals"]["scores"]["ring"]["last_step"]


def _x(view, k):
    a, b = VIEWS[view]
    return LEFTS[view] + 69 + round((k - a) * (W - 105) / (b - a))


def _curve(z, key, view):
    lo, hi = VIEWS[view]
    anchor = _origin(z)
    vals = z["signals"][key][anchor + lo : anchor + hi + 1]
    require(vals.size == hi - lo + 1, "incomplete curve")
    if view == 0:
        # Preserve every native point in the 80 ms magnification.
        xs = [_x(view, k) for k in range(lo, hi + 1)]
        return xs, vals, z["signals"]["scores"]["ring"]["mean_20ms_N"]
    # Peak pooling preserves fast transients in the full 3.25 s window.
    span = W - 105
    cols = np.rint(np.linspace(0, span, len(vals))).astype(int)
    peaks = np.full(span + 1, -np.inf)
    np.maximum.at(peaks, cols, vals)
    require(np.isfinite(peaks).all(), "undersampled chart")
    return np.arange(span + 1) + _x(view, lo), peaks, vals.max()


def chart(pair):
    bg = Image.new("RGB", SIZE, BG)
    p = ImageDraw.Draw(bg)
    put(p, 32, 45, "右无名指   /   卸力特写", 36, WHITE, True)
    put(p, 505, 46, "MS-Human-700    ·    仿真步长 0.25 ms", 24, MUTED)
    put(p, 1887, 46, "0.25×     同一机位", 25, WHITE, True, "rm")
    labels = [
        "法向力  /  N     ·    末 20 ms 均值",
        "76 路兴奋指令单步变化    ·    窗内峰值",
    ]
    for v, (x, key, title) in enumerate(
        zip(LEFTS, ["ring_load", "excitation_peak_change"], labels)
    ):
        mid = x + 69
        span = W - 105
        p.rounded_rectangle((x, 744, x + W - 1, 1024), 15, PANEL)
        put(p, x + 24, 777, title, 23, WHITE, True)
        series = [_curve(z, key, v) for z in pair]
        top = max(0.1, np.ceil(max(max(vals) for _, vals, _ in series) * 10) / 10)
        if v == 0:
            p.rectangle((_x(v, 1 - FREQ // 50), 825, _x(v, 0), 975), fill="#2a4e62")
        p.line((_x(v, 0), 825, _x(v, 0), 975), MUTED, 1)
        for val in [0, top / 2, top]:
            y = round(975 - val * 147 / top)
            p.line((mid, y, mid + span, y), GRID, 1)
            put(p, mid - 10, y, f"{val:g}", 17, MUTED, False, "rm")
        ticks = (
            [-60, -40, -20, 0, 20]
            if v == 0
            else [-1000, -500, 0, 500, 1000, 1500, 2000]
        )
        for ms in ticks:
            label = f"{ms} ms" if v == 0 else f"{ms / 1000:g} s"
            put(p, _x(v, ms * FREQ // 1000), 1001, label, 17, MUTED, False, "mm")
        for j, ((xs, vals, value), color, name) in enumerate(
            zip(series, [LINE, TEAL], ["上版", "本版"])
        ):
            pts = [(int(xi), round(975 - y * 147 / top)) for xi, y in zip(xs, vals)]
            p.line(pts, color, 3, joint="curve")
            put(p, x + 558 + j * 177, 777, f"{name}  {value:.4f}", 21, color, True)
    put(
        p,
        32,
        1053,
        "以各自最后受力步对齐。左图底纹为末 20 ms，右图按像素列取峰值。",
        19,
        MUTED,
    )
    put(
        p,
        1887,
        1053,
        "橙色标记右无名指末节。间距取无名指三节与卷体的最小有符号距离，负值表示弹性压入。",
        19,
        MUTED,
        False,
        "rm",
    )
    return bg


def frame(renderer, cfg, pair, k, bg):
    result = bg.copy()
    m, d, ids, roll, opt = cfg
    opt.geomgroup[4] = 1
    p = ImageDraw.Draw(result)
    put(p, 1430, 46, f"相对末次受力    {k / FREQ:+.3f} s", 26, WHITE, True, "rm")
    for z, x, color, name in zip(pair, LEFTS, [LINE, TEAL], ["上版", "本版"]):
        i = _origin(z) + k
        _highlight(cfg, z, i)
        image = _render(renderer, d, opt, [0.418, -0.058, 1.099], 129.0, -8.0, 0.155)
        result.paste(Image.fromarray(image), (x, 92))
        dist = 1000.0 * min(
            mj.mj_geomDistance(m, d, int(g), roll, 0.20, None) for g in ids[0, 9:12]
        )
        require(-0.3 <= dist < 200, "ring finger outside measurement range")
        _plate(p, x + 20, 115, name + f"   {i / FREQ:.5f} s", color)
        _plate(p, x + W - 20, 115, f"无名指间距   {dist:.4f} mm", WHITE, "right")
        _plate(p, x + 20, 668, f"无名指法向力   {z['raw'][i, 0, 3]:.4f} N", AMBER)
    for v, (a, b) in enumerate(VIEWS):
        if a <= k <= b:
            xx = _x(v, k)
            p.line((xx, 824, xx, 980), WHITE, 2)
    return result


def check(movie, n):
    stream = ff.read_frames(str(movie), pix_fmt="rgb24")
    try:
        meta = next(stream)
        require(meta["size"] == SIZE and meta["fps"] == FPS, "wrong dimensions")
        seen = 0
        for packet in stream:
            image = np.frombuffer(packet, dtype=np.uint8).reshape(SIZE[1], SIZE[0], 3)
            crops = [
                image[160:640:4, x + 20 : x + W - 20 : 4].astype(float) for x in LEFTS
            ]
            require(all(c.mean() > 25 and c.std() > 10 for c in crops), "empty view")
            if seen == 0:
                first = crops
            if seen == n - 1:
                require(
                    all(np.mean(abs(c - start)) > 1 for c, start in zip(crops, first)),
                    "frozen release",
                )
                require(np.mean(abs(crops[0] - crops[1])) > 0.15, "duplicated shoot")
            seen += 1
        require(seen == n, "wrong duration")
    finally:
        stream.close()


def main(preview=False):
    pair, steps = records()
    cfg = _graphics(pair[0]["half"])
    cfg[0].vis.quality.shadowsize = 3072
    cfg[0].vis.map.znear = 0.006
    bg = chart(pair)
    with mj.Renderer(cfg[0], H, W, max_geom=6500) as renderer:

        def render(k):
            return frame(renderer, cfg, pair, k, bg)

        if preview:
            render(0).save(DIR / (NAME + "_preview.jpg"), quality=95)
            return
        with TemporaryDirectory(dir=DIR) as folder:
            dest = Path(folder) / (NAME + ".mp4")
            writer = ff.write_frames(
                str(dest),
                SIZE,
                fps=FPS,
                codec="libx264",
                pix_fmt_out="yuv420p",
                macro_block_size=1,
                quality=None,
                output_params=["-crf", "16", "-movflags", "+faststart", "-an"],
            )
            next(writer)
            try:
                for k in steps:
                    writer.send(render(k).tobytes())
            finally:
                writer.close()
            check(dest, len(steps))
            dest.replace(DIR / dest.name)
            print(NAME, len(steps))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    main(parser.parse_args().preview)
