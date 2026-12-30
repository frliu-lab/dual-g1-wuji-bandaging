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
from shared_demo import LINE
from silk_demo import DIR, PREVIOUS, traces
from soft_demo import _read
from transfer_demo import SIZE, _plate, _render, _state, require

FREQ = 4000
FPS = 50
STEP = FREQ // (4 * FPS)
W, H = 920, 632
LEFTS = (32, 968)
NAME = "MS_Human_Silk_Release"


def records():
    new = traces()[0]
    path, audit, _, half = _validated(PREVIOUS, "balance")[FREQ]
    old = _read(path, FREQ, half, audit)
    old["signals"] = new["previous"]["signals"]
    require(
        new["hz"] == FREQ
        and new["reshift_start"] == old["reshift_start"]
        and new["rewithdraw_start"] == old["rewithdraw_start"],
        "different physical event clocks",
    )
    start = round(new["reshift_start"] * FREQ)
    finish = round(new["rewithdraw_start"] * FREQ)
    return (old, new), np.arange(start, finish, STEP), finish


def chart(pair, steps, finish):
    bg = Image.new("RGB", SIZE, BG)
    p = ImageDraw.Draw(bg)
    put(p, 32, 45, "右手卸力   /   拇指特写", 36, WHITE, True)
    put(p, 510, 46, "MS-Human-700     双手交接     ·     0.25 ms", 24, MUTED)
    put(p, 1887, 46, "0.25×     同一机位", 25, WHITE, True, "rm")
    a = steps[0]
    for x, key, title, scale in zip(
        LEFTS,
        ["jerk_right_rms", "excitation_hf_rms"],
        ["右手关节加加速度    /    rad/s³", "76 路肌肉兴奋指令高频分量    × 1,000"],
        [1.0, 1000.0],
    ):
        mid = x + 69
        span = W - 105
        p.rounded_rectangle((x, 744, x + W - 1, 1024), 15, PANEL)
        put(p, x + 24, 777, title, 23, WHITE, True)
        data = [z["signals"][key][a:finish] * scale for z in pair]
        cols = np.rint(np.linspace(0, span, finish - a)).astype(int)
        curves = [
            np.sqrt(np.bincount(cols, weights=w * w) / np.bincount(cols)) for w in data
        ]
        top = max(10.0, 10 * np.ceil(max(np.max(c) for c in curves) / 10))
        for val in [0, top / 2, top]:
            y = round(975 - val * 147 / top)
            p.line((mid, y, mid + span, y), GRID, 1)
            put(p, mid - 10, y, str(round(val)), 17, MUTED, False, "rm")
        for f in np.linspace(0, 1, 5):
            put(
                p,
                mid + round(f * span),
                1001,
                f"{(a + f * (finish - a)) / FREQ:.2f}s",
                17,
                MUTED,
                False,
                "mm",
            )
        for j, (curve, w, col, name) in enumerate(
            zip(curves, data, [LINE, TEAL], ["上版", "本版"])
        ):
            pts = [(mid + k, round(975 - v * 147 / top)) for k, v in enumerate(curve)]
            p.line(pts, col, 3, joint="curve")
            put(
                p,
                x + 598 + j * 159,
                777,
                f"{name}  {np.sqrt(np.mean(w * w)):.2f}",
                21,
                col,
                True,
            )
    put(
        p,
        32,
        1053,
        "同一仿真时刻对照   /   有符号间距由右拇指末节和卷体的碰撞几何计算，负值表示弹性压入。",
        19,
        MUTED,
    )
    put(
        p,
        1887,
        1053,
        "两图按物理步计算 RMS，高频分量采用 50 Hz 高通滤波。",
        19,
        MUTED,
        False,
        "rm",
    )
    return bg


def frame(renderer, cfg, pair, k, bg, progress):
    result = bg.copy()
    m, d, ids, roll, opt = cfg
    opt.geomgroup[4] = 0
    p = ImageDraw.Draw(result)
    put(p, 1340, 46, f"{k / FREQ:.3f} s", 27, WHITE, True, "rm")
    for z, x, color, name in zip(pair, LEFTS, [LINE, TEAL], ["上版", "本版"]):
        _state(cfg, z, k)
        image = _render(renderer, d, opt, [0.394, -0.046, 1.102], 80.0, -6.0, 0.199)
        result.paste(Image.fromarray(image), (x, 92))
        dist = 1000.0 * mj.mj_geomDistance(m, d, ids[0, 2], roll, 0.1, None)
        require(-0.30 <= dist < 45, "thumb outside measurement range")
        _plate(p, x + 20, 115, name, color)
        _plate(p, x + W - 20, 115, f"拇指间距   {dist:.2f} mm", WHITE, "right")
        _plate(p, x + 20, 681, f"拇指法向力   {z['raw'][k, 0, 0]:.3f} N", WHITE)
        xx = x + 69 + round(progress * (W - 105))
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
    pair, steps, finish = records()
    cfg = _graphics(pair[0]["half"])
    bg = chart(pair, steps, finish)
    with mj.Renderer(cfg[0], H, W, max_geom=6500) as renderer:

        def render(k):
            return frame(
                renderer, cfg, pair, k, bg, (k - steps[0]) / (finish - steps[0] - 1)
            )

        if preview:
            render(14 * FREQ + 3600).save(DIR / (NAME + "_preview.jpg"), quality=95)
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
