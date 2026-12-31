"""Large continuous front view for projection, with native signed vertical support."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg as ff
import mujoco as mj
import numpy as np
from brook_demo import (
    BG,
    BLUE,
    DIR,
    MUTED,
    NAME,
    SIM_HZ,
    SIZE,
    TEAL,
    WHITE,
    _cameras,
    _phase,
    _render,
    _touch,
    _value,
    _view,
    put,
    step_at,
    timeline,
    traces,
)
from PIL import Image, ImageDraw
from ripple_focus import _verify

STEM = NAME + "_Focus"


def compose(k, z, times, cfg, renderer, poses):
    t = times[k]
    i = step_at(z, t)
    _touch(cfg, z, i)
    cfg[4].geomgroup[4] = 1
    cfg[4].flags[mj.mjtVisFlag.mjVIS_TENDON] = False
    pos, az, el, dist = poses[k]
    im = Image.fromarray(_render(renderer, cfg[1], cfg[4], pos, az, el, dist * 1.035))
    p = ImageDraw.Draw(im)
    title, _, _ = _phase(z, z["t"][i])
    p.rectangle((0, 0, 1919, 82), fill=BG)
    put(p, 42, 42, "MS-Human-700", 33, WHITE, True)
    put(p, 365, 42, "双手交替持卷    /    指端按触觉反馈着色", 28, MUTED)
    put(p, 1040, 42, "正面视角   ·   步长 0.25 ms", 25, MUTED)
    put(
        p,
        1876,
        42,
        f"{t:05.2f}   /   {times[-1]:.2f} s      1.0×",
        29,
        WHITE,
        False,
        "rm",
    )
    p.rectangle((0, 981, 1919, 1079), fill=BG)
    put(p, 960, 1030, title, 36, WHITE, True, "mm")
    for x, label, j, color, anchor in (
        (44, "右手", 0, TEAL, "lm"),
        (1876, "左手", 1, BLUE, "rm"),
    ):
        support = _value(z["support"][i, j])
        put(p, x, 1030, f"{label}垂直支撑力     {support}", 29, color, True, anchor)
    # Mark the two load transfers and the start of each solo hold on
    # the playback ruler. Keep hands and cylinder completely unobstructed.
    p.line((0, 983, 1919, 983), fill="#344c60", width=4)
    current = round(1919 * t / times[-1])
    p.line((0, 983, current, 983), fill=TEAL, width=4)
    for key in ("shift_start", "solo_start", "reshift_start", "final_start"):
        x = round(1919 * z[key] / times[-1])
        p.ellipse(
            (x - 6, 977, x + 6, 989),
            fill=WHITE if x <= current else MUTED,
            outline=BG,
            width=2,
        )
    p.ellipse((current - 7, 976, current + 7, 990), fill=TEAL, outline=WHITE, width=2)
    return im


def main(preview=False):
    trials = traces()
    z = next(z for z in trials if z["hz"] == 4000)
    times = timeline([z])
    cfg = _view(z["half"])
    m = cfg[0]
    m.vis.global_.offwidth = SIZE[0]
    m.vis.global_.offheight = SIZE[1]
    poses = _cameras(cfg, z, np.minimum(times, z["t"][-1]), True)
    with mj.Renderer(m, SIZE[1], SIZE[0], max_geom=6500) as renderer:

        def frame(k):
            return compose(k, z, times, cfg, renderer, poses)

        cover = int(
            np.argmin(abs(times - 0.5 * (z["reshift_start"] + z["rerelease_start"])))
        )
        if preview:
            for t in (
                0.0,
                (z["lift_start"] + z["hold_start"]) / 2,
                z["shift_start"],
                (z["solo_start"] + z["return_start"]) / 2,
                z["regrip_start"],
                times[cover],
                z["signals"]["scores"]["ring"]["last_s"],
                z["final_start"],
                times[-1],
            ):
                j = int(np.argmin(abs(times - t)))
                frame(j).save(DIR / f"{STEM}_{j}.jpg", quality=94)
            return
        with TemporaryDirectory(dir=DIR) as tmp:
            movie = Path(tmp) / (STEM + ".mp4")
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
                    im = frame(k)
                    if k == cover:
                        im.save(movie.with_suffix(".jpg"), quality=95)
                    writer.send(im.tobytes())
                    if k % 100 == 0:
                        print(k, flush=True)
            finally:
                writer.close()
            _verify(movie, len(times))
            movie.replace(DIR / movie.name)
            movie.with_suffix(".jpg").replace(DIR / (STEM + ".jpg"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    main(parser.parse_args().preview)
