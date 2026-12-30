"""Large continuous front view for projection, with native measured normal force."""

import argparse
import itertools
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg as ff
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from ripple_demo import (
    AMBER,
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
    _graphics,
    _highlight,
    _phase,
    _render,
    put,
    step_at,
    timeline,
    traces,
)

STEM = NAME + "_Focus"


def _verify(movie, count):
    """Check the single camera area, excluding both opaque title strips."""
    stream = ff.read_frames(str(movie), pix_fmt="rgb24")
    shots = []
    seen = 0
    try:
        meta = next(stream)
        if (
            meta["size"] != SIZE
            or meta["fps"] != SIM_HZ
            or abs(meta["duration"] - count / SIM_HZ) >= 0.02
        ):
            raise ValueError("Unexpected preview format")
        for k, data in enumerate(stream):
            image = np.frombuffer(data, dtype=np.uint8).reshape(SIZE[1], SIZE[0], 3)
            camera = image[90:976:5, 30:-30:5]
            if camera.std() < 15 or camera.mean() < 25 or camera.max() < 145:
                raise ValueError(f"Empty camera at {k}")
            if k in (0, count // 2, count - 1):
                shots.append(camera.astype(float))
            seen += 1
    finally:
        stream.close()
    if (
        seen != count
        or len(shots) != 3
        or any(np.mean(np.abs(a - b)) <= 2.0 for a, b in itertools.pairwise(shots))
    ):
        raise ValueError("Missing grasp or release")


def main(preview=False):
    trials = traces()
    z = trials[0]
    times = timeline(trials)
    cfg = _graphics(z["half"])
    m, d, _, _, opt = cfg
    m.vis.quality.shadowsize = 3072
    m.vis.map.znear = 0.006
    m.vis.global_.offwidth = SIZE[0]
    m.vis.global_.offheight = SIZE[1]
    opt.geomgroup[4] = 1
    poses = _cameras(cfg, z, np.minimum(times, z["t"][-1]), True)
    with mj.Renderer(m, SIZE[1], SIZE[0], max_geom=6500) as renderer:

        def frame(k):
            t = times[k]
            i = step_at(z, t)
            _highlight(cfg, z, i)
            pos, az, el, dist = poses[k]
            im = Image.fromarray(_render(renderer, d, opt, pos, az, el, dist * 1.035))
            draw = ImageDraw.Draw(im)
            title, _, _ = _phase(z, z["t"][i])
            draw.rectangle((0, 0, 1919, 82), fill=BG)
            put(draw, 42, 42, "MS-Human-700", 33, WHITE, True)
            put(draw, 373, 42, "双手交替持卷    /    触觉仿真", 28, MUTED)
            put(
                draw,
                1876,
                42,
                f"{t:05.2f}   /   {times[-1]:.2f} s      1.0×",
                29,
                WHITE,
                False,
                "rm",
            )
            draw.rectangle((0, 981, 1919, 1079), fill=BG)
            put(
                draw, 44, 1030, title, 36, TEAL if t < z["return_start"] else BLUE, True
            )
            put(
                draw,
                960,
                1030,
                "正面视角     ·     右手在画面左侧     ·     步长 0.25 ms",
                25,
                MUTED,
                False,
                "mm",
            )
            put(
                draw,
                1876,
                1030,
                f"右无名指法向力     {z['raw'][i, 0, 3]:.3f} N",
                29,
                AMBER,
                True,
                "rm",
            )
            draw.line((0, 983, int(1919 * t / times[-1]), 983), fill=TEAL, width=5)
            return im

        if preview:
            for t in (0.0, 4.8, 9.0, 12.6, 14.30, 18.0):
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
                    if k == round(13.5 * SIM_HZ):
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
