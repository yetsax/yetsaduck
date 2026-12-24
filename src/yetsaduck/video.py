"""Render the inspection tour to a video file, without opening a window.

Needs ffmpeg. On a Linux machine without a screen, set MUJOCO_GL=egl.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import matplotlib
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from yetsaduck import overlay
from yetsaduck.robots import WalkingDuck
from yetsaduck.tour import STATIONS, State, TourResult, factory_spec, run_tour

WIDTH, HEIGHT, FPS = 1280, 720, 50  # one frame per control step


def studio(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    """Nicer light and floor for pictures. Changes nothing about the physics."""
    spec.visual.global_.offwidth, spec.visual.global_.offheight = WIDTH, HEIGHT
    spec.visual.headlight.ambient = [0.38, 0.38, 0.40]
    spec.visual.headlight.diffuse = [0.25, 0.25, 0.25]
    spec.visual.quality.shadowsize = 8192
    spec.visual.quality.offsamples = 8
    for texture in spec.textures:
        if texture.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            texture.rgb1 = texture.rgb2 = [0.93, 0.94, 0.95]
        elif texture.name == "groundplane":
            texture.rgb1, texture.rgb2 = [0.90, 0.91, 0.92], [0.86, 0.87, 0.885]
            texture.markrgb = [0.80, 0.81, 0.83]
    spec.worldbody.add_light(
        pos=[-0.6, -0.8, 3.0],
        dir=[0.35, 0.42, -1.0],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.52, 0.51, 0.49],
        castshadow=True,
    )
    return spec


def _font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name), size)


def _caption(frame: np.ndarray, time: float, nav) -> np.ndarray:
    """Status line at the bottom: what the navigator does, and for which station."""
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    text = {
        State.GO: "walking to",
        State.AVOID: "avoiding an obstacle on the way to",
        State.INSPECT: "inspecting",
        State.DONE: "tour completed",
    }[nav.state]
    if nav.state is not State.DONE:
        text += f" {STATIONS[nav.target].name}"
    color = tuple(int(255 * c) for c in overlay.STATE_COLORS[nav.state])
    top = HEIGHT - 62
    width = 150 + draw.textlength(text, _font(22, bold=False)) + 110
    draw.rounded_rectangle((24, top, 24 + width, top + 42), 10, fill=(255, 255, 255))
    draw.rounded_rectangle((24, top, 24 + 128, top + 42), 10, fill=color)
    draw.text((88, top + 21), nav.state.value, "white", _font(20), anchor="mm")
    draw.text((166, top + 21), text, (25, 25, 25), _font(22, bold=False), anchor="lm")
    draw.text((24 + width - 14, top + 21), f"{time:.0f} s", (110, 110, 110), _font(20), anchor="rm")
    return np.asarray(image)


def camera() -> mujoco.MjvCamera:
    view = mujoco.MjvCamera()
    view.lookat[:] = [0.47, 0.42, 0.0]
    view.distance, view.elevation, view.azimuth = 2.5, -50, 90
    return view


def record_tour(path: Path, speed: int = 2) -> TourResult:
    """Record one tour. `speed` = 2 plays it at double speed."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("Recording needs ffmpeg. macOS: brew install ffmpeg")
    path.parent.mkdir(parents=True, exist_ok=True)
    duck = WalkingDuck(studio(factory_spec()))
    renderer = mujoco.Renderer(duck.model, HEIGHT, WIDTH, max_geom=4000)
    # fmt: off
    encoder = subprocess.Popen(
        [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
        stdin=subprocess.PIPE,
    )
    # fmt: on
    view, count = camera(), 0

    def add_frame(robot, nav, track):
        nonlocal count
        count += 1
        if count % speed == 0:
            renderer.update_scene(robot.data, view)
            overlay.draw(renderer.scene, robot, nav, track, labels=False)
            encoder.stdin.write(_caption(renderer.render(), robot.time, nav).tobytes())

    result = run_tour(duck, on_step=add_frame)
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise SystemExit("ffmpeg could not write the video")
    renderer.close()
    return result
