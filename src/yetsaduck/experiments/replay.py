"""Is the simulation repeatable, and how sensitive is it?

`teleop_commands.csv` is a drive of almost two minutes, steered by hand with the keyboard. Here the
recorded commands are sent to a new duck, twice:

    same start    exactly the start of the recording: the duck has to walk the same path
    clean start   standing still in the home pose: a tiny difference, 2 ms of motion
"""

from __future__ import annotations

import csv
import math
from functools import cache
from importlib import resources

import mujoco

from yetsaduck.experiments.common import Row, run_trials, select
from yetsaduck.robots import WalkingDuck
from yetsaduck.scene import base_spec

STARTS = ("same start", "clean start")
KEEP_EVERY = 5  # control steps, to keep the table small


@cache
def recording() -> list[dict[str, float]]:
    source = resources.files("yetsaduck").joinpath("teleop_commands.csv")
    with source.open() as file:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(file)]


def _start_like_the_recording(duck: WalkingDuck) -> None:
    """The original program did one physics step first and set the home pose after it, so the
    recording starts 2 ms in and with a small velocity."""
    mujoco.mj_resetData(duck.model, duck.data)
    mujoco.mj_step(duck.model, duck.data)
    home = duck.model.keyframe("home")
    duck.data.qpos[:], duck.data.ctrl[:] = home.qpos, home.ctrl


def replay(start: str) -> list[Row]:
    # The drive was recorded with the unchanged model, so without body collisions.
    duck = WalkingDuck(base_spec(body_collisions=False))
    if start == "same start":
        _start_like_the_recording(duck)
    rows: list[Row] = []
    for number, sample in enumerate(recording()):
        duck.command[:3] = sample["forward"], sample["sideways"], sample["turn"]
        duck.physics()
        x, y = duck.position  # the recording was written between physics and policy
        duck.think()
        if number % KEEP_EVERY and sample is not recording()[-1]:
            continue
        rows.append(
            {
                "start": start,
                "time": sample["time"],
                "x": round(x, 4),
                "y": round(y, 4),
                "difference_cm": round(100 * math.dist((x, y), (sample["x"], sample["y"])), 3),
            }
        )
    return rows


def run(runs: int | None = None, seed: int = 0, workers: int | None = None) -> list[Row]:
    both = run_trials(replay, [(start,) for start in STARTS], workers)
    return [row for rows in both for row in rows]


def summary(rows: list[Row]) -> str:
    lines = [f"recording: {recording()[-1]['time']:.0f} s"]
    for start in STARTS:
        data = [r["difference_cm"] for r in select(rows, start=start)]
        lines.append(
            f"{start:11}  largest difference {max(data):.3f} cm, at the end {data[-1]:.3f} cm"
        )
    return "\n".join(lines)


def plot(rows: list[Row], path) -> None:
    from yetsaduck import plots

    fig, axes = plots.figure(1, 2, height=4.6)
    track, growth = axes
    data = {start: select(rows, start=start) for start in STARTS}
    track.plot(
        [r["x"] for r in recording()],
        [r["y"] for r in recording()],
        color=plots.SOLID,
        lw=6,
        solid_capstyle="round",
        label="Recording",
    )
    for start, color in zip(STARTS, (plots.BLUE, plots.ORANGE), strict=True):
        xs, ys = [r["x"] for r in data[start]], [r["y"] for r in data[start]]
        track.plot(xs, ys, color=color, lw=1.8, label=f"Replay, {start}")
        track.plot(xs[-1], ys[-1], "o", ms=7, color=color, mec=plots.SURFACE, mew=1.5)
        growth.plot(
            [r["time"] for r in data[start]],
            [r["difference_cm"] for r in data[start]],
            color=color,
            lw=2,
        )
    track.set_aspect("equal", adjustable="datalim")
    track.set_title("Path seen from above")
    track.set_xlabel("x (m)")
    track.set_ylabel("y (m)")
    track.legend(frameon=False, loc="best")
    growth.set_title("Distance to the recording (cm)")
    growth.set_xlabel("Time (s)")
    growth.set_xlim(0, recording()[-1]["time"])
    growth.set_ylim(bottom=-2)
    plots.save(
        fig, path, "Same start, same path. A tiny difference at the start does not stay tiny"
    )
