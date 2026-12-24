"""Does the duck walk as fast as it is told to?

Each command is held for 5 s. The first second is ignored (the duck is still accelerating); the
average speed after that is compared with the command. There is no randomness, so one run per
command is enough.
"""

from __future__ import annotations

import math
from functools import cache

import numpy as np

from yetsaduck.experiments.common import Row, run_trials, select
from yetsaduck.robots import WalkingDuck, angle_difference

DURATION, WARM_UP = 5.0, 1.0  # s

AXES = {  # name: (index in the command, unit, tested values)
    "forward": (0, "m/s", np.round(np.arange(0.0, 0.151, 0.01), 2).tolist()),
    "sideways": (1, "m/s", np.round(np.arange(0.0, 0.201, 0.01), 2).tolist()),
    "turn": (2, "rad/s", np.round(np.arange(0.0, 1.01, 0.05), 2).tolist()),
}


@cache
def _duck() -> WalkingDuck:
    return WalkingDuck()


def trial(axis: str, value: float) -> Row:
    duck = _duck()
    duck.reset()
    duck.command[AXES[axis][0]] = value
    while duck.time < WARM_UP:
        duck.step()
    x0, y0 = duck.position
    last_heading, turned = duck.heading_deg, 0.0
    while duck.time < DURATION:
        duck.step()
        turned += angle_difference(duck.heading_deg, last_heading)
        last_heading = duck.heading_deg
    x1, y1 = duck.position
    seconds = DURATION - WARM_UP
    actual = {
        "forward": (x1 - x0) / seconds,
        "sideways": (y1 - y0) / seconds,
        "turn": math.radians(turned) / seconds,
    }[axis]
    return {"axis": axis, "unit": AXES[axis][1], "command": value, "actual": round(actual, 4)}


def run(runs: int | None = None, seed: int = 0, workers: int | None = None) -> list[Row]:
    jobs = [(axis, value) for axis, (_, _, values) in AXES.items() for value in values]
    return run_trials(trial, jobs, workers)


def threshold(rows: list[Row], axis: str) -> float:
    """Smallest command that moves the duck at more than 10 % of the commanded speed."""
    return min(
        r["command"] for r in select(rows, axis=axis) if r["actual"] > 0.1 * r["command"] > 0
    )


def summary(rows: list[Row]) -> str:
    lines = []
    for axis, (_, unit, _) in AXES.items():
        top = select(rows, axis=axis)[-1]
        lines.append(
            f"{axis:9} moves from {threshold(rows, axis):.2f} {unit}, reaches "
            f"{top['actual'] / top['command']:.0%} of the largest command ({top['command']} {unit})"
        )
    return "\n".join(lines)


def plot(rows: list[Row], path) -> None:
    from yetsaduck import plots

    fig, axes = plots.figure(1, 3, height=3.9)
    for ax, (axis, (_, unit, _)) in zip(axes, AXES.items(), strict=True):
        data = select(rows, axis=axis)
        commands = [r["command"] for r in data]
        start = threshold(rows, axis)
        ax.axvspan(0, start, color=plots.WASH, lw=0)
        ax.plot(commands, commands, **plots.REFERENCE)
        plots.line(ax, commands, [r["actual"] for r in data], plots.BLUE)
        ax.set_title(f"{axis.capitalize()} ({unit})")
        ax.set_xlabel("Command")
        ax.set_xlim(0, commands[-1] * 1.04)
        ax.set_ylim(-0.03 * commands[-1], commands[-1] * 1.04)
        if start > 0.3 * commands[-1]:  # otherwise the text is wider than the area
            ax.text(start / 2, commands[-1] * 0.8, "ignored", ha="center", color=plots.MUTED)
    axes[0].set_ylabel("Actual speed")
    x = AXES["forward"][2][-1]
    axes[0].annotate(
        "ideal",
        (x * 0.8, x * 0.8),
        (-6, 4),
        textcoords="offset points",
        ha="right",
        color=plots.MUTED,
    )
    plots.save(fig, path, "Small commands are ignored, larger ones are only partly followed")
