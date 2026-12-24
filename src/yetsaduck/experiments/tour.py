"""Does the autonomous tour also work from other starting points?

One successful run could be luck. So we start the tour many times, from a random position within
10 cm of the charging station and with a random heading, and count how often it is completed.
"""

from __future__ import annotations

from collections import Counter
from functools import cache

import numpy as np

from yetsaduck.experiments.common import Row, rate_text, run_trials, trial_rng
from yetsaduck.robots import WalkingDuck
from yetsaduck.tour import FACTORY, STATIONS, TourResult, factory_spec, run_tour


@cache
def _duck() -> WalkingDuck:
    return WalkingDuck(factory_spec())


def _start(run_no: int, seed: int) -> tuple[float, float, float]:
    rng = trial_rng(seed, run_no)
    return rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1), rng.uniform(-180, 180)


def trial(run_no: int, seed: int) -> Row:
    start = _start(run_no, seed)
    result = run_tour(_duck(), start)
    return {
        "run": run_no,
        "start_x_m": round(start[0], 3),
        "start_y_m": round(start[1], 3),
        "start_heading_deg": round(start[2], 1),
        "outcome": result.outcome,
        "stations": result.stations,
        "duration_s": result.duration_s,
        "avoided": result.avoided,
    }


def run(runs: int | None = None, seed: int = 0, workers: int | None = None) -> list[Row]:
    return run_trials(trial, [(i, seed) for i in range(runs or 100)], workers)


def summary(rows: list[Row]) -> str:
    outcomes = Counter(r["outcome"] for r in rows)
    durations = [r["duration_s"] for r in rows if r["outcome"] == "completed"]
    lines = [f"completed {rate_text(outcomes['completed'], len(rows))}"]
    if durations:
        lines.append(
            f"duration  median {np.median(durations):.0f} s, "
            f"from {min(durations):.0f} s to {max(durations):.0f} s"
        )
    lines += [f"{name}: {n}" for name, n in outcomes.items() if name != "completed"]
    return "\n".join(lines)


def plot(rows: list[Row], path) -> None:
    """Map with the tracks of the first runs. The tours are repeated for this, see run()."""
    seed = 0
    tracks = [run_tour(_duck(), _start(i, seed)) for i in range(min(20, len(rows)))]
    completed = sum(track.completed for track in tracks)
    plot_map(tracks, path, f"{completed} of {len(tracks)} random starts, all four stations")


def plot_map(results: list[TourResult], path, title: str) -> None:
    from matplotlib.patches import Circle, Rectangle

    from yetsaduck import plots

    fig, (ax,) = plots.figure(1, 1, height=7.2, width=7)
    for item in FACTORY:
        x, y = item.pos[:2]
        if item.shape == "box":
            w, h = item.size[:2]
            ax.add_patch(Rectangle((x - w, y - h), 2 * w, 2 * h, color=plots.SOLID, lw=0))
        elif item.shape == "cylinder":
            ax.add_patch(Circle((x, y), item.size[0], color=plots.SOLID, lw=0))
    for station in STATIONS:
        ax.add_patch(Circle(station.pos, 0.1, color=plots.WASH, lw=0))
    for result in results:
        xs, ys = [p[1] for p in result.track], [p[2] for p in result.track]
        ax.plot(xs, ys, color=plots.BLUE, lw=1.6, alpha=1 if len(results) == 1 else 0.45)
    offsets = {
        "Assembly": (0, -0.17),
        "Quality check": (0, 0.17),
        "Warehouse": (0, 0.17),
        "Charging": (0, -0.17),
    }
    for number, station in enumerate(STATIONS, 1):
        dx, dy = offsets[station.name]
        ax.text(
            station.pos[0] + dx,
            station.pos[1] + dy,
            f"{number}  {station.name}",
            ha="center",
            va="center",
            color=plots.INK,
            weight="bold",
        )
    ax.set_aspect("equal")
    ax.set_xlim(-0.6, 1.55)
    ax.set_ylim(-0.55, 1.55)
    ax.grid(False)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    plots.save(fig, path, title, "The duck does not know the grey obstacles. It only senses them.")
