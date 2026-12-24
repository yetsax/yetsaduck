"""How far does the duck get on ground full of small steps?

Each run uses a new random terrain: 300 overlapping platforms, up to 3 cm high, on 8 m x 8 m. The
centre stays flat, so that the duck starts on level ground. It is the "before" value for the next
goal of the project, training a policy that can handle steps.
"""

from __future__ import annotations

import math

import numpy as np

from yetsaduck.experiments.common import Row, mean, rate_text, run_trials, select, trial_rng
from yetsaduck.robots import WalkingDuck
from yetsaduck.scene import base_spec

MAX_HEIGHTS_CM = (0, 0.5, 1, 2, 3)
HALF_WIDTH = 4.0  # m
CELLS = 400  # per side: one cell is 2 cm
PLATFORMS = 300
FLAT_CENTRE = 0.25  # m, radius
DURATION = 15.0  # s


def stepped_heights(rng: np.random.Generator) -> np.ndarray:
    """Height map between 0 and 1, built from overlapping rectangular platforms."""
    cells_per_metre = CELLS / (2 * HALF_WIDTH)
    heights = np.zeros((CELLS, CELLS))
    for _ in range(PLATFORMS):
        width, depth = rng.uniform(0.2, 0.8, 2) * cells_per_metre
        cx, cy = rng.uniform(0, CELLS, 2)
        x0, x1 = int(max(cx - width / 2, 0)), int(min(cx + width / 2, CELLS))
        y0, y1 = int(max(cy - depth / 2, 0)), int(min(cy + depth / 2, CELLS))
        heights[y0:y1, x0:x1] = rng.uniform(0, 1)
    row, column = np.mgrid[0:CELLS, 0:CELLS]
    from_centre = np.hypot(column - CELLS / 2, row - CELLS / 2) / cells_per_metre
    heights[from_centre < FLAT_CENTRE] = 0
    heights[0, 0] = 1  # MuJoCo scales the map to its highest point: keep that at exactly 1
    return heights


def terrain_spec(rng: np.random.Generator, max_height_cm: float):
    spec = base_spec()
    spec.add_hfield(
        name="steps",
        nrow=CELLS,
        ncol=CELLS,
        size=[HALF_WIDTH, HALF_WIDTH, max_height_cm / 100, 0.1],
        userdata=stepped_heights(rng).ravel().tolist(),
    )
    floor = spec.geom("floor")
    floor.type = floor.type.mjGEOM_HFIELD
    floor.hfieldname = "steps"
    return spec


def trial(max_height_cm: float, run_no: int, seed: int) -> Row:
    rng = trial_rng(seed, run_no)  # the same terrain shape for every height
    spec = terrain_spec(rng, max_height_cm) if max_height_cm else base_spec()
    duck = WalkingDuck(spec)
    duck.reset(heading_deg=trial_rng(seed, run_no, 1).uniform(-180, 180))
    duck.command[0] = 0.15
    while duck.time < DURATION and not duck.has_fallen:
        duck.step()
    return {
        "max_step_cm": max_height_cm,
        "run": run_no,
        "distance_m": round(math.hypot(*duck.position), 3),
        "fell": duck.has_fallen,
        "duration_s": round(duck.time, 2),
    }


def run(runs: int | None = None, seed: int = 0, workers: int | None = None) -> list[Row]:
    jobs = [(height, i, seed) for height in MAX_HEIGHTS_CM for i in range(runs or 40)]
    return run_trials(trial, jobs, workers)


def summary(rows: list[Row]) -> str:
    lines = []
    for height in MAX_HEIGHTS_CM:
        data = select(rows, max_step_cm=height)
        falls = sum(bool(r["fell"]) for r in data)
        lines.append(
            f"steps up to {height:>3} cm  distance {mean(data, 'distance_m'):.2f} m, "
            f"fell {rate_text(falls, len(data))}"
        )
    return "\n".join(lines)


def plot(rows: list[Row], path) -> None:
    from yetsaduck import plots

    fig, axes = plots.figure(1, 2, height=3.9)
    data = [select(rows, max_step_cm=h) for h in MAX_HEIGHTS_CM]
    distance = [100 * mean(d, "distance_m") for d in data]
    falls = [100 * sum(bool(r["fell"]) for r in d) / len(d) for d in data]
    for ax, series, color in zip(axes, (distance, falls), (plots.BLUE, plots.ORANGE), strict=True):
        plots.bars(ax, range(len(data)), series, color, labels=[f"{v:.0f}" for v in series])
        ax.set_xticks(range(len(data)), [f"{h:g}" if h else "flat" for h in MAX_HEIGHTS_CM])
        ax.set_xlabel("Highest step in the terrain (cm)")
    axes[0].set_title(f"Distance in {DURATION:.0f} s (cm)")
    axes[1].set_title("Falls (%)")
    axes[0].set_ylim(0, max(distance) * 1.12)
    axes[1].set_ylim(0, 112)
    plots.save(
        fig,
        path,
        "On random steps the duck barely gets away from the start",
        f"{len(data[0])} random terrains per height.",
    )
