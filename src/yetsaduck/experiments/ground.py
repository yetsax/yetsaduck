"""What if the real robot differs from the simulated one?

The floor may be more slippery, and batteries and cables add weight. We change one value at a time
and measure how far the duck gets in 8 s at a command of 0.15 m/s.
"""

from __future__ import annotations

from functools import cache

import numpy as np

from yetsaduck.experiments.common import Row, mean, run_trials, select, trial_rng
from yetsaduck.robots import WalkingDuck

DURATION = 8.0  # s
SETTINGS = {
    "friction": (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5),
    "added_mass_g": (0, 100, 200, 400, 600, 800, 1000),
}
# What the policy saw in training (playground/common/randomize.py in the original project)
TRAINED = {"friction": (0.5, 1.0), "added_mass_g": (0, 100)}
ORIGINAL_FRICTION = 0.6


@cache
def _setup() -> tuple[WalkingDuck, list[int], np.ndarray, float, np.ndarray]:
    duck = WalkingDuck()
    soles = ("floor", "left_foot_bottom_tpu", "right_foot_bottom_tpu")
    geoms = [duck.model.geom(name).id for name in soles]
    model = duck.model
    return (
        duck,
        geoms,
        model.geom_friction[geoms].copy(),
        float(model.body_mass[duck.trunk]),
        model.body_inertia[duck.trunk].copy(),
    )


def trial(setting: str, value: float, run_no: int, seed: int) -> Row:
    duck, geoms, friction, trunk_mass, inertia = _setup()
    model = duck.model
    model.geom_friction[geoms] = friction
    model.body_mass[duck.trunk], model.body_inertia[duck.trunk] = trunk_mass, inertia
    if setting == "friction":
        model.geom_friction[geoms, 0] = value  # column 0 = sliding friction
    else:
        new_mass = trunk_mass + value / 1000
        model.body_mass[duck.trunk] = new_mass
        model.body_inertia[duck.trunk] = inertia * new_mass / trunk_mass

    rng = trial_rng(seed, list(SETTINGS).index(setting), SETTINGS[setting].index(value), run_no)
    duck.reset(heading_deg=rng.uniform(-5, 5))
    duck.command[0] = 0.15
    while duck.time < DURATION and not duck.has_fallen:
        duck.step()
    # Only progress in the walking direction counts: sliding sideways is not walking.
    return {
        "setting": setting,
        "value": value,
        "run": run_no,
        "distance_m": round(duck.position[0], 3),
        "fell": duck.has_fallen,
    }


def run(runs: int | None = None, seed: int = 0, workers: int | None = None) -> list[Row]:
    jobs = [
        (setting, value, i, seed)
        for setting, values in SETTINGS.items()
        for value in values
        for i in range(runs or 40)
    ]
    return run_trials(trial, jobs, workers)


def summary(rows: list[Row]) -> str:
    lines = []
    for setting, values in SETTINGS.items():
        for value in values:
            data = select(rows, setting=setting, value=value)
            falls = sum(bool(r["fell"]) for r in data)
            lines.append(
                f"{setting:12} {value:>6}  distance {mean(data, 'distance_m'):.2f} m, "
                f"fell {falls}/{len(data)}"
            )
    return "\n".join(lines)


def plot(rows: list[Row], path) -> None:
    from yetsaduck import plots

    fig, axes = plots.figure(2, 2, height=5.4)
    titles = {"friction": "Floor friction", "added_mass_g": "Added weight on the trunk (g)"}
    for column, (setting, values) in enumerate(SETTINGS.items()):
        data = [select(rows, setting=setting, value=v) for v in values]
        distance = [100 * mean(d, "distance_m") for d in data]
        falls = [100 * sum(bool(r["fell"]) for r in d) / len(d) for d in data]
        positions = range(len(values))
        trained = [
            i for i, v in enumerate(values) if TRAINED[setting][0] <= v <= TRAINED[setting][1]
        ]
        for row, series in enumerate((distance, falls)):
            ax = axes[row * 2 + column]
            ax.axvspan(trained[0] - 0.5, trained[-1] + 0.5, color=plots.WASH, lw=0)
            plots.bars(ax, positions, series, plots.BLUE if row == 0 else plots.ORANGE)
            ax.set_xticks(positions, [f"{v:g}" for v in values])
            ax.set_xlim(-0.6, len(values) - 0.4)
        axes[column].set_title(titles[setting])
        axes[column].set_ylim(0, 100)
        axes[2 + column].set_ylim(0, 100)
        axes[column].text(np.mean(trained), 93, "seen in training", ha="center", color=plots.MUTED)
    axes[0].set_ylabel("Distance in 8 s (cm)")
    axes[2].set_ylabel("Falls (%)")
    runs = len(select(rows, setting="friction", value=0.6))
    plots.save(
        fig,
        path,
        "Slippery floors make it fall, extra weight only slows it down",
        f"{runs} runs per value.",
    )
