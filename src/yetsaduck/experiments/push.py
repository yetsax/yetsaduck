"""How hard can you push the duck before it falls?

The duck walks slowly. After about 2 s a sideways force hits the trunk for 0.1 s, from a random
side and at a random moment of the walking cycle. Then we watch for 3 s.
"""

from __future__ import annotations

from functools import cache

from yetsaduck.experiments.common import Row, rate_text, run_trials, select, trial_rng, wilson
from yetsaduck.robots import WalkingDuck

FORCES = (0, 5, 10, 12, 14, 16, 18, 20, 22, 24, 26, 30)  # N
PUSH_DURATION = 0.1  # s
WATCH = 3.0  # s
TRAINED_UP_TO = 1.0  # m/s, largest random push during training (joystick.py, push_config)


@cache
def _duck() -> WalkingDuck:
    return WalkingDuck()


def mass() -> float:
    return float(_duck().model.body_subtreemass[1])


def trial(force: float, run_no: int, seed: int) -> Row:
    rng = trial_rng(seed, FORCES.index(force), run_no)
    duck = _duck()
    duck.reset(heading_deg=rng.uniform(-5, 5))
    side = 1 if rng.random() < 0.5 else -1
    start = 2.0 + rng.uniform(0, 0.54)  # anywhere within one walking cycle
    duck.command[0] = 0.1
    fell = False
    while duck.time < start + PUSH_DURATION + WATCH and not fell:
        pushing = start <= duck.time < start + PUSH_DURATION
        duck.data.xfrc_applied[duck.trunk, 1] = side * force if pushing else 0.0
        duck.step()
        fell = duck.has_fallen
    duck.data.xfrc_applied[:] = 0
    return {
        "force_N": force,
        "run": run_no,
        "side": "left" if side > 0 else "right",
        "push_at_s": round(start, 3),
        "velocity_change_m_s": round(force * PUSH_DURATION / mass(), 3),
        "fell": fell,
    }


def run(runs: int | None = None, seed: int = 0, workers: int | None = None) -> list[Row]:
    jobs = [(force, i, seed) for force in FORCES for i in range(runs or 50)]
    return run_trials(trial, jobs, workers)


def _falls(rows: list[Row], force: float) -> tuple[int, int]:
    data = select(rows, force_N=force)
    return sum(bool(r["fell"]) for r in data), len(data)


def summary(rows: list[Row]) -> str:
    return "\n".join(
        f"{force:>3} N  ({force * PUSH_DURATION / mass():.2f} m/s)  fell "
        f"{rate_text(*_falls(rows, force))}"
        for force in FORCES
    )


def plot(rows: list[Row], path) -> None:
    from yetsaduck import plots

    fig, (ax,) = plots.figure(1, 1, height=4.2, width=8)
    counts = [_falls(rows, force) for force in FORCES]
    rates = [100 * fell / total for fell, total in counts]
    intervals = [wilson(*c) for c in counts]
    low, high = ([100 * i[k] for i in intervals] for k in (0, 1))
    ax.fill_between(FORCES, low, high, color=plots.BLUE, alpha=0.12, lw=0)
    plots.line(ax, FORCES, rates, plots.BLUE)
    limit = TRAINED_UP_TO * mass() / PUSH_DURATION
    ax.axvline(limit, **plots.REFERENCE)
    ax.annotate(
        "largest push\nin training: 1 m/s",
        (limit, 12),
        (8, 0),
        textcoords="offset points",
        color=plots.MUTED,
        va="center",
    )
    ax.set_xlabel(f"Sideways push for {PUSH_DURATION} s (N)")
    ax.set_ylabel("Falls (%)")
    ax.set_ylim(-3, 103)
    ax.set_xlim(0, FORCES[-1])
    runs = counts[0][1]
    plots.save(
        fig,
        path,
        "Falls start just below the hardest push it saw in training",
        f"{runs} runs per force. Band: 95 % confidence interval.",
    )
