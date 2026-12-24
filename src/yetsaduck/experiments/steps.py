"""Which step can the robot climb? Legs against wheels.

The robot starts about 40 cm in front of a step and walks towards it at 0.15 m/s for up to 15 s.
Start position and heading vary a little, so that a result is not a lucky footstep.

There is a third version, "legs+feel". In the original code the policy gets a "foot on the ground"
signal only from the floor, so a foot on the step counts as "in the air". Is that why the duck gets
stuck? "legs+feel" also reports contact with the step, and nothing else changes.
"""

from __future__ import annotations

from functools import cache

from yetsaduck.experiments.common import Row, rate_text, run_trials, select, trial_rng, wilson
from yetsaduck.robots import Robot, WalkingDuck, WheeledDuck, steer_straight
from yetsaduck.scene import add_obstacles, base_spec, step_obstacle

HEIGHTS_CM = (0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3)
ROBOTS = ("legs", "legs+feel", "wheels")
STEP_X, STEP_END = 0.45, 0.45 + 0.06
TIME_LIMIT = 15.0


@cache
def _robot(name: str, height_cm: float) -> Robot:
    spec = base_spec()
    add_obstacles(spec, [step_obstacle(height_cm, STEP_X)])
    if name == "wheels":
        return WheeledDuck(spec)
    return WalkingDuck(spec, feel_obstacles=name == "legs+feel")


def trial(robot_name: str, height_cm: float, run_no: int, seed: int) -> Row:
    # The robot is not part of the key: all robots get the same start positions.
    rng = trial_rng(seed, HEIGHTS_CM.index(height_cm), run_no)
    robot = _robot(robot_name, height_cm)
    robot.reset(rng.uniform(-0.03, 0.03), rng.uniform(-0.05, 0.05), rng.uniform(-8, 8))
    result, furthest = "stuck", robot.position[0]
    while robot.time < TIME_LIMIT:
        steer_straight(robot, 0.15)
        robot.step()
        furthest = max(furthest, robot.position[0])
        if robot.has_fallen:
            result = "fell"
            break
        if robot.position[0] > STEP_END + 0.05:  # trunk is 5 cm behind the step
            result = "passed"
            break
    return {
        "robot": robot_name,
        "step_cm": height_cm,
        "run": run_no,
        "result": result,
        "duration_s": round(robot.time, 2),
        "furthest_x_m": round(furthest, 3),
    }


def run(runs: int | None = None, seed: int = 0, workers: int | None = None) -> list[Row]:
    jobs = [
        (robot, height, i, seed)
        for robot in ROBOTS
        for height in HEIGHTS_CM
        for i in range(runs or 40)
    ]
    return run_trials(trial, jobs, workers)


def _passed(rows: list[Row], robot: str, height: float) -> tuple[int, int]:
    data = select(rows, robot=robot, step_cm=height)
    return sum(r["result"] == "passed" for r in data), len(data)


def summary(rows: list[Row]) -> str:
    lines = []
    for robot in ROBOTS:
        for height in HEIGHTS_CM:
            data = select(rows, robot=robot, step_cm=height)
            fell = sum(r["result"] == "fell" for r in data)
            lines.append(
                f"{robot:9} {height:>4} cm  passed {rate_text(*_passed(rows, robot, height))}, "
                f"fell {fell}"
            )
    return "\n".join(lines)


def plot(rows: list[Row], path) -> None:
    from yetsaduck import plots

    fig, (ax,) = plots.figure(1, 1, height=4.2, width=8)
    styles = {
        "legs": (plots.BLUE, "Legs (learned policy)"),
        "legs+feel": (plots.AQUA, "Legs that feel the step"),
        "wheels": (plots.ORANGE, "Wheels (no learning)"),
    }
    for name, (color, label) in styles.items():
        counts = [_passed(rows, name, h) for h in HEIGHTS_CM]
        intervals = [wilson(*c) for c in counts]
        ax.fill_between(
            HEIGHTS_CM,
            *([100 * i[k] for i in intervals] for k in (0, 1)),
            color=color,
            alpha=0.10,
            lw=0,
        )
        plots.line(ax, HEIGHTS_CM, [100 * p / n for p, n in counts], color, label=label)
    ax.set_xlabel("Step height (cm)")
    ax.set_ylabel("Passed (%)")
    ax.set_ylim(-3, 103)
    ax.set_xlim(0, HEIGHTS_CM[-1])
    ax.legend(frameon=False, loc="upper right")
    runs = len(select(rows, robot="legs", step_cm=1))
    plots.save(
        fig,
        path,
        "One centimetre is enough to stop both robots",
        f"{runs} runs per height and robot. Band: 95 % confidence interval.",
    )
