"""Do the tables in results/ still come out of this code?

Repeats a sample of the published trials. If a change to the code changes the robot's behaviour,
this fails until the results are generated again: `yetsaduck test all --out results`.
"""

import csv
from pathlib import Path

import pytest

from yetsaduck.experiments import dead_zone, steps

RESULTS = Path(__file__).parent.parent / "results"


def published(name: str) -> list[dict[str, str]]:
    with open(RESULTS / f"{name}.csv") as file:
        return list(csv.DictReader(file))


def test_dead_zone():
    for row in published("dead_zone")[::4]:
        again = dead_zone.trial(row["axis"], float(row["command"]))
        assert again["actual"] == pytest.approx(float(row["actual"]), abs=0.01), row


@pytest.mark.parametrize("robot", steps.ROBOTS)
def test_steps(robot):
    rows = [r for r in published("steps") if r["robot"] == robot and r["run"] == "0"]
    # Only the clear cases: around 0.5 cm, a rounding difference between processors can decide.
    for row in rows:
        height = float(row["step_cm"])
        if height <= 0.25 or height == 1:
            assert steps.trial(robot, height, 0, seed=0)["result"] == row["result"], row
