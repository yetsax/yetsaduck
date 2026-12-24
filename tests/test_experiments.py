import csv

import numpy as np
import pytest

from yetsaduck.experiments import dead_zone, ground, push, replay, steps, terrain
from yetsaduck.experiments.common import run_trials, select, trial_rng, wilson, write_csv


def test_wilson_interval():
    assert wilson(0, 40) == pytest.approx((0.0, 0.0876), abs=1e-3)
    assert wilson(20, 40) == pytest.approx((0.352, 0.648), abs=1e-3)
    assert wilson(40, 40)[1] == 1.0


def test_trial_generators_are_repeatable_and_independent():
    assert trial_rng(0, 1, 2).random() == trial_rng(0, 1, 2).random()
    assert trial_rng(0, 1, 2).random() != trial_rng(0, 2, 1).random()


def test_result_does_not_depend_on_the_number_of_processes():
    jobs = [(20, i, 0) for i in range(4)]
    assert run_trials(push.trial, jobs, workers=1) == run_trials(push.trial, jobs, workers=2)


def test_small_commands_are_ignored():
    assert abs(dead_zone.trial("forward", 0.08)["actual"]) < 0.005
    assert dead_zone.trial("forward", 0.15)["actual"] > 0.07


def test_light_push_is_fine_and_hard_push_is_not():
    assert not any(push.trial(5, i, 0)["fell"] for i in range(3))
    assert all(push.trial(30, i, 0)["fell"] for i in range(3))


def test_ground_settings_do_not_leak_into_the_next_trial():
    before = ground.trial("friction", 0.6, 0, 0)
    ground.trial("friction", 0.05, 0, 0)
    ground.trial("added_mass_g", 1000, 0, 0)
    assert ground.trial("friction", 0.6, 0, 0) == before


def test_flat_step_is_passed_and_high_step_is_not():
    for robot in ("legs", "wheels"):
        assert steps.trial(robot, 0, 0, 0)["result"] == "passed"
        assert steps.trial(robot, 3, 0, 0)["result"] != "passed"


def test_terrain_has_a_flat_start_and_the_right_height():
    heights = terrain.stepped_heights(np.random.default_rng(0))
    middle = terrain.CELLS // 2
    assert (heights[middle - 10 : middle + 10, middle] == 0).all()
    assert heights.max() == 1
    assert np.mean(heights > 0) > 0.5


def test_replay_follows_the_recorded_drive():
    """The recording was made on a Mac with an ARM processor, with the original program."""
    differences = [r["difference_cm"] for r in replay.replay("same start")]
    assert max(differences) < 0.05


def test_csv_round_trip(tmp_path):
    rows = [{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]
    write_csv(rows, tmp_path / "t.csv")
    with open(tmp_path / "t.csv") as file:
        assert [r["b"] for r in csv.DictReader(file)] == ["x", "y"]
    assert select(rows, a=2) == [rows[1]]
