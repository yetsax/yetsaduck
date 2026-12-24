import math

import numpy as np
import pytest

from yetsaduck.robots import WalkingDuck, WheeledDuck, angle_difference
from yetsaduck.scene import add_obstacles, base_spec, step_obstacle


def walk(robot, seconds, **command):
    names = ("forward", "sideways", "turn")
    robot.reset()
    for name, value in command.items():
        robot.command[names.index(name)] = value
    path = []
    while robot.time < seconds:
        robot.step()
        path.append(robot.position)
    return np.array(path)


def test_observation_has_the_layout_of_the_network(duck):
    duck.reset()
    observation = duck.observation()
    assert observation.shape == (101,)
    assert observation.dtype == np.float32
    assert np.isfinite(observation).all()


def test_stands_still_without_a_command(duck):
    walk(duck, 3.0)
    assert not duck.has_fallen
    assert math.hypot(*duck.position) < 0.03


def test_walks_forward(duck):
    walk(duck, 5.0, forward=0.15)
    assert not duck.has_fallen
    assert duck.position[0] > 0.3
    assert abs(duck.position[1]) < 0.15


def test_turns_left_for_a_positive_command(duck):
    walk(duck, 2.0, turn=1.0)
    assert duck.heading_deg > 45


def test_same_commands_give_exactly_the_same_path(duck):
    first = walk(duck, 4.0, forward=0.15, turn=0.3)
    second = walk(duck, 4.0, forward=0.15, turn=0.3)
    fresh = walk(WalkingDuck(), 4.0, forward=0.15, turn=0.3)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first, fresh)


def test_joint_targets_never_move_faster_than_the_servo(duck):
    duck.reset()
    duck.command[0] = 0.15
    previous = duck.data.ctrl.copy()
    for _ in range(100):
        duck.step()
        change = np.abs(duck.data.ctrl - previous).max()
        assert change <= duck.MAX_JOINT_SPEED * 0.02 + 1e-9
        previous = duck.data.ctrl.copy()


def test_reset_uses_the_given_pose(duck):
    duck.reset(x=0.2, y=-0.1, heading_deg=90)
    assert duck.position == pytest.approx((0.2, -0.1))
    assert duck.heading_deg == pytest.approx(90)
    assert duck.uprightness == pytest.approx(1, abs=0.01)


def test_wheels_understand_the_same_command():
    robot = WheeledDuck()
    walk(robot, 4.0, forward=0.15)
    assert not robot.has_fallen
    assert robot.position[0] == pytest.approx(0.6, abs=0.08)
    walk(robot, 1.0, turn=1.0)
    assert robot.heading_deg > 30


def test_feeling_obstacles_only_changes_the_contact_signal():
    def standing_on_a_step(feel):
        spec = base_spec()
        add_obstacles(spec, [step_obstacle(0.5, x=0.0)])
        duck = WalkingDuck(spec, feel_obstacles=feel)
        for _ in range(25):
            duck.physics()
        return duck._foot_contacts()

    assert standing_on_a_step(feel=False) == [False, False]
    assert any(standing_on_a_step(feel=True))


@pytest.mark.parametrize(
    ("target", "current", "expected"), [(10, 350, 20), (350, 10, -20), (0, 0, 0), (90, -90, -180)]
)
def test_angle_difference_takes_the_short_way(target, current, expected):
    assert angle_difference(target, current) == expected
