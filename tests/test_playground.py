import pytest

from yetsaduck.playground import Playground

UP, LEFT = 265, 263


@pytest.fixture
def ground() -> Playground:
    return Playground("legs")


def obstacle_x(ground, name):
    return ground.robot.data.mocap_pos[ground.robot.model.body(name).mocapid[0]][0]


def test_add_move_and_remove(ground):
    assert ground.execute("add box 0.5 0.2") == "box2 added."
    assert obstacle_x(ground, "box2") == 0.5
    ground.execute("move box2 0.7 0")
    assert obstacle_x(ground, "box2") == 0.7
    ground.execute("remove all")
    assert not any(ground.is_active(name) for name in ground.positions)


def test_spare_obstacles_run_out(ground):
    ground.execute("add wall 1 1")
    assert "No free wall" in ground.execute("add wall 2 2")


def test_obstacles_stay_when_the_robot_changes(ground):
    ground.execute("move pole1 0.33 0")
    ground.execute("robot wheels")
    assert ground.robot.kind == "wheels"
    assert obstacle_x(ground, "pole1") == 0.33


def test_obstacles_stay_after_a_reset(ground):
    ground.execute("move pole1 0.33 0")
    ground.execute("reset")
    assert obstacle_x(ground, "pole1") == 0.33


def test_keys(ground):
    ground.key(UP)
    assert ground.robot.command[0] == 0.15
    ground.key(ord("H"))
    ground.key(LEFT)
    assert ground.robot.command[0] == 0
    assert ground.robot.command[5] == 1.2


@pytest.mark.parametrize("line", ["add", "add box x y", "move nothing 1 1", "robot boat", "fly"])
def test_nonsense_is_answered_and_not_raised(ground, line):
    assert "did not understand" in ground.execute(line)
