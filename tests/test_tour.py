import pytest

from yetsaduck.robots import WalkingDuck
from yetsaduck.tour import FACTORY, SENSOR_RANGE, Navigator, State, factory_spec, run_tour


@pytest.fixture(scope="module")
def factory_duck() -> WalkingDuck:
    return WalkingDuck(factory_spec())


def test_sensors_see_the_machine_and_the_free_space(factory_duck):
    factory_duck.reset()
    nav = Navigator(factory_duck)
    machine = next(item for item in FACTORY if item.name == "machine")
    gap = machine.pos[0] - machine.size[0]
    assert nav.distance("front") == pytest.approx(gap, abs=0.08)
    factory_duck.reset(heading_deg=-90)  # nothing but the wall, half a metre away
    assert 0.3 < nav.distance("front") <= SENSOR_RANGE


def test_side_steps_when_something_is_in_the_way(factory_duck):
    factory_duck.reset(x=0.2)
    nav = Navigator(factory_duck)
    nav.update()
    assert nav.state is State.AVOID
    assert abs(factory_duck.command[1]) == pytest.approx(0.2)


@pytest.mark.parametrize("start", [(0, 0, 0), (0.05, -0.08, 170)])
def test_tour_reaches_all_stations(factory_duck, start):
    result = run_tour(factory_duck, start)
    assert result.completed, result.events[-3:]
    assert result.stations == 4
    assert result.avoided >= 3


def test_on_step_can_stop_the_tour(factory_duck):
    assert run_tour(factory_duck, on_step=lambda *_: False).outcome == "stopped"
