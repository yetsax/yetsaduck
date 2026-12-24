"""Autonomous inspection tour through a mini factory.

Two layers share the work:

    Navigator (this file, simple rules)   "Where do I go? Is something in the way?"  -> command
    WalkingDuck (learned policy)          "How do I step to follow this command?"    -> joints

The navigator knows the four stations, but not the obstacles. It only sees them through three
distance sensors on the trunk.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import mujoco
import numpy as np

from yetsaduck.robots import Robot, WalkingDuck, angle_difference
from yetsaduck.scene import Obstacle, add_obstacles, base_spec


@dataclass(frozen=True)
class Station:
    name: str
    pos: tuple[float, float]
    color: tuple[float, float, float]


STATIONS = (
    Station("Assembly", (1.0, 0.0), (0.2, 0.75, 0.35)),
    Station("Quality check", (1.0, 1.0), (0.2, 0.45, 0.9)),
    Station("Warehouse", (0.0, 1.0), (0.95, 0.6, 0.1)),
    Station("Charging", (0.0, 0.0), (0.6, 0.6, 0.6)),
)

_GREY, _DARK, _WOOD = (0.55, 0.57, 0.6), (0.3, 0.32, 0.36), (0.6, 0.45, 0.3)

# The sensors look out at a height of about 20 cm. Anything lower is invisible to the robot: in the
# first version the conveyor was 16 cm high and the duck walked straight into it.
FACTORY = (
    # on the route, unknown to the navigator
    Obstacle("machine", "box", (0.5, 0.0, 0.15), (0.08, 0.12, 0.15), (0.85, 0.3, 0.2)),
    Obstacle("pole", "cylinder", (1.0, 0.5, 0.15), (0.04, 0.15), (0.9, 0.8, 0.1)),
    Obstacle("surprise_box", "box", (0.5, 1.0, 0.15), (0.07, 0.07, 0.15), (0.55, 0.35, 0.75)),
    # the rest of the factory
    Obstacle("conveyor", "box", (0.4, 0.5, 0.15), (0.18, 0.06, 0.15), _DARK),
    Obstacle("shelf_1", "box", (-0.4, 1.0, 0.2), (0.06, 0.2, 0.2), _WOOD),
    Obstacle("shelf_2", "box", (-0.4, 0.5, 0.2), (0.06, 0.2, 0.2), _WOOD),
    Obstacle("wall_front", "box", (1.5, 0.5, 0.15), (0.02, 1.02, 0.15), _GREY),
    Obstacle("wall_back", "box", (-0.55, 0.5, 0.15), (0.02, 1.02, 0.15), _GREY),
    Obstacle("wall_right", "box", (0.475, -0.5, 0.15), (1.0, 0.02, 0.15), _GREY),
    Obstacle("wall_left", "box", (0.475, 1.5, 0.15), (1.0, 0.02, 0.15), _GREY),
    *(
        Obstacle(f"station_{i}", "marker", (*s.pos, 0.001), (0.1,), s.color)
        for i, s in enumerate(STATIONS)
    ),
)

SENSOR_ANGLES = {"front": 0, "left": 35, "right": -35}  # degrees
SENSOR_RANGE = 1.0  # m, everything further away counts as free


def _add_distance_sensors(spec: mujoco.MjSpec) -> None:
    trunk = spec.body("trunk_assembly")
    for name, angle in SENSOR_ANGLES.items():
        # A rangefinder measures along the z axis of its site. Tip z forward first, but only by
        # 86 degrees: the beam then points 4 degrees up and does not hit the floor when the robot
        # sways. After that, turn it to the side.
        yaw, tip = math.radians(angle) / 2, math.radians(86) / 2
        quat = np.zeros(4)
        mujoco.mju_mulQuat(
            quat,
            np.array([math.cos(yaw), 0, 0, math.sin(yaw)]),
            np.array([math.cos(tip), 0, math.sin(tip), 0]),
        )
        trunk.add_site(
            name=f"eye_{name}",
            pos=[0.05, 0, 0.05],
            quat=list(quat),
            size=[0.006] * 3,
            rgba=[1, 0.9, 0, 1],
        )
        sensor = spec.add_sensor(
            name=f"distance_{name}",
            type=mujoco.mjtSensor.mjSENS_RANGEFINDER,
            objtype=mujoco.mjtObj.mjOBJ_SITE,
            objname=f"eye_{name}",
        )
        sensor.intprm[0] = 1  # return the distance only


def factory_spec() -> mujoco.MjSpec:
    spec = base_spec()
    add_obstacles(spec, FACTORY)
    _add_distance_sensors(spec)
    return spec


class State(Enum):
    GO = "GO"
    AVOID = "AVOID"
    INSPECT = "INSPECT"
    DONE = "DONE"


@dataclass
class Navigator:
    """Rule-based upper layer. Call `update()` once before every control step."""

    robot: Robot
    verbose: bool = False
    state: State = State.GO
    target: int = 0  # index into STATIONS
    side: int = 0  # which way to avoid: +1 = left, -1 = right
    avoided: int = 0
    events: list[tuple[float, str]] = field(default_factory=list)
    _state_since: float = 0.0
    _last_check: tuple[float, float, float] = (0.0, 0.0, 0.0)  # time, x, y

    def distance(self, sensor: str) -> float:
        value = float(self.robot.data.sensor(f"distance_{sensor}").data[0])
        return SENSOR_RANGE if value < 0 or value > SENSOR_RANGE else value  # -1 = nothing hit

    def _switch(self, state: State, message: str = "") -> None:
        now = self.robot.time
        self.state, self._state_since = state, now
        self._last_check = (now, *self.robot.position)
        if message:
            self.events.append((round(now, 1), message))
            if self.verbose:
                print(f"  [{now:5.1f} s] {message}", flush=True)

    def update(self) -> None:
        robot = self.robot
        command = robot.command
        command[:] = 0
        if self.state is State.DONE:
            return

        elapsed = robot.time - self._state_since
        x, y = robot.position
        station = STATIONS[self.target]
        dx, dy = station.pos[0] - x, station.pos[1] - y
        remaining = math.hypot(dx, dy)

        if self.state is State.INSPECT:  # stand still and look around
            command[5] = 1.2 * math.sin(elapsed * 2.5)
            if elapsed > 3.0:
                self.target += 1
                if self.target == len(STATIONS):
                    self._switch(State.DONE, "Tour completed")
                else:
                    self._switch(State.GO, f"Next target: {STATIONS[self.target].name}")
            return

        if remaining < 0.1:
            self._switch(State.INSPECT, f"Arrived at {station.name}, inspecting")
            return

        # Less than 5 cm in 5 s means we are stuck: try the other side.
        checked_at, last_x, last_y = self._last_check
        if robot.time - checked_at > 5.0:
            if math.hypot(x - last_x, y - last_y) < 0.05:
                self.side = -self.side or 1
                self._switch(State.AVOID, "Stuck, trying the other side")
            self._last_check = (robot.time, x, y)

        front, left, right = (self.distance(s) for s in ("front", "left", "right"))
        if self.state is State.GO and front < min(0.3, remaining):
            self.side = 1 if left > right else -1  # towards the free side
            self.avoided += 1
            direction = "left" if self.side > 0 else "right"
            self._switch(State.AVOID, f"Obstacle at {front:.2f} m, avoiding to the {direction}")

        if self.state is State.AVOID:  # keep the heading and side-step
            elapsed = robot.time - self._state_since
            command[1] = 0.2 * self.side
            command[0] = 0.0 if front > 0.2 else -0.12  # too close: back off a little
            if front > 0.5 and elapsed > 1.0:
                self._switch(State.GO)
            elif elapsed > 1.5 and front > 0.35:
                command[0] = 0.1
            if elapsed > 6.0:
                self._switch(State.GO)
            return

        # GO: turn towards the station and walk. The policy ignores small commands (see the dead
        # zone experiment), so there is no "slowly": either 0.12 to 0.15 m/s, or nothing.
        error = angle_difference(math.degrees(math.atan2(dy, dx)), robot.heading_deg)
        command[2] = np.clip(math.radians(error) * 2.0, -1.0, 1.0)
        if abs(error) < 30:
            command[0] = 0.15 if remaining > 0.25 else 0.12
        elif abs(error) < 60:
            command[0] = 0.12
        if left < 0.15:
            command[1] = -0.2
        elif right < 0.15:
            command[1] = 0.2


@dataclass
class TourResult:
    completed: bool
    outcome: str  # completed, fell, timeout
    duration_s: float
    stations: int
    avoided: int
    track: list[tuple[float, float, float, float, str, float]]  # see TRACK_COLUMNS
    events: list[tuple[float, str]]


TRACK_COLUMNS = ("time", "x", "y", "heading_deg", "state", "front_distance_m")


def run_tour(
    robot: Robot | None = None,
    start: tuple[float, float, float] = (0.0, 0.0, 0.0),
    time_limit: float = 180.0,
    verbose: bool = False,
    on_step=None,
) -> TourResult:
    """Run one tour. `start` is (x, y, heading in degrees).

    `on_step(robot, navigator, track)` is called after every control step, for viewers and videos.
    Return False from it to stop.
    """
    robot = robot or WalkingDuck(factory_spec())
    robot.reset(*start)
    navigator = Navigator(robot, verbose=verbose)
    track: list[tuple[float, float, float, float, str, float]] = []
    outcome = "timeout"
    while robot.time < time_limit:
        navigator.update()
        robot.step()
        if not track or robot.time - track[-1][0] >= 0.1:
            x, y = robot.position
            track.append(
                (
                    round(robot.time, 2),
                    round(x, 3),
                    round(y, 3),
                    round(robot.heading_deg, 1),
                    navigator.state.value,
                    round(navigator.distance("front"), 3),
                )
            )
        if robot.has_fallen:
            outcome = "fell"
            break
        if navigator.state is State.DONE:
            outcome = "completed"
            break
        if on_step is not None and on_step(robot, navigator, track) is False:
            outcome = "stopped"
            break
    return TourResult(
        completed=outcome == "completed",
        outcome=outcome,
        duration_s=round(robot.time, 2),
        stations=navigator.target,
        avoided=navigator.avoided,
        track=track,
        events=navigator.events,
    )


def save_track(result: TourResult, path: Path) -> None:
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(TRACK_COLUMNS)
        writer.writerows(result.track)
