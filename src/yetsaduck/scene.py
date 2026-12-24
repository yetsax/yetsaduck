"""Build MuJoCo scenes: the original robot on flat ground, plus our own obstacles."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import mujoco

from yetsaduck.upstream import robot_scene

GEOM = mujoco.mjtGeom

# Collision bits. Two geoms touch if contype of one shares a bit with conaffinity of the other.
FEET = 1  # what the original model uses for the soles of the feet
BODY = 2  # added here, so that legs, trunk and head can hit things too


@dataclass(frozen=True)
class Obstacle:
    """Something in the way of the robot. All lengths in metres."""

    name: str
    shape: Literal["box", "cylinder", "marker"]
    pos: tuple[float, float, float]
    size: tuple[
        float, ...
    ]  # box: three half lengths; cylinder: radius, half height; marker: radius
    color: tuple[float, float, float] = (0.7, 0.7, 0.7)
    pitch_deg: float = 0.0  # tilt, for ramps
    movable: bool = False  # True: can be moved by code while the simulation runs


def base_spec(body_collisions: bool = True) -> mujoco.MjSpec:
    """The original scene as an editable MjSpec.

    In the original model only the soles of the feet collide. That is enough on flat ground, but
    a robot that walks through a wall is not a useful test. So we let the body parts collide with
    the floor and with obstacles (but not with each other).
    """
    spec = mujoco.MjSpec.from_file(str(robot_scene()))
    if body_collisions:
        for geom in spec.geoms:
            is_body_part = geom.type == GEOM.mjGEOM_MESH and geom.group == 2
            # The visual meshes of the feet reach slightly into the floor, so they stay out.
            is_foot = geom.parent.name.startswith("foot_assembly")
            if is_body_part and not is_foot:
                geom.contype, geom.conaffinity = BODY, 0
            if geom.name == "floor":
                geom.conaffinity = BODY
    return spec


def add_obstacles(spec: mujoco.MjSpec, obstacles: Iterable[Obstacle]) -> None:
    for item in obstacles:
        half = math.radians(item.pitch_deg) / 2
        body = spec.worldbody.add_body(
            name=item.name,
            pos=list(item.pos),
            quat=[math.cos(half), 0, -math.sin(half), 0],
            mocap=item.movable,
        )
        rgba = [*item.color, 1]
        solid = {"rgba": rgba, "contype": FEET, "conaffinity": FEET | BODY}
        if item.shape == "box":
            body.add_geom(type=GEOM.mjGEOM_BOX, size=list(item.size), **solid)
        elif item.shape == "cylinder":
            body.add_geom(type=GEOM.mjGEOM_CYLINDER, size=[*item.size, 0], **solid)
        else:  # marker: a coloured spot on the floor, no collision
            size = [item.size[0], 0.001, 0]
            body.add_geom(type=GEOM.mjGEOM_CYLINDER, size=size, rgba=rgba, contype=0, conaffinity=0)


def step_obstacle(height_cm: float, x: float = 0.45, movable: bool = False) -> Obstacle:
    """A 12 cm deep, 50 cm wide step. The box is sunk into the floor so that only
    `height_cm` sticks out."""
    half_height = 0.02
    return Obstacle(
        name="step",
        shape="box",
        pos=(x, 0.0, height_cm / 100 - half_height),
        size=(0.06, 0.25, half_height),
        color=(0.95, 0.6, 0.1),
        movable=movable,
    )
