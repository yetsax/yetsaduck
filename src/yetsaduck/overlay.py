"""Draw what the navigator is thinking into the 3D view: track, target, direction, state.

These shapes are only painted. They are not part of the physics. The same code serves the live
viewer (viewer.user_scn) and the video renderer (renderer.scene).
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from yetsaduck.robots import Robot
from yetsaduck.tour import STATIONS, Navigator, State

GEOM = mujoco.mjtGeom
STATE_COLORS = {
    State.GO: (0.15, 0.49, 0.88),
    State.AVOID: (0.96, 0.45, 0.19),
    State.INSPECT: (0.0, 0.72, 0.58),
    State.DONE: (0.5, 0.5, 0.5),
}


def _shape(scene: mujoco.MjvScene, kind, size, pos, rgba, label: str = ""):
    if scene.ngeom >= scene.maxgeom:
        return None
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        kind,
        np.array(size, dtype=float),
        np.array(pos, dtype=float),
        np.eye(3).ravel(),
        np.array(rgba, dtype=np.float32),
    )
    geom.label = label
    scene.ngeom += 1
    return geom


def draw(scene: mujoco.MjvScene, robot: Robot, nav: Navigator, track, labels: bool = True) -> None:
    color = STATE_COLORS[nav.state]
    recent = track[-700:]
    for point in recent:
        dot = STATE_COLORS[State(point[4])]
        _shape(scene, GEOM.mjGEOM_SPHERE, [0.006, 0, 0], [point[1], point[2], 0.004], [*dot, 1])

    x, y = robot.position
    if nav.state is not State.DONE:
        station = STATIONS[nav.target]
        tx, ty = station.pos
        pulse = 0.5 + 0.5 * math.sin(robot.time * 6)
        rgba = [*station.color, 0.35 + 0.5 * pulse]
        _shape(scene, GEOM.mjGEOM_CYLINDER, [0.1, 0.004, 0], [tx, ty, 0.004], rgba)
        label = f"TARGET: {station.name}" if labels else ""
        if labels:
            _shape(
                scene, GEOM.mjGEOM_SPHERE, [0.03, 0, 0], [tx, ty, 0.3], [*station.color, 1], label
            )

        arrow = _shape(scene, GEOM.mjGEOM_ARROW, [0, 0, 0], [0, 0, 0], [*color, 0.9])
        if arrow is not None:
            direction = np.array([tx - x, ty - y, 0.0])
            direction /= max(np.linalg.norm(direction), 1e-6)
            base = np.array([x, y, 0.36])
            mujoco.mjv_connector(
                arrow, GEOM.mjGEOM_ARROW, 0.012, base + 0.04 * direction, base + 0.2 * direction
            )
    if labels:
        _shape(scene, GEOM.mjGEOM_SPHERE, [0.012, 0, 0], [x, y, 0.42], [*color, 1], nav.state.value)
