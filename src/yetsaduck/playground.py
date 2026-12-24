"""An obstacle course that can be changed while the robot is walking.

This module holds the logic only: it takes text commands and key presses, and knows nothing about
windows. The window is in viewer.py.

MuJoCo cannot create objects in a running simulation. So all obstacles exist from the beginning,
and the ones that are not in use wait on a parking spot far away.
"""

from __future__ import annotations

from dataclasses import replace

from yetsaduck.robots import ROBOTS, Robot
from yetsaduck.scene import Obstacle, add_obstacles, base_spec, step_obstacle

_BLUE, _RED, _GREY = (0.2, 0.5, 0.9), (0.8, 0.2, 0.3), (0.6, 0.6, 0.65)

COURSE = (
    step_obstacle(1.0),
    Obstacle("ramp", "box", (0.0, -0.6, 0.0), (0.25, 0.15, 0.01), (0.3, 0.7, 0.4), pitch_deg=6),
    Obstacle("box1", "box", (0.35, 0.45, 0.06), (0.06, 0.06, 0.06), _BLUE),
    Obstacle("pole1", "cylinder", (0.8, -0.25, 0.1), (0.03, 0.1), _RED),
    Obstacle("wall1", "box", (1.2, 0.0, 0.08), (0.02, 0.5, 0.08), _GREY),
)
SPARE = (
    Obstacle("box2", "box", (0, 0, 0.06), (0.06, 0.06, 0.06), _BLUE),
    Obstacle("box3", "box", (0, 0, 0.06), (0.06, 0.06, 0.06), _BLUE),
    Obstacle("pole2", "cylinder", (0, 0, 0.1), (0.03, 0.1), _RED),
    Obstacle("wall2", "box", (0, 0, 0.08), (0.02, 0.5, 0.08), _GREY),
)
PARKING_X = 20.0  # m

HELP = """
Click the window, then:  arrow keys = walk,  Q / E = turn,  H = move the head,  any other key = stop

Type here while it runs:
  add box 0.5 0.2      put an obstacle at x = 0.5 m, y = 0.2 m  (box, pole, wall, ramp, step)
  move pole1 0.6 0     move an obstacle
  remove box1          take it away   (remove all: empty floor)
  step 0.5             change the height of the step (cm)
  robot wheels         swap legs for wheels   (robot legs: back again)
  reset                robot back to the start
  status               where is everything?
  quit
"""


class Playground:
    def __init__(self, kind: str = "legs"):
        spots = {item.name: item.pos for item in COURSE}
        self.positions = spots | {
            item.name: (PARKING_X + 2 * i, PARKING_X, item.pos[2]) for i, item in enumerate(SPARE)
        }
        self.head_mode = False
        self.running = True
        self.build(kind)

    def build(self, kind: str) -> None:
        """Create the robot. The obstacles keep the places they have now."""
        self.kind = kind
        spec = base_spec()
        items = [
            replace(item, pos=self.positions[item.name], movable=True) for item in COURSE + SPARE
        ]
        add_obstacles(spec, items)
        self.robot: Robot = ROBOTS[kind](spec)
        self.swapped = True  # tells the window to reopen with the new model

    # ---- obstacles ----
    def _place(self, name: str, x: float, y: float, z: float | None = None) -> None:
        z = self.positions[name][2] if z is None else z
        self.positions[name] = (x, y, z)
        body = self.robot.model.body(name)
        self.robot.data.mocap_pos[body.mocapid[0]] = self.positions[name]

    def is_active(self, name: str) -> bool:
        return self.positions[name][0] < PARKING_X - 1

    def _park(self, name: str) -> None:
        spot = list(self.positions).index(name)
        self._place(name, PARKING_X + 2 * spot, PARKING_X)

    # ---- input ----
    def key(self, code: int) -> None:
        """Key codes as MuJoCo sends them (GLFW): 262 to 265 are the arrow keys."""
        if code == ord("H"):
            self.head_mode = not self.head_mode
        walk = {265: (0, 0.15), 264: (0, -0.15), 263: (1, 0.2), 262: (1, -0.2)}
        walk |= {ord("Q"): (2, 1.0), ord("E"): (2, -1.0)}
        look = {265: (4, 0.6), 264: (4, -0.6), 263: (5, 1.2), 262: (5, -1.2)}
        look |= {ord("Q"): (6, 0.5), ord("E"): (6, -0.5)}
        self.robot.command[:] = 0
        index, value = (look if self.head_mode else walk).get(code, (0, 0.0))
        self.robot.command[index] = value

    def execute(self, line: str) -> str:
        """Run one typed command and return the answer."""
        words = line.lower().split()
        if not words:
            return ""
        try:
            return self._execute(words[0], words[1:])
        except (IndexError, KeyError, ValueError):
            return "I did not understand that. Type 'help'."

    def _execute(self, word: str, args: list[str]) -> str:
        if word == "help":
            return HELP
        if word == "add":
            kind, x, y = args[0], float(args[1]), float(args[2])
            free = [n for n in self.positions if n.startswith(kind) and not self.is_active(n)]
            if not free:
                return f"No free {kind} left."
            self._place(free[0], x, y)
            return f"{free[0]} added."
        if word == "move":
            self._place(args[0], float(args[1]), float(args[2]))
            return f"{args[0]} moved."
        if word == "remove":
            names = list(self.positions) if args[0] == "all" else [args[0]]
            for name in names:
                self._park(name)
            return "Removed."
        if word == "step":
            x, y, _ = self.positions["step"]
            self._place("step", x, y, step_obstacle(float(args[0])).pos[2])
            return f"The step is {float(args[0]):g} cm high."
        if word == "robot":
            if args[0] not in ROBOTS:
                raise ValueError
            if args[0] != self.kind:
                self.build(args[0])
            return f"The robot has {self.kind}."
        if word == "reset":
            self.robot.reset()
            return "Back at the start."
        if word == "status":
            x, y = self.robot.position
            state = "fallen" if self.robot.has_fallen else "standing"
            lines = [f"robot ({self.kind}): x={x:.2f} y={y:.2f}, {state}"]
            for name, (ox, oy, _) in self.positions.items():
                if self.is_active(name):
                    lines.append(f"{name}: x={ox:.2f} y={oy:.2f}")
            return "\n".join(lines)
        if word in ("quit", "exit"):
            self.running = False
            return "Bye."
        raise KeyError(word)
