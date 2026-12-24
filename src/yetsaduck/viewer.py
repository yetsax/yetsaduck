"""Live windows. On macOS, MuJoCo needs its own Python for this: `mjpython -m yetsaduck ...`."""

from __future__ import annotations

import queue
import sys
import threading
import time

import mujoco.viewer

from yetsaduck import overlay
from yetsaduck.playground import HELP, Playground
from yetsaduck.robots import CONTROL_DT, WalkingDuck
from yetsaduck.tour import TourResult, factory_spec, run_tour


def _open(model, data, key_callback=None):
    try:
        return mujoco.viewer.launch_passive(
            model, data, show_left_ui=False, show_right_ui=False, key_callback=key_callback
        )
    except RuntimeError as error:
        if "mjpython" in str(error):
            command = " ".join(sys.argv[1:])
            raise SystemExit(f"On macOS, run this with:  mjpython -m yetsaduck {command}") from None
        raise


def watch_tour() -> TourResult:
    duck = WalkingDuck(factory_spec())
    with _open(duck.model, duck.data) as window:
        window.cam.lookat[:] = [0.5, 0.5, 0]
        window.cam.distance, window.cam.elevation, window.cam.azimuth = 2.8, -55, 200
        next_frame = time.time()

        def show(robot, nav, track) -> bool:
            nonlocal next_frame
            with window.lock():
                window.user_scn.ngeom = 0
                overlay.draw(window.user_scn, robot, nav, track)
            window.sync()
            next_frame = max(next_frame + CONTROL_DT, time.time() - 0.1)
            time.sleep(max(0.0, next_frame - time.time()))
            return window.is_running()

        return run_tour(duck, on_step=show, verbose=True)


def _read_terminal(lines: queue.Queue[str]) -> None:
    for line in sys.stdin:
        lines.put(line)


def drive(kind: str = "legs") -> None:
    ground = Playground(kind)
    lines: queue.Queue[str] = queue.Queue()
    threading.Thread(target=_read_terminal, args=(lines,), daemon=True).start()
    print(HELP, flush=True)
    fallen_since: float | None = None
    while ground.running:
        ground.swapped = False
        robot = ground.robot
        with _open(robot.model, robot.data, key_callback=ground.key) as window:
            while ground.running and not ground.swapped:
                if not window.is_running():
                    return
                started = time.time()
                with window.lock():
                    while not lines.empty() and not ground.swapped:
                        print(ground.execute(lines.get()), flush=True)
                    if ground.swapped:
                        break
                    robot.step()
                    if not robot.has_fallen:
                        fallen_since = None
                    elif fallen_since is None:
                        fallen_since = robot.time
                        print("The robot fell. Back to the start in 2 s.", flush=True)
                    elif robot.time - fallen_since > 2.0:
                        robot.reset()
                window.sync()
                time.sleep(max(0.0, CONTROL_DT - (time.time() - started)))
