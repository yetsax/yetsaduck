"""The browser version (web/) must walk like this one. Both are compared with the same file.

To write the file again after a wanted change: `uv run python tests/test_browser_reference.py`.
"""

import json
from pathlib import Path

import pytest

from yetsaduck.robots import WalkingDuck
from yetsaduck.tour import factory_spec, run_tour

REFERENCE = Path(__file__).parent.parent / "web" / "test" / "reference.json"
FORWARD = 0.15


def record() -> dict:
    duck = WalkingDuck(factory_spec())
    duck.command[0] = FORWARD
    walk = []
    for step in range(1, 151):
        duck.step()
        if step % 25 == 0:
            walk.append({"step": step, "pose": [round(v, 6) for v in duck.data.qpos[:7].tolist()]})
    tour = run_tour(duck)
    return {
        "forward": FORWARD,
        "walk": walk,
        "tour": {"duration_s": tour.duration_s, "avoided": tour.avoided},
    }


def test_browser_reference_is_up_to_date():
    published, now = json.loads(REFERENCE.read_text()), record()
    for old, new in zip(published["walk"], now["walk"], strict=True):
        assert old["pose"] == pytest.approx(new["pose"], abs=1e-3), old["step"]
    assert now["tour"]["avoided"] == published["tour"]["avoided"]
    assert now["tour"]["duration_s"] == pytest.approx(published["tour"]["duration_s"], abs=0.5)


if __name__ == "__main__":
    REFERENCE.write_text(json.dumps(record(), indent=2) + "\n")
