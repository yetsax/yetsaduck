"""The experiments. Each module offers run(), summary() and plot()."""

from yetsaduck.experiments import dead_zone, ground, push, replay, steps, terrain, tour

ALL = {
    "dead-zone": dead_zone,
    "push": push,
    "ground": ground,
    "steps": steps,
    "terrain": terrain,
    "tour": tour,
    "replay": replay,
}
