"""One look for all plots."""

from __future__ import annotations

import textwrap

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

SURFACE, INK, MUTED = "#ffffff", "#191919", "#666666"
GRID, WASH, SOLID = "#e6e6e6", "#f1f3f5", "#c4c9ce"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
REFERENCE = {"color": MUTED, "lw": 1.5, "ls": (0, (6, 4)), "zorder": 1.5}

STYLE = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": GRID,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.labelcolor": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlelocation": "left",
    "axes.titlesize": 11,
    "axes.titlecolor": INK,
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 10,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
}


def figure(rows: int, columns: int, height: float, width: float = 10.5):
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(rows, columns, figsize=(width, height), squeeze=False)
    return fig, list(axes.ravel())


def line(ax, x, y, color: str, label: str | None = None) -> None:
    ax.plot(
        x,
        y,
        "o-",
        color=color,
        lw=2,
        ms=6.5,
        mec=SURFACE,
        mew=1.2,
        label=label,
        clip_on=False,
        zorder=3,
    )


def bars(ax, x, heights, color: str, labels: list[str] | None = None) -> None:
    drawn = ax.bar(x, heights, width=0.5, color=color, zorder=2)
    ax.grid(axis="x", visible=False)
    if labels:
        ax.bar_label(drawn, labels, padding=3, color=INK)


def save(fig, path, title: str, note: str = "") -> None:
    inches = fig.get_size_inches()
    title = textwrap.fill(title, int(inches[0] * 8))
    top = 1 - (0.42 + 0.22 * title.count("\n") + (0.24 if note else 0)) / inches[1]
    fig.tight_layout(rect=(0, 0, 1, top))
    left = 0.12 / inches[0]
    fig.text(left, 1 - 0.1 / inches[1], title, ha="left", va="top", size=14, weight="bold")
    if note:
        fig.text(left, top, note, ha="left", va="bottom", color=MUTED)
    fig.savefig(path, dpi=160)
    plt.close(fig)
