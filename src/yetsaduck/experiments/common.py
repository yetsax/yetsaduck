"""Shared helpers: run many trials in parallel, count results, write CSV files."""

from __future__ import annotations

import csv
import math
import os
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

Row = dict[str, object]


def trial_rng(seed: int, *key: int) -> np.random.Generator:
    """A random generator that belongs to one trial.

    Every trial gets its own generator from (seed, condition, run number). So the result does not
    depend on how many processes share the work or in which order they finish.
    """
    return np.random.default_rng([seed, *key])


def run_trials(trial: Callable[..., Row], jobs: Sequence[tuple], workers: int | None) -> list[Row]:
    """Call trial(*job) for every job, spread over several processes. Keeps the order."""
    workers = workers or os.cpu_count() or 1
    if workers == 1:
        return [trial(*job) for job in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        chunk = max(1, len(jobs) // (workers * 8))
        return list(pool.map(trial, *zip(*jobs, strict=True), chunksize=chunk))


def wilson(successes: int, total: int) -> tuple[float, float]:
    """95 % confidence interval of a rate (Wilson score).

    "0 of 40 fell" does not prove that the robot never falls. The interval says how high the true
    rate could still be, here up to about 9 %.
    """
    if total == 0:
        return 0.0, 1.0
    z = 1.96
    rate = successes / total
    centre = rate + z * z / (2 * total)
    spread = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total))
    scale = 1 + z * z / total
    return max(0.0, (centre - spread) / scale), min(1.0, (centre + spread) / scale)


def rate_text(successes: int, total: int) -> str:
    low, high = wilson(successes, total)
    return f"{successes}/{total} ({successes / total:.0%}, 95% CI {low:.0%} to {high:.0%})"


def select(rows: Iterable[Row], **wanted: object) -> list[Row]:
    return [row for row in rows if all(row[key] == value for key, value in wanted.items())]


def mean(rows: Iterable[Row], column: str) -> float:
    return float(np.mean([row[column] for row in rows]))


def write_csv(rows: Sequence[Row], path: Path) -> None:
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
