"""Command line: `yetsaduck <command>`."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


def _info(args: argparse.Namespace) -> None:
    from yetsaduck.robots import WalkingDuck

    duck = WalkingDuck()
    model = duck.model
    print(
        f"Open Duck Mini v2: {model.body_subtreemass[1]:.2f} kg, {model.nu} motors, "
        f"{len(duck.observation())} policy inputs\n"
    )
    print(f"{'motor':18} {'range (deg)':>14}   max torque")
    for i in range(model.nu):
        motor = model.actuator(i)
        low, high = (round(57.29578 * v) for v in model.joint(motor.name).range)
        print(f"{motor.name:18} {f'{low} .. {high}':>14}   {motor.forcerange[1]:.2f} Nm")


def _tour(args: argparse.Namespace) -> None:
    from yetsaduck.experiments.tour import plot_map
    from yetsaduck.tour import run_tour, save_track

    if args.view:
        from yetsaduck.viewer import watch_tour

        result = watch_tour()
    elif args.video:
        from yetsaduck.video import record_tour

        result = record_tour(Path(args.video))
        print(f"Video: {args.video}")
    else:
        result = run_tour(verbose=True)
    print(
        f"\n{result.outcome} after {result.duration_s:.1f} s, "
        f"{result.stations} of 4 stations, {result.avoided} obstacles avoided"
    )
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        save_track(result, out / "tour_track.csv")
        plot_map([result], out / "tour_map.png", f"Inspection tour ({result.duration_s:.0f} s)")
        print(f"Map and track: {out}/")


def _drive(args: argparse.Namespace) -> None:
    from yetsaduck.viewer import drive

    drive(args.robot)


def _test(args: argparse.Namespace) -> None:
    from yetsaduck.experiments import ALL
    from yetsaduck.experiments.common import write_csv

    names = list(ALL) if "all" in args.names else args.names
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in names:
        experiment = ALL[name]
        started = time.time()
        rows = experiment.run(runs=args.runs, seed=args.seed, workers=args.workers)
        file = out / name.replace("-", "_")
        write_csv(rows, file.with_suffix(".csv"))
        experiment.plot(rows, file.with_suffix(".png"))
        text = experiment.summary(rows)
        file.with_suffix(".txt").write_text(text + "\n")
        print(f"\n== {name} ({time.time() - started:.0f} s) ==\n{text}", flush=True)
    print(f"\nTables and plots: {out}/")


def main(argv: list[str] | None = None) -> int:
    from yetsaduck.experiments import ALL

    parser = argparse.ArgumentParser(
        prog="yetsaduck", description="Limit tests for a learned walking policy."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    info = commands.add_parser("info", help="show motors, joint ranges and weight")
    info.set_defaults(run=_info)

    tour = commands.add_parser("tour", help="run the autonomous inspection tour")
    how = tour.add_mutually_exclusive_group()
    how.add_argument("--view", action="store_true", help="watch it live (macOS: use mjpython)")
    how.add_argument("--video", metavar="FILE", help="render it to an .mp4 file")
    tour.add_argument("--out", metavar="FOLDER", help="save the map and the track")
    tour.set_defaults(run=_tour)

    drive = commands.add_parser("drive", help="steer the robot yourself (macOS: use mjpython)")
    drive.add_argument("--robot", choices=("legs", "wheels"), default="legs")
    drive.set_defaults(run=_drive)

    test = commands.add_parser("test", help="run experiments and write tables and plots")
    test.add_argument(
        "names",
        nargs="+",
        choices=[*ALL, "all"],
        metavar="NAME",
        help=f"one or more of: {', '.join(ALL)}, all",
    )
    test.add_argument("--runs", type=int, help="runs per condition (default: as in the README)")
    test.add_argument("--seed", type=int, default=0)
    test.add_argument("--workers", type=int, help="processes (default: all cores)")
    test.add_argument("--out", default="out", help="output folder (default: out)")
    test.set_defaults(run=_test)

    args = parser.parse_args(argv)
    try:
        args.run(args)
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
