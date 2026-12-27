"""Command line:

    python -m flightarena run config.yaml                 all steps, skipping what is up to date
    python -m flightarena run config.yaml --steps 1-2     only some steps
    python -m flightarena run config.yaml --only "*Fly3*" --force
    python -m flightarena demo some_folder                made-up data to try the pipeline on
"""
from __future__ import annotations

import argparse


def parse_steps(text: str) -> tuple[int, ...]:
    """'0-4' -> (0, 1, 2, 3, 4); '1,3' -> (1, 3)."""
    steps = set()
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        steps.update(range(int(lo), int(hi or lo) + 1))
    if not steps <= {0, 1, 2, 3, 4}:
        raise argparse.ArgumentTypeError("steps are 0 to 4")
    return tuple(sorted(steps))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m flightarena", description="Flight-arena analysis pipeline")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run the pipeline on the sessions of a config file")
    run.add_argument("config", help="YAML file with at least data_dir and out_dir")
    run.add_argument("--steps", type=parse_steps, default=(0, 1, 2, 3, 4), help="e.g. 0-4 (default), 1-2 or 4")
    run.add_argument("--only", help="glob on the session name, e.g. '*Fly3*'")
    run.add_argument("--force", action="store_true", help="redo steps even when they are up to date")
    run.add_argument("--strict", action="store_true", help="stop at the first error instead of carrying on")
    demo = sub.add_parser("demo", help="write two small made-up datasets, with a config file each")
    demo.add_argument("folder")
    args = parser.parse_args(argv)
    if args.command == "run":
        from .steps import run as run_steps
        run_steps(args.config, steps=args.steps, force=args.force, only=args.only, strict=args.strict)
    else:
        from .demo import make_demo
        for name, config in make_demo(args.folder).items():
            print(f"{name}: python -m flightarena run {config}")


if __name__ == "__main__":
    main()
