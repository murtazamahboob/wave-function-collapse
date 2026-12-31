"""Command-line interface: ``wavecollapse``."""

from __future__ import annotations

import argparse
import sys

from .demo import run_demo
from .render import render_ascii, render_svg
from .rules import learn_rules, verify_grid
from .solver import GenerationFailure, generate
from .stats import frequency_report
from .tiles import sample_grid


def _rules():
    return learn_rules(sample_grid())


def _cmd_sample(_args: argparse.Namespace) -> int:
    print(render_ascii(sample_grid()))
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    rules = _rules()
    try:
        result = generate(rules, args.height, args.width, seed=args.seed)
    except GenerationFailure as exc:
        print(f"failed: {exc}", file=sys.stderr)
        return 1
    if args.svg:
        with open(args.svg, "w", encoding="utf-8") as handle:
            handle.write(render_svg(result.grid))
        print(f"wrote {args.svg}")
    print(render_ascii(result.grid))
    violations = verify_grid(result.grid, rules)
    print(
        f"{len(violations)} rule violations; "
        f"{result.steps} steps, {result.nodes} nodes, "
        f"{result.backtracks} backtracks"
    )
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    rules = _rules()
    try:
        result = generate(rules, args.height, args.width, seed=args.seed)
    except GenerationFailure as exc:
        print(f"failed: {exc}", file=sys.stderr)
        return 1
    print(frequency_report(result.grid, rules.sample_frequencies))
    return 0


def _cmd_demo(_args: argparse.Namespace) -> int:
    print(run_demo())
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wavecollapse",
        description="Wave Function Collapse: generate tile maps from a learned sample.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("sample", help="print the bundled sample map")
    p.set_defaults(func=_cmd_sample)

    p = sub.add_parser("generate", help="generate a map from the sample rules")
    p.add_argument("--width", type=int, default=12)
    p.add_argument("--height", type=int, default=12)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--svg", type=str, default=None, help="also write an SVG map")
    p.set_defaults(func=_cmd_generate)

    p = sub.add_parser("stats", help="tile frequencies of a generated map vs the sample")
    p.add_argument("--width", type=int, default=12)
    p.add_argument("--height", type=int, default=12)
    p.add_argument("--seed", type=int, default=7)
    p.set_defaults(func=_cmd_stats)

    p = sub.add_parser("demo", help="run the full demo")
    p.set_defaults(func=_cmd_demo)
    return parser


def main(argv: list | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "generate" and (args.width < 1 or args.height < 1):
        print("width and height must be at least 1", file=sys.stderr)
        return 2
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
