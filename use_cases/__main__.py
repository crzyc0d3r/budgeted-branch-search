"""Command-line runner for practical budgetsearch use cases."""
from __future__ import annotations

import argparse
import json
from typing import Sequence

from . import USE_CASE_REGISTRY, run_all_use_cases


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m use_cases",
        description="Run practical ExTS vs UCT budgeted branch search use cases.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output.",
    )
    parser.add_argument(
        "--case",
        choices=sorted(USE_CASE_REGISTRY),
        default=None,
        help="Run a single use case by slug instead of all use cases.",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=None,
        help="Override refinement attempt budget for each policy (nonnegative int).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override RNG seed for each use case.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.budget is not None and args.budget < 0:
        parser.error("--budget must be nonnegative")

    if args.case is not None:
        mod = USE_CASE_REGISTRY[args.case]
        kwargs = {}
        if args.budget is not None:
            kwargs["budget"] = args.budget
        if args.seed is not None:
            kwargs["seed"] = args.seed
        payload = {"use_cases": [mod.run_use_case(**kwargs)]}
    else:
        payload = run_all_use_cases(budget=args.budget, seed=args.seed)

    if args.json:
        print(json.dumps(payload, indent=2, allow_nan=False))
        return 0

    for entry in payload["use_cases"]:
        m = entry["metrics"]
        print(f"== {entry['title']} ({entry['slug']}) ==")
        print(f"  {entry['summary']}")
        print(
            f"  Budget: {m['budget']}   Seed: {m['seed']}   "
            f"Initial: {m['initial_score']:.3f}   "
            f"ExTS: {m['exts_best_score']:.3f} (+{m['exts_gain']:.3f})   "
            f"UCT: {m['uct_best_score']:.3f} (+{m['uct_gain']:.3f})"
        )
        print(
            f"  Invalid rate: ExTS={m['exts_invalid_fraction']:.1%}, "
            f"UCT={m['uct_invalid_fraction']:.1%}   "
            f"Max depth: ExTS={m['exts_max_depth']}, UCT={m['uct_max_depth']}"
        )
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
