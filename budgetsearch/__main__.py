"""Run a deterministic morning meeting search."""
import argparse
import json

from .schedule import clock
from .search import run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=48, help="refinements per policy")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--compare", action="store_true", help="also run the fixed-width UCT baseline")
    parser.add_argument("--trace", action="store_true", help="print results and every decision as JSON")
    args = parser.parse_args(argv)
    if args.budget < 0:
        parser.error("budget must be nonnegative")
    results = [run(args.budget, args.seed, baseline=b, trace=args.trace)
               for b in ([False, True] if args.compare else [False])]
    if args.trace:
        print(json.dumps([r.report(True) for r in results], indent=2, allow_nan=False))
        return
    for result in results:
        stats = result.report()
        print(f"{result.policy}   score {stats['initial_score']} -> {stats['best_score']}"
              f"   attempts {stats['attempts']}   validations {stats['validation_calls']}"
              f"   invalid {stats['invalid_fraction']:.1%}   depth {stats['max_depth']}")
        print("Best path", " -> ".join(map(str, stats["best_path"])))
        for m in sorted(result.best.plan, key=lambda m: (m.start, m.room)):
            print(f"  {clock(m.start)}-{clock(m.start + m.duration)}   {m.room:5}   {m.id}")
        print()


if __name__ == "__main__":
    main()
