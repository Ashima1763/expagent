"""``python -m expagent.eval``: run the benchmark and write the result tables."""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence

from expagent.eval.benchmark import Category
from expagent.eval.report import run_seeds, write_results
from expagent.eval.scoring import summarise


def main(argv: Sequence[str] | None = None) -> int:
    """Run the default systems on the benchmark for each seed and write the results."""
    parser = argparse.ArgumentParser(prog="python -m expagent.eval", description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028])
    parser.add_argument("--out", default="docs/results", help="output directory")
    parser.add_argument("--scale", type=float, default=1.0, help="market size multiplier")
    parser.add_argument(
        "--per-category", type=int, default=None, help="cases per category (default: 50 in all)"
    )
    args = parser.parse_args(argv)

    counts = None
    if args.per_category is not None:
        counts = {category: args.per_category for category in Category}
    start = time.perf_counter()
    report = run_seeds(args.seeds, scale=args.scale, counts=counts, log=True)
    for path in write_results(report, args.out, args.seeds):
        print(f"wrote {path}")
    print(summarise(report.scores).to_string(index=False))
    print(f"total {time.perf_counter() - start:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
