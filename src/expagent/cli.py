"""The ``expagent`` command line.

* ``expagent run --scenario path.yaml``: simulate an experiment, run the agents on it and
  print the decision memo.
* ``expagent bench``: run the benchmark and write the result tables (same as
  ``python -m expagent.eval``).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from expagent import __version__
from expagent.eval.__main__ import main as bench_main
from expagent.pipeline import PIPELINES, Provider, make_models, run_scenario
from expagent.simulator import load_scenario


def _run(args: argparse.Namespace) -> int:
    scenario = load_scenario(args.scenario)
    models = make_models(args.llm, args.model)
    result = run_scenario(
        scenario,
        pipeline=args.pipeline,
        models=models,
        question=args.question,
        observed_days=args.observed_days,
        database=args.db,
    )
    if args.trace:
        assert result.trace is not None
        result.trace.to_jsonl(args.trace)
    if not result.succeeded:
        print(f"The run failed: {result.error}", file=sys.stderr)
        return 1
    assert result.memo is not None
    memo = result.memo.to_markdown()
    if args.memo:
        Path(args.memo).write_text(memo, encoding="utf-8")
    print(memo)
    stages = " -> ".join(str(s) for s in result.stages)
    print(f"Decision: {result.decision}  (pipeline {result.config.name}: {stages})")
    if scenario.expected_decision is not None:
        print(f"Scenario's expected decision: {scenario.expected_decision}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """The argument parser (exposed for tests and documentation)."""
    parser = argparse.ArgumentParser(
        prog="expagent", description="An agentic AI analyst for A/B tests in marketplaces."
    )
    parser.add_argument("--version", action="version", version=f"expagent {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="simulate a scenario and run the agents on it")
    run.add_argument("--scenario", required=True, help="scenario YAML file")
    run.add_argument("--pipeline", choices=sorted(PIPELINES), default="full")
    run.add_argument("--question", help="question to ask (default: from the hypothesis)")
    run.add_argument(
        "--observed-days", type=int, help="ask after this many days of data (interim read)"
    )
    run.add_argument(
        "--llm",
        choices=[p.value for p in Provider],
        default=Provider.OFFLINE.value,
        help="model behind the agents (offline policies need no network)",
    )
    run.add_argument("--model", help="model name for --llm anthropic or openai")
    run.add_argument("--memo", help="also write the memo to this Markdown file")
    run.add_argument("--trace", help="write the run's trace to this JSON-lines file")
    run.add_argument("--db", help="keep the warehouse in this SQLite file")
    run.set_defaults(handler=_run)

    bench = commands.add_parser(
        "bench", help="run the benchmark and write result tables", add_help=False
    )
    bench.set_defaults(handler=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of the ``expagent`` command."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "bench":
        return bench_main(argv[1:])
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except (ImportError, ValueError, OSError) as exc:
        print(f"expagent: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
