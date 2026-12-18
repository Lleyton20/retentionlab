"""Command line: one-shot demo, experiment planning and report generation.

    python -m retentionlab demo            # generate -> ingest -> report
    python -m retentionlab demo --users 8000 --seed 7 --out report.md
    python -m retentionlab plan --baseline 0.10 --mde 0.02 --n 2000
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys

from .generator import generate
from .ingestion import ingest
from .report import render_markdown
from .stats import peeking_warning, power_for_sample, sample_size_per_group
from .store import connect


def _positive_int(text: str) -> int:
    """argparse type: an integer >= 1, with a message naming the problem."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected an integer, got {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="retentionlab")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="generate synthetic data and report")
    demo.add_argument("--users", type=_positive_int, default=4000)
    demo.add_argument("--weeks", type=_positive_int, default=12)
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--db", default=":memory:")
    demo.add_argument("--out", default=None, help="also write report to file")

    plan = sub.add_parser("plan", help="sample size and power for an A/B test")
    plan.add_argument("--baseline", type=float, required=True,
                      help="control rate in (0, 1), e.g. 0.10")
    plan.add_argument("--mde", type=float, required=True,
                      help="absolute minimum detectable effect, e.g. 0.02")
    plan.add_argument("--alpha", type=float, default=0.05)
    plan.add_argument("--power", type=float, default=0.80)
    plan.add_argument("--n", type=_positive_int, default=None,
                      help="also report achieved power at this users/group")
    plan.add_argument("--looks", type=_positive_int, default=10,
                      help="interim looks for the peeking warning")
    plan.add_argument("--json", action="store_true",
                      help="print JSON instead of text")
    return parser


def _run_demo(args: argparse.Namespace) -> int:
    data = generate(users=args.users, weeks=args.weeks, seed=args.seed)
    try:
        conn = connect(args.db)
    except sqlite3.Error as exc:
        print(f"error: cannot open database {args.db!r}: {exc}",
              file=sys.stderr)
        return 2
    report = ingest(conn, data.events)
    markdown = render_markdown(conn, ingest_summary=report.summary())
    print(markdown)
    if args.out:
        try:
            with open(args.out, "w", encoding="utf-8") as fh:
                fh.write(markdown)
        except OSError as exc:
            print(f"error: cannot write {args.out!r}: {exc}", file=sys.stderr)
            return 1
        print(f"Wrote {args.out}", file=sys.stderr)
    return 0


def _run_plan(args: argparse.Namespace) -> int:
    try:
        needed = sample_size_per_group(args.baseline, args.mde,
                                       args.alpha, args.power)
        achieved = (power_for_sample(args.baseline, args.mde, args.n, args.alpha)
                    if args.n is not None else None)
        peeking = peeking_warning(args.looks, args.alpha)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    payload = {
        "baseline_rate": args.baseline,
        "treatment_rate": round(args.baseline + args.mde, 6),
        "absolute_mde": args.mde,
        "alpha": args.alpha,
        "power": args.power,
        "users_per_group": needed,
        "total_users": needed * 2,
        "n_per_group": args.n,
        "achieved_power": None if achieved is None else round(achieved, 4),
        "peeking": peeking if args.looks > 1 else None,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0
    print(f"Plan: baseline {args.baseline:.1%} -> "
          f"{args.baseline + args.mde:.1%} "
          f"(absolute MDE {args.mde * 100:.2f} pts), "
          f"alpha={args.alpha}, power={args.power:.0%}")
    print(f"Users per group: {needed:,}  (total {needed * 2:,})")
    if achieved is not None:
        print(f"At {args.n:,}/group: achieved power {achieved:.1%}")
    if args.looks > 1:
        print(f"Peeking daily for {args.looks} days would inflate the "
              "false-positive rate to "
              f"~{peeking['approx_false_positive_rate']:.0%} "
              f"at nominal {args.alpha:.0%} — pre-register and analyse once.")
    else:
        print("Analysing once keeps the false-positive rate at "
              f"nominal {args.alpha:.0%}.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "demo":
        return _run_demo(args)
    return _run_plan(args)


if __name__ == "__main__":
    raise SystemExit(main())
