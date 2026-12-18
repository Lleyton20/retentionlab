"""Command line: one-shot demo and report generation.

    python -m retentionlab demo            # generate -> ingest -> report
    python -m retentionlab demo --users 8000 --seed 7 --out report.md
"""

from __future__ import annotations

import argparse
import sqlite3
import sys

from .generator import generate
from .ingestion import ingest
from .report import render_markdown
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="retentionlab")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="generate synthetic data and report")
    demo.add_argument("--users", type=_positive_int, default=4000)
    demo.add_argument("--weeks", type=_positive_int, default=12)
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--db", default=":memory:")
    demo.add_argument("--out", default=None, help="also write report to file")
    args = parser.parse_args(argv)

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


if __name__ == "__main__":
    raise SystemExit(main())
