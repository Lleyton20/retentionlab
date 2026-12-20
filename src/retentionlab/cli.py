"""Command line: one-shot demo and report generation.

    python -m retentionlab demo            # generate -> ingest -> report
    python -m retentionlab demo --users 8000 --seed 7 --out report.md
"""

from __future__ import annotations

import argparse
import sys

from .generator import generate
from .ingestion import ingest
from .models import build_daily_activity
from .report import render_markdown
from .store import connect


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="retentionlab")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="generate synthetic data and report")
    demo.add_argument("--users", type=int, default=4000)
    demo.add_argument("--weeks", type=int, default=12)
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--db", default=":memory:")
    demo.add_argument("--out", default=None, help="also write report to file")
    build = sub.add_parser(
        "build-daily",
        help="incrementally (re)build the daily_activity model in a db file")
    build.add_argument("--db", required=True, help="SQLite db file path")
    build.add_argument("--full-refresh", action="store_true",
                       help="rebuild every day, ignoring the watermark")
    build.add_argument("--lookback-days", type=int, default=3)
    args = parser.parse_args(argv)

    if args.command == "build-daily":
        conn = connect(args.db)
        report = build_daily_activity(
            conn, full_refresh=args.full_refresh,
            lookback_days=args.lookback_days)
        print(report.summary())
        return 0

    data = generate(users=args.users, weeks=args.weeks, seed=args.seed)
    conn = connect(args.db)
    report = ingest(conn, data.events)
    markdown = render_markdown(conn, ingest_summary=report.summary())
    print(markdown)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(markdown)
        print(f"Wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
