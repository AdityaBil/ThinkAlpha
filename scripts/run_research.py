"""Real end-to-end run against SEC EDGAR. Needs ALPHA_ANTHROPIC_API_KEY.

    python scripts/run_research.py --cik 320193 --ticker AAPL \
        --question "Is services margin expansion sustainable?"
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

# Make direct execution from the repository root work without requiring an
# editable package install, matching the other project scripts.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpha.pipeline import AlphaPipeline


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cik", required=True)
    ap.add_argument("--ticker", required=True)
    ap.add_argument("--question", required=True)
    ap.add_argument("--limit", type=int, default=3, help="filings to ingest")
    ap.add_argument("--as-of", default=None, help="ISO datetime point-in-time cutoff")
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    pipeline = AlphaPipeline.build()

    stats = pipeline.ingest_sec(
        cik=args.cik, ticker=args.ticker, limit=args.limit,
        build_graph=not args.no_graph,
    )
    print(f"indexed {stats.chunks_indexed} chunks, "
          f"{stats.nodes} nodes, {stats.edges} edges")

    as_of = datetime.fromisoformat(args.as_of) if args.as_of else None
    output = pipeline.research(args.question, args.ticker, as_of)

    print("\n" + output.report_markdown + "\n")
    print(f"signals: {len(output.signals)}  "
          f"tokens: {output.trail.total_tokens}  "
          f"steps: {len(output.trail.steps)}")
    for s in output.signals:
        print(f"  {s.direction.value.upper():5} {s.ticker} "
              f"conf={s.confidence:.2f} {s.horizon_days}d :: {s.rationale[:90]}")

    if args.out:
        with open(args.out, "w") as fh:
            json.dump(output.model_dump(mode="json"), fh, indent=2)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
