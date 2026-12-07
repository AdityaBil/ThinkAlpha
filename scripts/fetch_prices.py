"""Snapshot prices, benchmarks, and FX pairs to reproducible CSVs.

    python scripts/fetch_prices.py --universe data/universe.json
    python scripts/fetch_prices.py AAPL MSFT NVDA SPY
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpha.config import get_settings
from alpha.validation.prices import download_universe_prices, snapshot_to_csv
from alpha.validation.universe import load_universe


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch reproducible market-data snapshots.")
    parser.add_argument("tickers", nargs="*", help="Optional explicit ticker list")
    parser.add_argument("--universe", type=Path, default=None, help="Path to data/universe.json")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output CSV directory")
    parser.add_argument("--period", type=str, default="5y", help="yfinance history period")
    parser.add_argument("--min-bars", type=int, default=60, help="Minimum required bars")
    parser.add_argument("--strict", action="store_true", help="Fail if any symbol is unavailable")
    args = parser.parse_args(argv)

    out_dir = args.out_dir or Path(get_settings().price_dir)

    if args.universe is not None:
        manifest = load_universe(args.universe)
        report = download_universe_prices(
            manifest, out_dir=out_dir, period=args.period, min_bars=args.min_bars
        )
        c = report["counts"]
        print(
            f"Fetched universe prices to {out_dir} (period={args.period}): "
            f"assets={c['available_assets']}/{c['total_assets']}, "
            f"benchmarks={c['benchmarks_ok']}/{c['benchmarks_total']}, "
            f"fx={c['fx_ok']}/{c['fx_total']}, fallbacks={c['fallback_used']}"
        )
        if report["unavailable_assets"]:
            print("Unavailable symbols:")
            for item in report["unavailable_assets"]:
                print(f"  * {item['ticker']} ({item['market']}): {item['reason']}")
        if report["suspicious_series"]:
            print(f"Flagged {len(report['suspicious_series'])} series with quality warnings (see {out_dir / 'metadata.json'})")
        if c["benchmarks_ok"] < c["benchmarks_total"] or c["fx_ok"] < c["fx_total"]:
            return 1
        if args.strict and report["unavailable_assets"]:
            return 1
        return 0

    tickers = args.tickers or ["SPY"]
    snapshot_to_csv(tickers, out_dir, period=args.period)
    print(f"wrote {len(tickers)} series to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
