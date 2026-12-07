"""Validate the authoritative multi-market universe against yfinance.

    python scripts/validate_universe.py
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpha.utils import utcnow
from alpha.validation.universe import load_universe, manifest_sha256


def _probe_symbol(symbol: str, period: str = "1mo") -> dict[str, Any]:
    import yfinance as yf

    try:
        t = yf.Ticker(symbol)
        hist = t.history(period=period, auto_adjust=True)
        rows = int(len(hist)) if hist is not None else 0
        qcur = None
        try:
            qcur = getattr(t.fast_info, "currency", None)
        except Exception:
            qcur = None
        return {
            "symbol": symbol,
            "available": rows > 0,
            "rows": rows,
            "quote_currency": qcur,
            "error": None if rows > 0 else "empty_history_or_delisted",
        }
    except Exception as exc:
        return {
            "symbol": symbol,
            "available": False,
            "rows": 0,
            "quote_currency": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def validate_universe_manifest(
    universe_path: Path,
    period: str = "1mo",
    max_workers: int = 12,
    out_path: Path | None = None,
) -> dict[str, Any]:
    manifest = load_universe(universe_path)
    sha = manifest_sha256(universe_path)

    primary_syms = [a.primary_symbol for a in manifest.assets]
    bm_syms = manifest.required_benchmarks()
    fx_syms = list(manifest.fx_pairs)
    all_initial = list(dict.fromkeys(primary_syms + bm_syms + fx_syms))

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = dict(zip(all_initial, pool.map(lambda s: _probe_symbol(s, period=period), all_initial)))

    # Retry unavailable assets with configured fallback symbols (e.g. .BO)
    fallback_probes: dict[str, dict[str, Any]] = {}
    for asset in manifest.assets:
        res = results[asset.primary_symbol]
        if not res["available"] and asset.fallback_symbol:
            fallback_probes[asset.ticker] = _probe_symbol(asset.fallback_symbol, period=period)

    valid_assets: list[dict[str, Any]] = []
    invalid_assets: list[dict[str, Any]] = []
    by_market: dict[str, dict[str, int]] = {}

    for asset in manifest.assets:
        m_stats = by_market.setdefault(asset.market, {"total": 0, "valid": 0, "invalid": 0, "fallback": 0})
        m_stats["total"] += 1

        primary_res = results[asset.primary_symbol]
        fb_res = fallback_probes.get(asset.ticker)

        if primary_res["available"]:
            m_stats["valid"] += 1
            valid_assets.append({
                "ticker": asset.ticker,
                "market": asset.market,
                "symbol_used": asset.primary_symbol,
                "used_fallback": False,
                "rows": primary_res["rows"],
                "currency": asset.currency,
                "quote_currency": primary_res["quote_currency"],
                "benchmark": asset.benchmark,
            })
        elif fb_res and fb_res["available"]:
            m_stats["valid"] += 1
            m_stats["fallback"] += 1
            valid_assets.append({
                "ticker": asset.ticker,
                "market": asset.market,
                "symbol_used": asset.fallback_symbol,
                "used_fallback": True,
                "rows": fb_res["rows"],
                "currency": asset.currency,
                "quote_currency": fb_res["quote_currency"],
                "benchmark": asset.benchmark,
            })
        else:
            m_stats["invalid"] += 1
            invalid_assets.append({
                "ticker": asset.ticker,
                "market": asset.market,
                "primary_symbol": asset.primary_symbol,
                "fallback_symbol": asset.fallback_symbol,
                "primary_error": primary_res["error"],
                "fallback_error": fb_res["error"] if fb_res else None,
            })

    benchmark_status = {s: results[s] for s in bm_syms}
    fx_status = {s: results[s] for s in fx_syms}

    report = {
        "validated_at": utcnow().isoformat(),
        "provider": "yfinance",
        "universe_path": str(universe_path),
        "universe_sha256": sha,
        "counts": {
            "total_assets": len(manifest.assets),
            "valid_assets": len(valid_assets),
            "invalid_assets": len(invalid_assets),
            "benchmarks_valid": sum(1 for v in benchmark_status.values() if v["available"]),
            "benchmarks_total": len(bm_syms),
            "fx_valid": sum(1 for v in fx_status.values() if v["available"]),
            "fx_total": len(fx_syms),
        },
        "by_market": by_market,
        "invalid_assets": invalid_assets,
        "benchmarks": benchmark_status,
        "fx_pairs": fx_status,
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate ThinkAlpha multi-market universe.")
    parser.add_argument("--universe", type=Path, default=Path("data/universe.json"))
    parser.add_argument("--out", type=Path, default=Path("data/universe_validation.json"))
    parser.add_argument("--period", type=str, default="1mo")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if any ticker is unavailable")
    args = parser.parse_args(argv)

    report = validate_universe_manifest(args.universe, period=args.period, out_path=args.out)
    counts = report["counts"]
    print(f"Universe validated ({args.universe}, sha256={report['universe_sha256'][:12]}...)")
    print(
        f"  Assets    : {counts['valid_assets']}/{counts['total_assets']} valid "
        f"({counts['invalid_assets']} unavailable)"
    )
    print(f"  Benchmarks: {counts['benchmarks_valid']}/{counts['benchmarks_total']} valid")
    print(f"  FX pairs  : {counts['fx_valid']}/{counts['fx_total']} valid")
    print("  By market :")
    for mkt, st in sorted(report["by_market"].items()):
        print(f"    - {mkt:<11}: {st['valid']}/{st['total']} valid (fallback={st['fallback']}, invalid={st['invalid']})")

    if report["invalid_assets"]:
        print("  Unavailable symbols:")
        for item in report["invalid_assets"]:
            print(f"    * {item['ticker']} ({item['market']}): {item['primary_error']}")

    bad_bm = [k for k, v in report["benchmarks"].items() if not v["available"]]
    bad_fx = [k for k, v in report["fx_pairs"].items() if not v["available"]]
    if bad_bm or bad_fx:
        print(f"ERROR: Missing required benchmarks={bad_bm} or FX pairs={bad_fx}", file=sys.stderr)
        return 1
    if args.strict and report["invalid_assets"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
