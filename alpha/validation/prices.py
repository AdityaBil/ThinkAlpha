"""Price providers, validation, FX conversion, and universe snapshot downloader."""

from __future__ import annotations

import csv
import json
import math
from bisect import bisect_right
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from alpha.config import Settings, get_settings
from alpha.utils import utcnow

if TYPE_CHECKING:
    from alpha.validation.universe import UniverseManifest


@runtime_checkable
class PriceProvider(Protocol):
    def history(
        self, ticker: str, *, end: datetime | None = None, lookback_days: int = 90
    ) -> list[tuple[date, float]]: ...
    def price_on_or_after(self, ticker: str, when: date) -> tuple[date, float] | None: ...


def load_price_csv(path: Path) -> list[tuple[date, float]]:
    """Load daily adjusted close prices from CSV accepting date/adj_close variants."""
    if not path.is_file():
        raise FileNotFoundError(f"Price CSV not found: {path}")

    series_map: dict[date, float] = {}
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"Price CSV {path} has no header row")
        lower_fields = {f.strip().lower(): f for f in reader.fieldnames if f}
        date_col = lower_fields.get("date") or lower_fields.get("timestamp")
        px_col = (
            lower_fields.get("adj_close")
            or lower_fields.get("adj close")
            or lower_fields.get("close")
        )
        if not date_col or not px_col:
            raise ValueError(
                f"Price CSV {path} missing required columns (date, adj_close/close); "
                f"found {reader.fieldnames}"
            )
        for row in reader:
            raw_date = (row.get(date_col) or "").strip()
            raw_px = (row.get(px_col) or "").strip()
            if not raw_date or not raw_px:
                continue
            try:
                dt = date.fromisoformat(raw_date[:10])
                px = float(raw_px)
                if math.isfinite(px) and px > 0:
                    series_map[dt] = px
            except ValueError:
                continue

    return sorted(series_map.items(), key=lambda x: x[0])


def resolve_symbol_csv(price_dir: Path, symbol: str) -> Path:
    """Resolve the CSV path for a ticker, honoring fallback mappings in metadata.json."""
    direct = price_dir / f"{symbol}.csv"
    if direct.is_file():
        return direct
    upper = price_dir / f"{symbol.upper()}.csv"
    if upper.is_file():
        return upper
    meta_path = price_dir / "metadata.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            entry = meta.get("symbols", {}).get(symbol) or meta.get("symbols", {}).get(symbol.upper())
            if entry and entry.get("csv_file"):
                candidate = price_dir / entry["csv_file"]
                if candidate.is_file():
                    return candidate
        except Exception:
            pass
    return direct


def convert_series_to_base_currency(
    asset_series: list[tuple[date, float]],
    fx_series: list[tuple[date, float]],
) -> tuple[list[tuple[date, float]], dict[str, Any]]:
    """Convert local-currency prices into base currency using point-in-time FX rates (<= d).

    FX rates must be expressed as units of base currency per 1 unit of local currency
    (e.g. EURUSD=X multiplies EUR price -> USD price).
    """
    if not asset_series or not fx_series:
        return [], {"aligned_bars": 0, "dropped_bars": len(asset_series)}

    fx_sorted = sorted(fx_series, key=lambda x: x[0])
    fx_dates = [d for d, _ in fx_sorted]
    converted: list[tuple[date, float]] = []
    dropped = 0
    for d, px in asset_series:
        pos = bisect_right(fx_dates, d) - 1
        if pos < 0:
            dropped += 1
            continue
        fx_date, fx_rate = fx_sorted[pos]
        # Reject stale FX > 14 calendar days old
        if (d - fx_date).days > 14 or fx_rate <= 0:
            dropped += 1
            continue
        converted.append((d, px * fx_rate))

    return converted, {
        "aligned_bars": len(converted),
        "dropped_bars": dropped,
        "fx_start": fx_sorted[0][0].isoformat(),
        "fx_end": fx_sorted[-1][0].isoformat(),
    }


def validate_price_series(
    series: list[tuple[date, float]],
    min_bars: int = 60,
    max_missing_weekday_ratio: float = 0.25,
) -> dict[str, Any]:
    """Check length, weekday missing-date ratio, flat-bar runs, and extreme jumps."""
    if not series:
        return {
            "valid": False,
            "bars": 0,
            "missing_date_ratio": 1.0,
            "warnings": ["empty_series"],
        }

    start_d, end_d = series[0][0], series[-1][0]
    weekdays = 0
    cur = start_d
    while cur <= end_d:
        if cur.weekday() < 5:
            weekdays += 1
        cur += timedelta(days=1)

    bars = len(series)
    missing_ratio = max(0.0, 1.0 - (bars / max(weekdays, 1)))
    warnings: list[str] = []

    if bars < min_bars:
        warnings.append(f"short_series:{bars}_bars")
    if missing_ratio > max_missing_weekday_ratio:
        warnings.append(f"high_missing_ratio:{missing_ratio:.3f}")

    flat_count = 0
    extreme_jumps = 0
    for i in range(1, bars):
        prev_px = series[i - 1][1]
        cur_px = series[i][1]
        if prev_px <= 0:
            continue
        ret = (cur_px - prev_px) / prev_px
        if ret == 0.0:
            flat_count += 1
        if abs(ret) > 0.80:
            extreme_jumps += 1

    flat_ratio = flat_count / max(bars - 1, 1)
    if flat_ratio > 0.35:
        warnings.append(f"suspicious_flat_ratio:{flat_ratio:.3f}")
    if extreme_jumps > 0:
        warnings.append(f"extreme_daily_jumps:{extreme_jumps}")

    is_valid = bars >= min_bars and missing_ratio <= 0.60
    return {
        "valid": is_valid,
        "bars": bars,
        "start_date": start_d.isoformat(),
        "end_date": end_d.isoformat(),
        "weekdays_in_span": weekdays,
        "missing_date_ratio": round(missing_ratio, 4),
        "flat_ratio": round(flat_ratio, 4),
        "extreme_jumps": extreme_jumps,
        "warnings": warnings,
    }


class CSVPriceProvider:
    """Expects `<price_dir>/<TICKER>.csv` with `date` and `adj_close` columns."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._dir = Path((settings or get_settings()).price_dir)
        self._cache: dict[str, list[tuple[date, float]]] = {}

    def _load(self, ticker: str) -> list[tuple[date, float]]:
        key = ticker.upper()
        if key in self._cache:
            return self._cache[key]

        path = resolve_symbol_csv(self._dir, ticker)
        series: list[tuple[date, float]] = []
        if path.exists():
            try:
                series = load_price_csv(path)
            except ValueError:
                series = []
        self._cache[key] = series
        return series

    def history(
        self, ticker: str, *, end: datetime | None = None, lookback_days: int = 90
    ) -> list[tuple[date, float]]:
        series = self._load(ticker)
        if not series:
            return []
        end_date = (end or utcnow()).date()
        start_date = end_date - timedelta(days=lookback_days)
        return [(d, p) for d, p in series if start_date <= d <= end_date]

    def price_on_or_after(self, ticker: str, when: date) -> tuple[date, float] | None:
        """Next available close at or after `when` -- handles weekends and holidays."""
        series = self._load(ticker)
        if not series:
            return None
        idx = bisect_right([d for d, _ in series], when - timedelta(days=1))
        return series[idx] if idx < len(series) else None


class YFinancePriceProvider:
    """Convenience for exploration. Snapshot to CSV before you trust a backtest."""

    def __init__(self) -> None:
        import yfinance  # noqa: F401

        self._cache: dict[str, list[tuple[date, float]]] = {}

    def _load(self, ticker: str) -> list[tuple[date, float]]:
        import yfinance as yf

        key = ticker.upper()
        if key not in self._cache:
            df = yf.Ticker(ticker).history(period="10y", auto_adjust=True)
            self._cache[key] = [
                (idx.date(), float(row["Close"])) for idx, row in df.iterrows()
            ]
        return self._cache[key]

    def history(
        self, ticker: str, *, end: datetime | None = None, lookback_days: int = 90
    ) -> list[tuple[date, float]]:
        series = self._load(ticker)
        end_date = (end or utcnow()).date()
        start_date = end_date - timedelta(days=lookback_days)
        return [(d, p) for d, p in series if start_date <= d <= end_date]

    def price_on_or_after(self, ticker: str, when: date) -> tuple[date, float] | None:
        series = self._load(ticker)
        for d, p in series:
            if d >= when:
                return (d, p)
        return None


def snapshot_to_csv(tickers: list[str], out_dir: Path, period: str = "10y") -> None:
    """Freeze a price universe so backtests stay reproducible."""
    import yfinance as yf

    out_dir.mkdir(parents=True, exist_ok=True)
    for ticker in tickers:
        df = yf.Ticker(ticker).history(period=period, auto_adjust=True)
        with (out_dir / f"{ticker.upper()}.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["date", "adj_close"])
            for idx, row in df.iterrows():
                writer.writerow([idx.date().isoformat(), float(row["Close"])])


def _extract_series_from_yf_frame(df, scale_factor: float = 1.0) -> list[tuple[date, float]]:
    if df is None or df.empty:
        return []
    col = "Adj Close" if "Adj Close" in df.columns else "Close"
    if col not in df.columns:
        return []
    out: dict[date, float] = {}
    for idx, val in df[col].items():
        try:
            fval = float(val) * scale_factor
        except (TypeError, ValueError):
            continue
        if math.isfinite(fval) and fval > 0:
            d = idx.date() if hasattr(idx, "date") else date.fromisoformat(str(idx)[:10])
            out[d] = fval
    return sorted(out.items(), key=lambda x: x[0])


def _write_series_csv(path: Path, series: list[tuple[date, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["date", "adj_close"])
        for d, px in series:
            writer.writerow([d.isoformat(), px])


def download_universe_prices(
    manifest: UniverseManifest,
    out_dir: Path,
    period: str = "5y",
    min_bars: int = 60,
) -> dict[str, Any]:
    """Download primary tickers, fallback symbols, benchmarks, and FX pairs via yfinance."""
    import yfinance as yf

    out_dir.mkdir(parents=True, exist_ok=True)
    retrieved_at = utcnow().isoformat()

    primary_symbols = [a.primary_symbol for a in manifest.assets]
    benchmark_symbols = manifest.required_benchmarks()
    fx_symbols = list(manifest.fx_pairs)
    batch_symbols = list(dict.fromkeys(primary_symbols + benchmark_symbols + fx_symbols))

    df_batch = yf.download(
        batch_symbols,
        period=period,
        auto_adjust=True,
        group_by="ticker",
        progress=False,
        threads=True,
    )

    def _pull_symbol(sym: str, expected_quote_currency: str | None = None) -> tuple[list[tuple[date, float]], str | None]:
        scale = 0.01 if expected_quote_currency == "GBp" else 1.0
        sub_df = None
        if df_batch is not None and not df_batch.empty:
            if len(batch_symbols) == 1:
                sub_df = df_batch
            elif hasattr(df_batch.columns, "nlevels") and df_batch.columns.nlevels > 1:
                if sym in df_batch.columns.get_level_values(0):
                    sub_df = df_batch[sym]
            elif sym in df_batch.columns:
                sub_df = df_batch[sym]
        series = _extract_series_from_yf_frame(sub_df, scale_factor=scale)
        if not series:
            # Individual fallback download in case batch dropped the symbol
            single_df = yf.Ticker(sym).history(period=period, auto_adjust=True)
            series = _extract_series_from_yf_frame(single_df, scale_factor=scale)
        qcur = expected_quote_currency
        if qcur is None:
            try:
                qcur = getattr(yf.Ticker(sym).fast_info, "currency", None)
            except Exception:
                qcur = None
            if qcur == "GBp" and scale == 1.0 and series:
                series = [(d, px * 0.01) for d, px in series]
        return series, qcur

    symbol_records: dict[str, Any] = {}
    unavailable_assets: list[dict[str, Any]] = []
    fallback_used: list[dict[str, Any]] = []
    suspicious_series: list[dict[str, Any]] = []

    for asset in manifest.assets:
        series, qcur = _pull_symbol(asset.primary_symbol, asset.quote_currency)
        used_symbol = asset.primary_symbol
        used_fallback = False

        if not series and asset.fallback_symbol:
            fb_series, fb_qcur = _pull_symbol(asset.fallback_symbol, asset.quote_currency)
            if fb_series:
                series = fb_series
                qcur = fb_qcur or qcur
                used_symbol = asset.fallback_symbol
                used_fallback = True
                fallback_used.append({
                    "ticker": asset.ticker,
                    "primary_symbol": asset.primary_symbol,
                    "fallback_symbol": asset.fallback_symbol,
                    "bars": len(series),
                })

        if not series:
            unavailable_assets.append({
                "ticker": asset.ticker,
                "primary_symbol": asset.primary_symbol,
                "fallback_symbol": asset.fallback_symbol,
                "market": asset.market,
                "reason": "no_price_data_returned",
            })
            symbol_records[asset.ticker] = {
                "status": "unavailable",
                "symbol_used": None,
                "used_fallback": False,
                "market": asset.market,
                "currency": asset.currency,
            }
            continue

        csv_name = f"{used_symbol}.csv"
        _write_series_csv(out_dir / csv_name, series)
        val = validate_price_series(series, min_bars=min_bars)
        if val["warnings"]:
            suspicious_series.append({"ticker": asset.ticker, "symbol": used_symbol, **val})

        symbol_records[asset.ticker] = {
            "status": "ok" if val["valid"] else "invalid",
            "symbol_used": used_symbol,
            "csv_file": csv_name,
            "used_fallback": used_fallback,
            "market": asset.market,
            "currency": asset.currency,
            "quote_currency": qcur,
            "normalized_from_pence": (qcur == "GBp"),
            **val,
        }

    benchmark_records: dict[str, Any] = {}
    for bm in benchmark_symbols:
        series, qcur = _pull_symbol(bm)
        if series:
            csv_name = f"{bm}.csv"
            _write_series_csv(out_dir / csv_name, series)
            val = validate_price_series(series, min_bars=min_bars)
            benchmark_records[bm] = {"status": "ok", "csv_file": csv_name, "currency": qcur, **val}
        else:
            benchmark_records[bm] = {"status": "unavailable", "csv_file": None, "bars": 0}

    fx_records: dict[str, Any] = {}
    for pair in fx_symbols:
        series, qcur = _pull_symbol(pair)
        if series:
            csv_name = f"{pair}.csv"
            _write_series_csv(out_dir / csv_name, series)
            val = validate_price_series(series, min_bars=min_bars, max_missing_weekday_ratio=0.35)
            fx_records[pair] = {"status": "ok", "csv_file": csv_name, "currency": qcur, **val}
        else:
            fx_records[pair] = {"status": "unavailable", "csv_file": None, "bars": 0}

    report = {
        "retrieved_at": retrieved_at,
        "provider": "yfinance",
        "period": period,
        "auto_adjust": True,
        "universe_snapshot_date": manifest.snapshot_date,
        "counts": {
            "total_assets": len(manifest.assets),
            "available_assets": len(manifest.assets) - len(unavailable_assets),
            "unavailable_assets": len(unavailable_assets),
            "fallback_used": len(fallback_used),
            "benchmarks_ok": sum(1 for v in benchmark_records.values() if v["status"] == "ok"),
            "benchmarks_total": len(benchmark_symbols),
            "fx_ok": sum(1 for v in fx_records.values() if v["status"] == "ok"),
            "fx_total": len(fx_symbols),
            "suspicious_series": len(suspicious_series),
        },
        "unavailable_assets": unavailable_assets,
        "fallback_used": fallback_used,
        "suspicious_series": suspicious_series,
        "symbols": symbol_records,
        "benchmarks": benchmark_records,
        "fx_pairs": fx_records,
    }

    (out_dir / "metadata.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
