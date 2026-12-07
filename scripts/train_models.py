"""Production-oriented multi-market training workflow for ThinkAlpha Two-Tower models.

Jointly trains Tower B (CAPMTimeSeriesModel) and NeuralFusionNet with strict
point-in-time safeguards, per-ticker benchmark mapping, point-in-time FX
currency normalization, and chronological train/validation/test splitting with
embargo purging.

Multi-currency normalization method:
- Base currency is USD (`manifest.base_currency`).
- For international markets with supplied `XXXUSD=X` FX pairs (EUR, GBP, CHF,
  DKK, JPY, CAD, AUD, SGD, HKD), both the asset and its benchmark (when non-USD)
  are converted to USD using point-in-time FX rates (`fx_date <= bar_date`).
- For India (`INR`), where `^NSEI`/`^BSESN` share `INR` and no `INRUSD=X` pair
  is supplied, returns are evaluated directly in matched `INR` currency.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpha.models.dataset import (
    FinancialTwoTowerDataset,
    FinancialTwoTowerSample,
    stride_samples_by_date,
)
from alpha.models.fusion_net import NeuralFusionNet
from alpha.models.time_series import CAPMTimeSeriesModel
from alpha.models.train import (
    CompositeAlphaLoss,
    evaluate_two_tower_model,
    save_checkpoint,
    train_two_tower_model,
)
from alpha.schemas import RAGFeatures
from alpha.utils import get_logger, utcnow
from alpha.validation.prices import (
    convert_series_to_base_currency,
    load_price_csv,
    resolve_symbol_csv,
)
from alpha.validation.universe import (
    UniverseAsset,
    UniverseManifest,
    load_universe,
    manifest_sha256,
)

logger = get_logger("train_models")


class RealDataUnavailableError(Exception):
    """Raised when required real market, benchmark, FX, or RAG data is missing."""


@dataclass
class ChronologicalSplit:
    """Container for chronologically segmented dataset samples."""

    train_samples: list[FinancialTwoTowerSample]
    val_samples: list[FinancialTwoTowerSample]
    test_samples: list[FinancialTwoTowerSample]
    train_period: tuple[date, date] | None
    val_period: tuple[date, date] | None
    test_period: tuple[date, date] | None
    purged_count: int = 0


def load_price_series(path: Path) -> list[tuple[date, float]]:
    """Load daily adjusted close price series from CSV."""
    return load_price_csv(path)


def split_chronologically(
    samples: list[FinancialTwoTowerSample],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    val_period_days: int | None = None,
    test_period_days: int | None = None,
    purge_embargo: bool = True,
) -> ChronologicalSplit:
    """Split samples into train, validation, and test sets chronologically."""
    if not samples:
        raise ValueError("Cannot split empty sample list.")

    sorted_samples = sorted(
        samples,
        key=lambda s: (
            s.as_of if isinstance(s.as_of, datetime) else datetime.combine(s.as_of, datetime.min.time()),
            s.ticker,
        ),
    )

    total = len(sorted_samples)
    if total < 3:
        raise ValueError(f"Insufficient samples for chronological 3-way split: {total}")

    all_dates = sorted(
        {s.as_of.date() if isinstance(s.as_of, datetime) else s.as_of for s in sorted_samples}
    )

    if val_period_days is not None or test_period_days is not None:
        max_date = all_dates[-1]
        t_days = test_period_days if test_period_days is not None else int(len(all_dates) * test_ratio)
        v_days = val_period_days if val_period_days is not None else int(len(all_dates) * val_ratio)

        test_start_date = max_date - timedelta(days=t_days)
        val_start_date = test_start_date - timedelta(days=v_days)

        train_raw = [s for s in sorted_samples if (s.as_of.date() if isinstance(s.as_of, datetime) else s.as_of) < val_start_date]
        val_raw = [
            s for s in sorted_samples
            if val_start_date <= (s.as_of.date() if isinstance(s.as_of, datetime) else s.as_of) < test_start_date
        ]
        test_raw = [s for s in sorted_samples if (s.as_of.date() if isinstance(s.as_of, datetime) else s.as_of) >= test_start_date]
    else:
        n_dates = len(all_dates)
        n_test_dates = max(1, int(math.ceil(n_dates * test_ratio)))
        n_val_dates = max(1, int(math.ceil(n_dates * val_ratio)))
        n_train_dates = n_dates - n_val_dates - n_test_dates

        if n_train_dates < 1:
            raise ValueError(
                f"Date universe too small ({n_dates} unique dates) for ratios "
                f"val={val_ratio}, test={test_ratio}."
            )

        val_cutoff_date = all_dates[n_train_dates]
        test_cutoff_date = all_dates[n_train_dates + n_val_dates]

        train_raw = [s for s in sorted_samples if (s.as_of.date() if isinstance(s.as_of, datetime) else s.as_of) < val_cutoff_date]
        val_raw = [
            s for s in sorted_samples
            if val_cutoff_date <= (s.as_of.date() if isinstance(s.as_of, datetime) else s.as_of) < test_cutoff_date
        ]
        test_raw = [s for s in sorted_samples if (s.as_of.date() if isinstance(s.as_of, datetime) else s.as_of) >= test_cutoff_date]

    if not train_raw or not val_raw or not test_raw:
        raise ValueError(
            f"Chronological split produced empty partition: "
            f"train={len(train_raw)}, val={len(val_raw)}, test={len(test_raw)}."
        )

    purged_count = 0
    if purge_embargo:
        min_val_date = min(s.as_of.date() if isinstance(s.as_of, datetime) else s.as_of for s in val_raw)
        min_test_date = min(s.as_of.date() if isinstance(s.as_of, datetime) else s.as_of for s in test_raw)

        train_purged = [s for s in train_raw if s.target_end_date < min_val_date]
        val_purged = [s for s in val_raw if s.target_end_date < min_test_date]
        purged_count = (len(train_raw) - len(train_purged)) + (len(val_raw) - len(val_purged))

        if train_purged and val_purged:
            train_final, val_final, test_final = train_purged, val_purged, test_raw
        else:
            logger.warning(
                "Embargo purging would deplete a partition; keeping boundary samples without embargo."
            )
            train_final, val_final, test_final = train_raw, val_raw, test_raw
            purged_count = 0
    else:
        train_final, val_final, test_final = train_raw, val_raw, test_raw

    max_train_as_of = max(s.as_of for s in train_final)
    min_val_as_of = min(s.as_of for s in val_final)
    max_val_as_of = max(s.as_of for s in val_final)
    min_test_as_of = min(s.as_of for s in test_final)

    assert max_train_as_of < min_val_as_of, (
        f"Train/Val chronological leak: train max {max_train_as_of} >= val min {min_val_as_of}"
    )
    assert max_val_as_of < min_test_as_of, (
        f"Val/Test chronological leak: val max {max_val_as_of} >= test min {min_test_as_of}"
    )

    train_period = (
        min(s.as_of.date() if isinstance(s.as_of, datetime) else s.as_of for s in train_final),
        max(s.as_of.date() if isinstance(s.as_of, datetime) else s.as_of for s in train_final),
    )
    val_period = (
        min(s.as_of.date() if isinstance(s.as_of, datetime) else s.as_of for s in val_final),
        max(s.as_of.date() if isinstance(s.as_of, datetime) else s.as_of for s in val_final),
    )
    test_period = (
        min(s.as_of.date() if isinstance(s.as_of, datetime) else s.as_of for s in test_final),
        max(s.as_of.date() if isinstance(s.as_of, datetime) else s.as_of for s in test_final),
    )

    return ChronologicalSplit(
        train_samples=train_final,
        val_samples=val_final,
        test_samples=test_final,
        train_period=train_period,
        val_period=val_period,
        test_period=test_period,
        purged_count=purged_count,
    )


def build_samples_from_price_series(
    ticker: str,
    asset_series: list[tuple[date, float]],
    benchmark_series: list[tuple[date, float]],
    rag_features_by_date: Mapping[date, RAGFeatures | Sequence[float]] | None = None,
    seq_len: int = 60,
    horizon_days: int = 21,
    rf_daily: float = 0.04 / 252.0,
    start_date: date | None = None,
    end_date: date | None = None,
    is_synthetic: bool = False,
    require_real_rag: bool = False,
    market: str = "US",
    asset_currency: str = "USD",
    benchmark_ticker: str = "SPY",
    benchmark_currency: str = "USD",
    fx_conversion: dict[str, Any] | None = None,
    diagnostics: dict[str, int] | None = None,
    sample_stride: int = 1,
) -> list[FinancialTwoTowerSample]:
    """Build point-in-time aligned FinancialTwoTowerSample records."""
    asset_map = dict(asset_series)
    bench_map = dict(benchmark_series)
    common_dates = sorted(set(asset_map.keys()) & set(bench_map.keys()))

    if len(common_dates) < seq_len + 5:
        return []

    if start_date:
        common_dates = [d for d in common_dates if d >= start_date]
    if end_date:
        common_dates = [d for d in common_dates if d <= end_date]

    if len(common_dates) < seq_len + 5:
        return []

    returns_asset: dict[date, float] = {}
    returns_bench: dict[date, float] = {}
    for i in range(1, len(common_dates)):
        d_prev, d_curr = common_dates[i - 1], common_dates[i]
        r_i = (asset_map[d_curr] - asset_map[d_prev]) / asset_map[d_prev]
        r_m = (bench_map[d_curr] - bench_map[d_prev]) / bench_map[d_prev]
        returns_asset[d_curr] = r_i
        returns_bench[d_curr] = r_m

    samples: list[FinancialTwoTowerSample] = []
    rag_map = rag_features_by_date or {}
    diag = diagnostics if diagnostics is not None else {"skipped_missing_rag": 0, "rejected_non_real": 0}
    step = max(1, int(sample_stride))

    for idx in range(seq_len, len(common_dates), step):
        current_date = common_dates[idx]
        history_dates = common_dates[idx - seq_len + 1 : idx + 1]
        as_of = datetime(
            current_date.year,
            current_date.month,
            current_date.day,
            16,
            0,
            tzinfo=timezone.utc,
        )

        if idx + 1 >= len(common_dates):
            break

        target_start_idx = idx + 1
        target_start_date = common_dates[target_start_idx]

        target_end_cutoff = target_start_date + timedelta(days=horizon_days)
        eligible_future_indices = [
            j for j in range(target_start_idx, len(common_dates))
            if common_dates[j] <= target_end_cutoff
        ]
        if not eligible_future_indices:
            eligible_future_indices = [target_start_idx]

        target_end_idx = eligible_future_indices[-1]
        target_end_date = common_dates[target_end_idx]

        # Resolve RAG features — strictly forbid zero/synthetic fallback in real mode
        if current_date in rag_map:
            rag_feat = rag_map[current_date]
            if require_real_rag and isinstance(rag_feat, RAGFeatures):
                if rag_feat.provenance != "real" or not rag_feat.evidence_ids:
                    diag["rejected_non_real"] = diag.get("rejected_non_real", 0) + 1
                    continue
        else:
            if require_real_rag:
                diag["skipped_missing_rag"] = diag.get("skipped_missing_rag", 0) + 1
                continue
            rag_feat = RAGFeatures(
                ticker=ticker,
                as_of=as_of,
                sentiment_score=0.0,
                sentiment_confidence=0.5,
                risk_score=0.2,
                catalyst_score=0.0,
                trend_score=0.0,
                provenance="synthetic" if is_synthetic else "fallback",
                metadata={"synthetic": is_synthetic},
            )

        p_start_asset = asset_map[target_start_date]
        p_end_asset = asset_map[target_end_date]
        ret_asset = (p_end_asset - p_start_asset) / p_start_asset

        p_start_bench = bench_map[target_start_date]
        p_end_bench = bench_map[target_end_date]
        ret_bench = (p_end_bench - p_start_bench) / p_start_bench

        future_excess_return = ret_asset - ret_bench

        ts_rows = []
        for d in history_dates:
            r_i = returns_asset.get(d, 0.0)
            r_m = returns_bench.get(d, 0.0)
            vol_proxy = abs(r_i)
            ts_rows.append([r_i, r_m, rf_daily, vol_proxy])

        doc_ids: list[str] = []
        prov: str = "synthetic" if is_synthetic else "real"
        if isinstance(rag_feat, RAGFeatures):
            doc_ids = list(rag_feat.source_metadata.get("doc_ids", [])) or list(rag_feat.evidence_ids)
            prov = rag_feat.provenance

        sample = FinancialTwoTowerSample(
            ticker=ticker,
            as_of=as_of,
            time_series_dates=history_dates,
            time_series=ts_rows,
            rag_features=rag_feat,
            future_return_target=float(future_excess_return),
            target_start_date=target_start_date,
            target_end_date=target_end_date,
            market=market,
            asset_currency=asset_currency,
            benchmark_ticker=benchmark_ticker,
            benchmark_currency=benchmark_currency,
            fx_conversion=dict(fx_conversion or {"method": "native"}),
            source_doc_ids=doc_ids,
            feature_provenance=prov,  # type: ignore[arg-type]
            metadata={
                "is_synthetic": is_synthetic,
                "horizon_days": horizon_days,
                "asset_return": ret_asset,
                "bench_return": ret_bench,
                "market": market,
            },
        )
        sample.assert_point_in_time(require_real_rag=require_real_rag)
        samples.append(sample)

    return samples


def generate_synthetic_demo_dataset(
    tickers: list[str],
    benchmark_ticker: str = "SPY",
    n_days: int = 350,
    seq_len: int = 60,
    horizon_days: int = 21,
    seed: int = 42,
) -> list[FinancialTwoTowerSample]:
    """Generate clearly identified synthetic demo samples with point-in-time causality."""
    rng = random.Random(seed)
    start_date = date(2024, 1, 2)

    trading_dates: list[date] = []
    cur = start_date
    while len(trading_dates) < n_days:
        if cur.weekday() < 5:
            trading_dates.append(cur)
        cur += timedelta(days=1)

    bench_px = 100.0
    bench_series: list[tuple[date, float]] = []
    bench_returns: list[float] = []
    for d in trading_dates:
        ret = rng.gauss(0.0004, 0.010)
        bench_returns.append(ret)
        bench_px *= 1.0 + ret
        bench_series.append((d, round(bench_px, 4)))

    all_samples: list[FinancialTwoTowerSample] = []

    for t_idx, ticker in enumerate(tickers):
        ticker_seed = seed + t_idx * 17
        t_rng = random.Random(ticker_seed)
        true_beta = 0.8 + 0.4 * t_rng.random()
        asset_px = 150.0 + 50.0 * t_rng.random()
        asset_series: list[tuple[date, float]] = []
        rag_map: dict[date, RAGFeatures] = {}

        for i, d in enumerate(trading_dates):
            bench_ret = bench_returns[i]
            idio_ret = t_rng.gauss(0.0002, 0.015)
            asset_ret = true_beta * bench_ret + idio_ret
            asset_px *= 1.0 + asset_ret
            asset_series.append((d, round(asset_px, 4)))

            sent = math.tanh(idio_ret * 25.0 + t_rng.gauss(0.0, 0.3))
            as_of_dt = datetime(d.year, d.month, d.day, 16, 0, tzinfo=timezone.utc)
            rag_map[d] = RAGFeatures(
                ticker=ticker,
                as_of=as_of_dt,
                sentiment_score=round(max(-1.0, min(1.0, sent)), 4),
                sentiment_confidence=round(0.6 + 0.35 * t_rng.random(), 4),
                risk_score=round(0.2 + 0.4 * t_rng.random(), 4),
                catalyst_score=round(max(-1.0, min(1.0, sent * 0.8)), 4),
                trend_score=round(max(-1.0, min(1.0, sent * 0.5)), 4),
                provenance="synthetic",
                metadata={"is_synthetic": True, "ticker": ticker},
            )

        ticker_samples = build_samples_from_price_series(
            ticker=ticker,
            asset_series=asset_series,
            benchmark_series=bench_series,
            rag_features_by_date=rag_map,
            seq_len=seq_len,
            horizon_days=horizon_days,
            benchmark_ticker=benchmark_ticker,
            is_synthetic=True,
        )
        all_samples.extend(ticker_samples)

    return all_samples


def load_rag_features_file(path: Path) -> dict[str, dict[date, RAGFeatures]]:
    """Load precomputed RAGFeatures from `.jsonl` or `.json`."""
    if not path.is_file():
        raise FileNotFoundError(f"RAG features file not found: {path}")

    by_ticker_date: dict[str, dict[date, RAGFeatures]] = {}
    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return by_ticker_date

    if path.suffix.lower() == ".jsonl" or not raw_text.startswith("["):
        items = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    else:
        items = json.loads(raw_text)

    for item in items:
        rf = RAGFeatures.model_validate(item)
        d = rf.as_of.date() if isinstance(rf.as_of, datetime) else rf.as_of
        by_ticker_date.setdefault(rf.ticker, {})[d] = rf

    return by_ticker_date


def normalize_asset_and_benchmark_series(
    *,
    asset: UniverseAsset,
    asset_series: list[tuple[date, float]],
    bench_series: list[tuple[date, float]],
    manifest: UniverseManifest,
    fx_cache: dict[str, list[tuple[date, float]]],
) -> tuple[list[tuple[date, float]], list[tuple[date, float]], dict[str, Any]]:
    """Normalize asset and benchmark prices consistently per currency/FX rules."""
    base_cur = manifest.base_currency.upper()
    a_cur = asset.currency.upper()
    b_cur = manifest.benchmark_currencies.get(asset.benchmark, "USD").upper()

    if a_cur == base_cur and b_cur == base_cur:
        return asset_series, bench_series, {
            "method": "native_base_currency",
            "base_currency": base_cur,
            "asset_fx_pair": None,
            "benchmark_fx_pair": None,
        }

    a_fx_pair = manifest.fx_pair_for_currency(a_cur)
    b_fx_pair = manifest.fx_pair_for_currency(b_cur)

    # Convert both to base currency when FX pairs exist for the non-base currency
    asset_needs_fx = a_cur != base_cur
    bench_needs_fx = b_cur != base_cur

    if (not asset_needs_fx or (a_fx_pair and a_fx_pair in fx_cache)) and (
        not bench_needs_fx or (b_fx_pair and b_fx_pair in fx_cache)
    ):
        conv_asset = asset_series
        conv_bench = bench_series
        a_fx_stats: dict[str, Any] = {}
        b_fx_stats: dict[str, Any] = {}

        if asset_needs_fx and a_fx_pair:
            conv_asset, a_fx_stats = convert_series_to_base_currency(asset_series, fx_cache[a_fx_pair])
        if bench_needs_fx and b_fx_pair:
            conv_bench, b_fx_stats = convert_series_to_base_currency(bench_series, fx_cache[b_fx_pair])

        return conv_asset, conv_bench, {
            "method": "point_in_time_fx_to_usd",
            "base_currency": base_cur,
            "asset_fx_pair": a_fx_pair,
            "benchmark_fx_pair": b_fx_pair,
            "asset_fx_stats": a_fx_stats,
            "benchmark_fx_stats": b_fx_stats,
        }

    # If asset and benchmark share identical local currency (e.g. India INR vs ^NSEI INR)
    if a_cur == b_cur:
        return asset_series, bench_series, {
            "method": "matched_local_currency",
            "base_currency": a_cur,
            "asset_fx_pair": None,
            "benchmark_fx_pair": None,
        }

    raise RealDataUnavailableError(
        f"Currency mismatch for {asset.ticker} ({a_cur}) vs benchmark {asset.benchmark} ({b_cur}) "
        f"with missing FX pair ({a_fx_pair or 'none'} / {b_fx_pair or 'none'})."
    )


def load_real_universe_dataset(
    *,
    manifest: UniverseManifest,
    universe_path: Path,
    price_dir: Path,
    rag_data_path: Path,
    seq_len: int = 60,
    horizon_days: int = 21,
    start_date: date | None = None,
    end_date: date | None = None,
    strict_universe: bool = False,
) -> tuple[list[FinancialTwoTowerSample], dict[str, Any]]:
    """Load real multi-market samples using per-ticker benchmarks, FX conversion, and real RAG."""
    if not price_dir.is_dir():
        raise RealDataUnavailableError(f"Price directory does not exist: {price_dir}")
    if not rag_data_path.is_file():
        raise RealDataUnavailableError(
            f"Real RAG features file missing: {rag_data_path}. "
            f"Run scripts/build_rag_features.py --universe {universe_path} first."
        )

    rag_by_ticker_date = load_rag_features_file(rag_data_path)
    total_real_rag = sum(
        1
        for dmap in rag_by_ticker_date.values()
        for rf in dmap.values()
        if rf.provenance == "real" and rf.evidence_ids
    )
    if total_real_rag < 20:
        raise RealDataUnavailableError(
            f"Insufficient real RAG features in {rag_data_path} (found {total_real_rag}, need >= 20)."
        )

    # Load all benchmarks and FX pairs into memory once
    bench_cache: dict[str, list[tuple[date, float]]] = {}
    missing_benchmarks: list[str] = []
    for bm in manifest.required_benchmarks():
        bm_path = resolve_symbol_csv(price_dir, bm)
        if bm_path.is_file():
            bench_cache[bm] = load_price_series(bm_path)
        else:
            missing_benchmarks.append(bm)

    fx_cache: dict[str, list[tuple[date, float]]] = {}
    missing_fx: list[str] = []
    for pair in manifest.fx_pairs:
        fx_path = resolve_symbol_csv(price_dir, pair)
        if fx_path.is_file():
            fx_cache[pair] = load_price_series(fx_path)
        else:
            missing_fx.append(pair)

    all_samples: list[FinancialTwoTowerSample] = []
    missing_price_tickers: list[str] = []
    missing_rag_tickers: list[str] = []
    missing_benchmark_tickers: list[str] = []
    short_history_tickers: list[str] = []
    diag_counts = {"skipped_missing_rag": 0, "rejected_non_real": 0}
    currency_cov: dict[str, int] = {}
    benchmark_cov: dict[str, int] = {}
    market_cov: dict[str, int] = {}

    for asset in manifest.assets:
        csv_path = resolve_symbol_csv(price_dir, asset.primary_symbol)
        if not csv_path.is_file() and asset.fallback_symbol:
            csv_path = resolve_symbol_csv(price_dir, asset.fallback_symbol)
        if not csv_path.is_file():
            missing_price_tickers.append(asset.ticker)
            continue

        asset_series = load_price_series(csv_path)
        if len(asset_series) < seq_len + 10:
            short_history_tickers.append(asset.ticker)
            continue

        bm_sym = asset.benchmark
        if bm_sym not in bench_cache and asset.fallback_benchmark and asset.fallback_benchmark in bench_cache:
            bm_sym = asset.fallback_benchmark
        if bm_sym not in bench_cache:
            missing_benchmark_tickers.append(asset.ticker)
            continue

        bench_series = bench_cache[bm_sym]
        if len(bench_series) < seq_len + 10:
            missing_benchmark_tickers.append(asset.ticker)
            continue

        t_rag = rag_by_ticker_date.get(asset.ticker, {})
        if not t_rag:
            missing_rag_tickers.append(asset.ticker)
            continue

        conv_asset, conv_bench, fx_info = normalize_asset_and_benchmark_series(
            asset=asset,
            asset_series=asset_series,
            bench_series=bench_series,
            manifest=manifest,
            fx_cache=fx_cache,
        )

        t_samples = build_samples_from_price_series(
            ticker=asset.ticker,
            asset_series=conv_asset,
            benchmark_series=conv_bench,
            rag_features_by_date=t_rag,
            seq_len=seq_len,
            horizon_days=horizon_days,
            start_date=start_date,
            end_date=end_date,
            is_synthetic=False,
            require_real_rag=True,
            market=asset.market,
            asset_currency=asset.currency,
            benchmark_ticker=bm_sym,
            benchmark_currency=manifest.benchmark_currencies.get(bm_sym, "USD"),
            fx_conversion=fx_info,
            diagnostics=diag_counts,
        )
        if not t_samples:
            missing_rag_tickers.append(asset.ticker)
            continue

        all_samples.extend(t_samples)
        currency_cov[asset.currency] = currency_cov.get(asset.currency, 0) + len(t_samples)
        benchmark_cov[bm_sym] = benchmark_cov.get(bm_sym, 0) + len(t_samples)
        market_cov[asset.market] = market_cov.get(asset.market, 0) + len(t_samples)

    if strict_universe and (missing_price_tickers or missing_rag_tickers or missing_benchmark_tickers or missing_fx):
        raise RealDataUnavailableError(
            f"Strict universe validation failed: missing_prices={missing_price_tickers}, "
            f"missing_benchmarks={missing_benchmark_tickers}, missing_fx={missing_fx}, "
            f"missing_rag={missing_rag_tickers}"
        )

    if len(all_samples) < 20:
        raise RealDataUnavailableError(
            f"Insufficient real multi-market training samples ({len(all_samples)} < 20). "
            f"missing_prices={missing_price_tickers}, missing_rag={missing_rag_tickers}"
        )

    price_meta: dict[str, Any] = {}
    meta_file = price_dir / "metadata.json"
    if meta_file.is_file():
        price_meta = json.loads(meta_file.read_text(encoding="utf-8"))

    dataset_info: dict[str, Any] = {
        "universe_path": str(universe_path),
        "universe_manifest_sha256": manifest_sha256(universe_path),
        "price_retrieved_at": price_meta.get("retrieved_at"),
        "price_provider": price_meta.get("provider", "yfinance"),
        "price_period": price_meta.get("period"),
        "benchmark_mapping": manifest.benchmark_mapping(),
        "fx_pairs": list(manifest.fx_pairs),
        "currency_normalization_method": "point_in_time_fx_to_usd (INR matched local against ^NSEI)",
        "coverage": {
            "by_market_samples": market_cov,
            "by_currency_samples": currency_cov,
            "by_benchmark_samples": benchmark_cov,
            "tickers_trained": len({s.ticker for s in all_samples}),
            "tickers_total": len(manifest.assets),
        },
        "missing_data_counts": {
            "missing_price_tickers": missing_price_tickers,
            "missing_benchmark_files": missing_benchmarks,
            "missing_fx_files": missing_fx,
            "missing_benchmark_tickers": missing_benchmark_tickers,
            "short_history_tickers": short_history_tickers,
            "missing_rag_tickers": missing_rag_tickers,
            "skipped_dates_without_real_rag": diag_counts["skipped_missing_rag"],
            "rejected_non_real_rag_dates": diag_counts["rejected_non_real"],
        },
        "provenance_counts": {
            "real": sum(1 for s in all_samples if s.feature_provenance == "real"),
            "synthetic": sum(1 for s in all_samples if s.feature_provenance == "synthetic"),
            "fallback": sum(1 for s in all_samples if s.feature_provenance == "fallback"),
            "missing": diag_counts["skipped_missing_rag"],
        },
    }
    return all_samples, dataset_info


def load_real_dataset(
    tickers: list[str],
    price_dir: Path,
    benchmark_ticker: str = "SPY",
    db_path: Path | None = None,
    rag_data_path: Path | None = None,
    seq_len: int = 60,
    horizon_days: int = 21,
    start_date: date | None = None,
    end_date: date | None = None,
) -> list[FinancialTwoTowerSample]:
    """Load real training data for an explicit ticker list + single benchmark."""
    if not price_dir.is_dir():
        raise RealDataUnavailableError(
            f"Price directory does not exist: {price_dir}. "
            f"Real market prices are required when --synthetic-demo is not passed."
        )

    bench_path = resolve_symbol_csv(price_dir, benchmark_ticker)
    if not bench_path.is_file():
        raise RealDataUnavailableError(
            f"Benchmark price file missing: {bench_path}. "
            f"Real market prices are required when --synthetic-demo is not passed."
        )

    bench_series = load_price_series(bench_path)
    if len(bench_series) < seq_len + 10:
        raise RealDataUnavailableError(
            f"Benchmark {benchmark_ticker} price series has only {len(bench_series)} bars, "
            f"which is less than the required minimum ({seq_len + 10})."
        )

    rag_features_by_ticker_date: dict[str, dict[date, RAGFeatures]] = {t: {} for t in tickers}

    if rag_data_path and rag_data_path.is_file():
        loaded = load_rag_features_file(rag_data_path)
        for t in tickers:
            if t in loaded:
                rag_features_by_ticker_date[t] = loaded[t]
    elif db_path and db_path.is_file():
        import sqlite3
        try:
            conn = sqlite3.connect(str(db_path))
            cursor = conn.cursor()
            cursor.execute(
                "SELECT ticker, generated_at, signal_type, direction, confidence FROM signals"
            )
            for t, gen_at, _sig_type, dir_val, conf in cursor.fetchall():
                if t in rag_features_by_ticker_date:
                    dt = datetime.fromisoformat(gen_at[:19])
                    d = dt.date()
                    conf_f = float(conf) if conf is not None else 0.5
                    sent_val = conf_f if dir_val == "long" else (-conf_f if dir_val == "short" else 0.0)
                    rag_features_by_ticker_date[t][d] = RAGFeatures(
                        ticker=t,
                        as_of=dt.replace(tzinfo=timezone.utc),
                        sentiment_score=sent_val,
                        sentiment_confidence=conf_f,
                        trend_score=sent_val * 0.8,
                        evidence_ids=["db_signal"],
                        provenance="real",
                    )
            conn.close()
        except Exception as e:
            logger.debug("Could not load signals from database: %s", e)

    total_real_rag_dates = sum(len(d) for d in rag_features_by_ticker_date.values())
    if total_real_rag_dates < 10:
        raise RealDataUnavailableError(
            f"Real qualitative RAG data is not configured for {tickers} (found {total_real_rag_dates} "
            f"aligned RAG feature dates, need >= 10). Provide precomputed RAG features via --rag-data."
        )

    all_samples: list[FinancialTwoTowerSample] = []
    missing_tickers: list[str] = []

    for ticker in tickers:
        asset_path = resolve_symbol_csv(price_dir, ticker)
        if not asset_path.is_file():
            missing_tickers.append(ticker)
            continue

        asset_series = load_price_series(asset_path)
        if len(asset_series) < seq_len + 10:
            continue

        ticker_samples = build_samples_from_price_series(
            ticker=ticker,
            asset_series=asset_series,
            benchmark_series=bench_series,
            rag_features_by_date=rag_features_by_ticker_date.get(ticker),
            seq_len=seq_len,
            horizon_days=horizon_days,
            start_date=start_date,
            end_date=end_date,
            benchmark_ticker=benchmark_ticker,
            is_synthetic=False,
            require_real_rag=True,
        )
        all_samples.extend(ticker_samples)

    if missing_tickers and not all_samples:
        raise RealDataUnavailableError(
            f"Required price files missing for tickers: {missing_tickers} in {price_dir}."
        )

    if len(all_samples) < 20:
        raise RealDataUnavailableError(
            f"Insufficient real training samples constructed ({len(all_samples)} samples, need >= 20)."
        )

    return all_samples


def train_and_evaluate_workflow(
    samples: list[FinancialTwoTowerSample],
    checkpoint_path: Path,
    data_mode: str,
    epochs: int = 5,
    batch_size: int = 16,
    lr: float = 1e-3,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seq_len: int = 60,
    horizon_days: int = 21,
    in_features: int = 4,
    d_model: int = 64,
    rag_dim: int = 128,
    hidden_dim: int = 128,
    device: str = "cpu",
    extra_metadata: dict[str, Any] | None = None,
    sample_stride: int = 1,
    batch_mode: str = "date_grouped",
    neutralize_targets: bool = True,
    market_balance: bool = True,
    dropout: float = 0.25,
    weight_decay: float = 1e-2,
    early_stopping_patience: int = 6,
    tx_cost_bps: float = 10.0,
    portfolio_quantile: float = 0.2,
    seed: int = 42,
) -> tuple[CAPMTimeSeriesModel, NeuralFusionNet, dict[str, Any]]:
    """Execute complete Two-Tower joint training, validation, testing, and checkpointing."""
    require_real_rag = (data_mode == "real")
    logger.info("Splitting %d samples chronologically...", len(samples))
    split = split_chronologically(samples, val_ratio=val_ratio, test_ratio=test_ratio)

    train_samples = stride_samples_by_date(split.train_samples, sample_stride=sample_stride)
    if not train_samples:
        train_samples = split.train_samples

    train_ds = FinancialTwoTowerDataset(
        train_samples, rag_dim=rag_dim, require_real_rag=require_real_rag
    )
    val_ds = FinancialTwoTowerDataset(
        split.val_samples, rag_dim=rag_dim, require_real_rag=require_real_rag
    )
    test_ds = FinancialTwoTowerDataset(
        split.test_samples, rag_dim=rag_dim, require_real_rag=require_real_rag
    )

    ts_model = CAPMTimeSeriesModel(
        in_features=in_features, d_model=d_model, seq_len=seq_len, num_layers=3, dropout=dropout
    )
    fusion_net = NeuralFusionNet(
        rag_dim=rag_dim, dl_dim=d_model, hidden_dim=hidden_dim, dropout=dropout
    )

    ts_model.to(device)
    fusion_net.to(device)

    optimizer = torch.optim.AdamW(
        list(ts_model.parameters()) + list(fusion_net.parameters()),
        lr=lr,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=lr * 0.05
    )
    criterion = CompositeAlphaLoss()

    best_val_loss = float("inf")
    best_ts_state: dict[str, Any] = {}
    best_fusion_state: dict[str, Any] = {}
    best_epoch = 1
    best_val_metrics: dict[str, Any] = {}
    history_records: list[dict[str, Any]] = []
    stale_epochs = 0
    stopped_early = False

    print("\n" + "=" * 102)
    print(
        f"  THINKALPHA TWO-TOWER JOINT TRAINING ({data_mode.upper()}) "
        f"[stride={sample_stride}, batch={batch_mode}, train_n={len(train_ds)}]"
    )
    print("=" * 102)
    print(
        f"{'Epoch':<6} | {'Train Loss':<11} | {'Mean Alpha':<11} | "
        f"{'Mean Beta':<10} | {'Mean Unc':<9} | {'Val Loss':<10} | {'Val Sharpe':<11} | {'Val IC':<8} | {'Val Hit':<8}"
    )
    print("-" * 102)

    for epoch in range(1, epochs + 1):
        epoch_history = train_two_tower_model(
            ts_model,
            fusion_net,
            train_ds,
            epochs=1,
            batch_size=batch_size,
            lr=lr,
            device=device,
            optimizer=optimizer,
            criterion=criterion,
            batch_mode=batch_mode,
            neutralize_targets=neutralize_targets,
            market_balance=market_balance,
            horizon_days=horizon_days,
            seed=seed + epoch,
        )
        scheduler.step()
        train_stats = epoch_history[0] if epoch_history else {}
        t_loss = float(train_stats.get("loss", 0.0))
        t_alpha = float(train_stats.get("mean_alpha", 0.0))
        t_beta = float(train_stats.get("mean_beta", 1.0))
        t_unc = float(train_stats.get("mean_uncertainty", 0.0))

        val_eval = evaluate_two_tower_model(
            ts_model,
            fusion_net,
            val_ds,
            batch_size=batch_size,
            device=device,
            criterion=criterion,
            detailed=False,
            horizon_days=horizon_days,
            tx_cost_bps=tx_cost_bps,
            portfolio_quantile=portfolio_quantile,
        )
        v_loss = float(val_eval.get("loss", 0.0))
        v_sharpe = float(val_eval.get("strategy_sharpe", 0.0))
        v_ic = float(val_eval.get("information_coefficient", 0.0))
        v_hit = float(val_eval.get("hit_rate", 0.5))

        print(
            f"{epoch:<6} | {t_loss:<11.5f} | {t_alpha:<11.5f} | "
            f"{t_beta:<10.4f} | {t_unc:<9.4f} | {v_loss:<10.5f} | {v_sharpe:<11.4f} | {v_ic:<8.4f} | {v_hit:<8.2%}"
        )

        history_records.append({
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": t_loss,
            "train_alpha": t_alpha,
            "train_beta": t_beta,
            "train_uncertainty": t_unc,
            "mean_alpha": t_alpha,
            "mean_beta": t_beta,
            "val_loss": v_loss,
            "val_sharpe": v_sharpe,
            "val_ic": v_ic,
            "val_hit_rate": v_hit,
            "val_metrics": val_eval,
        })

        if v_loss < best_val_loss:
            best_val_loss = v_loss
            best_epoch = epoch
            best_val_metrics = dict(val_eval)
            best_ts_state = {k: v.cpu().clone() for k, v in ts_model.state_dict().items()}
            best_fusion_state = {k: v.cpu().clone() for k, v in fusion_net.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if early_stopping_patience > 0 and stale_epochs >= early_stopping_patience:
                stopped_early = True
                logger.info(
                    "Early stopping triggered at epoch %d (best_epoch=%d, val_loss=%.5f)",
                    epoch,
                    best_epoch,
                    best_val_loss,
                )
                break

    print("-" * 102)
    logger.info("Best validation epoch=%d (loss=%.5f)", best_epoch, best_val_loss)

    if best_ts_state and best_fusion_state:
        ts_model.load_state_dict(best_ts_state)
        fusion_net.load_state_dict(best_fusion_state)

    test_eval = evaluate_two_tower_model(
        ts_model,
        fusion_net,
        test_ds,
        batch_size=batch_size,
        device=device,
        criterion=criterion,
        detailed=True,
        horizon_days=horizon_days,
        tx_cost_bps=tx_cost_bps,
        portfolio_quantile=portfolio_quantile,
    )

    nop = test_eval.get("non_overlapping_portfolio") or {}

    print("\n" + "=" * 102)
    print("  OUT-OF-SAMPLE TEST SET EVALUATION")
    print("=" * 102)
    print(f"  Test Samples         : {len(test_ds)}")
    print(f"  Test Loss            : {test_eval.get('loss', 0.0):.5f}")
    print(f"  Test Strategy Sharpe : {test_eval.get('strategy_sharpe', 0.0):.4f} (ann={test_eval.get('annualized_sharpe', 0.0):.4f})")
    print(f"  Test Hit Rate        : {test_eval.get('hit_rate', 0.5):.2%}")
    print(f"  Test IC (Spearman)   : {test_eval.get('information_coefficient', 0.0):.4f} (cross-sectional={test_eval.get('cross_sectional_ic', 0.0):.4f})")
    print(f"  Test Mean Alpha      : {test_eval.get('mean_alpha', 0.0):.5f} (std={test_eval.get('std_alpha', 0.0):.5f})")
    print(f"  Test Mean Beta       : {test_eval.get('mean_beta', 1.0):.4f} (std={test_eval.get('std_beta', 0.0):.4f}, target_corr={test_eval.get('beta_target_correlation', 0.0):.4f})")
    print(f"  Test Mean Volatility : {test_eval.get('mean_volatility', 0.0):.4f} (std={test_eval.get('std_volatility', 0.0):.4f}, target_corr={test_eval.get('volatility_target_correlation', 0.0):.4f})")
    print(f"  Test Mean Uncertainty: {test_eval.get('mean_uncertainty', 0.0):.5f} (cal_corr={test_eval.get('uncertainty_calibration_correlation', 0.0):.4f})")
    if nop:
        print(
            f"  Non-Overlapping L/S  : periods={nop.get('rebalance_count', 0)} "
            f"gross_sharpe={nop.get('annualized_gross_sharpe', 0.0):+.4f} "
            f"net_sharpe={nop.get('annualized_net_sharpe', 0.0):+.4f} "
            f"ann_turnover={nop.get('annualized_turnover', 0.0):.2f}x "
            f"cost={nop.get('tx_cost_bps', tx_cost_bps):.1f}bps"
        )
    if test_eval.get("per_market"):
        print("  Per-Market Test Metrics:")
        for mkt, ms in sorted(test_eval["per_market"].items()):
            print(
                f"    - {mkt:<11}: n={ms['sample_count']:<5} tickers={ms['ticker_count']:<3} "
                f"hit={ms['hit_rate']:.2%} ic={ms['information_coefficient']:+.3f} "
                f"sharpe={ms['strategy_sharpe']:+.3f} "
                f"alpha={ms['mean_alpha']:+.4f} beta={ms['mean_beta']:.3f} (sd={ms['std_beta']:.3f})"
            )
    print("=" * 102 + "\n")

    tickers_universe = sorted({s.ticker for s in samples})
    dataset_period = {
        "start": min(s.as_of.date() if isinstance(s.as_of, datetime) else s.as_of for s in samples).isoformat(),
        "end": max(s.as_of.date() if isinstance(s.as_of, datetime) else s.as_of for s in samples).isoformat(),
    }

    metadata: dict[str, Any] = {
        "data_mode": data_mode,
        "is_synthetic": (data_mode == "synthetic_demo"),
        "created_at": utcnow().isoformat(),
        "dataset_period": dataset_period,
        "split_periods": {
            "train": [split.train_period[0].isoformat(), split.train_period[1].isoformat()] if split.train_period else None,
            "val": [split.val_period[0].isoformat(), split.val_period[1].isoformat()] if split.val_period else None,
            "test": [split.test_period[0].isoformat(), split.test_period[1].isoformat()] if split.test_period else None,
        },
        "ticker_universe": tickers_universe,
        "sample_counts": {
            "total": len(samples),
            "train": len(train_ds),
            "train_unstrided": len(split.train_samples),
            "val": len(split.val_samples),
            "test": len(split.test_samples),
            "purged": split.purged_count,
        },
        "feature_dimensions": {
            "in_features": in_features,
            "d_model": d_model,
            "seq_len": seq_len,
            "rag_dim": rag_dim,
            "dl_dim": d_model,
            "hidden_dim": hidden_dim,
        },
        "hyperparameters": {
            "epochs": epochs,
            "epochs_completed": len(history_records),
            "stopped_early": stopped_early,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "dropout": dropout,
            "horizon_days": horizon_days,
            "sample_stride": sample_stride,
            "batch_mode": batch_mode,
            "neutralize_targets": neutralize_targets,
            "market_balance": market_balance,
            "early_stopping_patience": early_stopping_patience,
            "tx_cost_bps": tx_cost_bps,
            "portfolio_quantile": portfolio_quantile,
            "loss_objective": "composite",
            "val_ratio": val_ratio,
            "test_ratio": test_ratio,
        },
        "best_epoch": best_epoch,
        **(extra_metadata or {}),
        "metrics": {
            "best_val": best_val_metrics,
            "test": test_eval,
            "epoch_history": history_records,
        },
    }

    saved_path = save_checkpoint(
        checkpoint_path,
        ts_model=ts_model,
        fusion_net=fusion_net,
        optimizer=optimizer,
        metadata=metadata,
    )
    logger.info("Saved best model checkpoint to %s", saved_path)

    sidecar_json = checkpoint_path.with_suffix(".json")
    sidecar_json.write_text(json.dumps(metadata, indent=2, default=str) + "\n", encoding="utf-8")
    logger.info("Saved metadata JSON sidecar to %s", sidecar_json)

    return ts_model, fusion_net, metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="ThinkAlpha Multi-Market Two-Tower Model Training Workflow",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--universe", type=Path, default=None, help="Path to data/universe.json")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Root data directory")
    parser.add_argument("--price-dir", type=Path, default=None, help="Price CSV directory")
    parser.add_argument("--db-path", type=Path, default=None, help="SQLite DB path fallback")
    parser.add_argument("--rag-data", type=Path, default=None, help="Path to RAG features JSON/JSONL")
    parser.add_argument(
        "--checkpoint-path",
        "--output",
        dest="checkpoint_path",
        type=Path,
        default=Path("data/models/two_tower_best.pt"),
        help="Target output checkpoint path",
    )
    parser.add_argument("--tickers", type=str, default="AAPL", help="Comma-separated fallback tickers")
    parser.add_argument("--benchmark", type=str, default="SPY", help="Fallback benchmark symbol")
    parser.add_argument("--start-date", type=str, default=None)
    parser.add_argument("--end-date", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seq-len", type=int, default=60)
    parser.add_argument("--horizon-days", type=int, default=21)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--sample-stride", type=int, default=5, help="Decision-date stride for training samples")
    parser.add_argument("--batch-mode", choices=["date_grouped", "shuffled"], default="date_grouped")
    parser.add_argument("--neutralize-targets", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--market-balance", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--early-stopping-patience", type=int, default=6)
    parser.add_argument("--tx-cost-bps", type=float, default=10.0, help="Transaction cost in bps for net portfolio Sharpe")
    parser.add_argument("--portfolio-quantile", type=float, default=0.2, help="Long-short tail quantile")
    parser.add_argument("--strict-universe", action="store_true", help="Fail if any universe ticker lacks data")
    parser.add_argument("--synthetic-demo", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")

    args = parser.parse_args(argv)
    torch.manual_seed(args.seed)

    price_dir = args.price_dir or (args.data_dir / "prices")
    db_path = args.db_path or (args.data_dir / "alpha.db")
    start_d = date.fromisoformat(args.start_date) if args.start_date else None
    end_d = date.fromisoformat(args.end_date) if args.end_date else None

    extra_metadata: dict[str, Any] = {}

    if args.synthetic_demo:
        data_mode = "synthetic_demo"
        tickers = (
            load_universe(args.universe).tickers
            if args.universe and args.universe.is_file()
            else [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
        )
        samples = generate_synthetic_demo_dataset(
            tickers=tickers,
            benchmark_ticker=args.benchmark,
            n_days=350,
            seq_len=args.seq_len,
            horizon_days=args.horizon_days,
            seed=args.seed,
        )
    elif args.universe is not None:
        data_mode = "real"
        manifest = load_universe(args.universe)
        rag_path = args.rag_data or (args.data_dir / "rag_features.jsonl")
        try:
            samples, extra_metadata = load_real_universe_dataset(
                manifest=manifest,
                universe_path=args.universe,
                price_dir=price_dir,
                rag_data_path=rag_path,
                seq_len=args.seq_len,
                horizon_days=args.horizon_days,
                start_date=start_d,
                end_date=end_d,
                strict_universe=args.strict_universe,
            )
        except RealDataUnavailableError as exc:
            logger.error("Real universe data unavailable: %s", exc)
            print(f"ERROR: REAL TRAINING DATA UNAVAILABLE: {exc}", file=sys.stderr)
            return 1
    else:
        data_mode = "real"
        tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
        try:
            samples = load_real_dataset(
                tickers=tickers,
                price_dir=price_dir,
                benchmark_ticker=args.benchmark,
                db_path=db_path,
                rag_data_path=args.rag_data,
                seq_len=args.seq_len,
                horizon_days=args.horizon_days,
                start_date=start_d,
                end_date=end_d,
            )
        except RealDataUnavailableError as exc:
            logger.error("Real data unavailable: %s", exc)
            print(f"ERROR: REAL TRAINING DATA UNAVAILABLE: {exc}", file=sys.stderr)
            return 1

    train_and_evaluate_workflow(
        samples=samples,
        checkpoint_path=args.checkpoint_path,
        data_mode=data_mode,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seq_len=args.seq_len,
        horizon_days=args.horizon_days,
        device=args.device,
        extra_metadata=extra_metadata,
        sample_stride=args.sample_stride,
        batch_mode=args.batch_mode,
        neutralize_targets=args.neutralize_targets,
        market_balance=args.market_balance,
        dropout=args.dropout,
        weight_decay=args.weight_decay,
        early_stopping_patience=args.early_stopping_patience,
        tx_cost_bps=args.tx_cost_bps,
        portfolio_quantile=args.portfolio_quantile,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
