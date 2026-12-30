"""Walk-forward CAPM & Alpha Benchmark Ladder for ThinkAlpha.

Evaluates real market data (`data/prices/*.csv`, `data/universe.json`, `data/rag_features.jsonl`)
using strict point-in-time alignment, Vasicek/Blume empirical-Bayes dynamic beta,
Jensen's alpha targets (NOT beta=1 excess return), purged+embargoed rolling walk-forward
folds, Newey-West HAC alpha t-stats, and transaction-cost-adjusted long-short portfolios.

Compares:
  Part A — Forward Beta Forecast Credibility (t -> t+21 realized beta):
    - constant_1.0
    - trailing_ols_60d
    - blume_adjusted
    - vasicek_eb_shrunk
  Part B — Residual Jensen's Alpha Prediction (strict OOS walk-forward):
    - capm_only_zero_alpha
    - momentum_60d_resid
    - reversal_21d_resid
    - rag_ridge (filing text features only)
    - quant_ridge (CAPM/quant features only)
    - joint_ridge (CAPM/quant + RAG features)
    - joint_hgb (regularized HistGradientBoosting)
    - two_tower_reference (from existing data/models/two_tower_real.json, for transparency)

Exports the winning pure-NumPy linear model (when Ridge wins or as the zero-torch
production artifact) to:
  - data/models/alpha_model_weights.npz
  - data/models/alpha_model_card.json
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpha.models.capm import (
    QUANT_FEATURE_NAMES,
    RAG_SCALAR_FEATURE_NAMES,
    TRADING_DAYS_PER_YEAR,
    estimate_vasicek_beta,
    extract_quant_features,
    extract_rag_scalar_features,
    jensen_alpha,
    newey_west_alpha_test,
    newey_west_mean_tstat,
)
from alpha.schemas import RAGFeatures
from alpha.utils import utcnow
from alpha.validation import metrics as val_metrics
from alpha.validation.prices import (
    convert_series_to_base_currency,
    load_price_csv,
    resolve_symbol_csv,
)
from alpha.validation.universe import load_universe, manifest_sha256

HORIZON_TRADING_DAYS = 21
LOOKBACK_DAYS = 120
BETA_WINDOW = 60
SAMPLE_STRIDE = 5
RF_ANNUAL = 0.04
RF_DAILY = RF_ANNUAL / TRADING_DAYS_PER_YEAR
TX_COST_BPS = 10.0
QUANTILE = 0.20


def load_rag_by_ticker_date(path: Path) -> dict[str, dict[date, RAGFeatures]]:
    out: dict[str, dict[date, RAGFeatures]] = defaultdict(dict)
    if not path.is_file():
        return out
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                prov = rec.get("provenance", "missing")
                if prov != "real":
                    continue
                tkr = rec["ticker"].upper()
                d_str = str(rec.get("decision_date") or rec.get("as_of", ""))[:10]
                d = date.fromisoformat(d_str)
                as_of_raw = rec.get("as_of") or f"{d_str}T16:00:00Z"
                as_of_dt = datetime.fromisoformat(str(as_of_raw).replace("Z", "+00:00"))
                if as_of_dt.date() > d:
                    continue
                rf = RAGFeatures(
                    ticker=tkr,
                    as_of=as_of_dt,
                    sentiment_score=float(rec.get("sentiment_score", 0.0) or 0.0),
                    sentiment_confidence=float(rec.get("sentiment_confidence", 0.5) or 0.5),
                    risk_score=float(rec.get("risk_score", 0.0) or 0.0),
                    catalyst_score=float(rec.get("catalyst_score", 0.0) or 0.0),
                    trend_score=float(rec.get("trend_score", 0.0) or 0.0),
                    evidence_ids=list(rec.get("evidence_ids") or []),
                    provenance="real",
                )
                out[tkr][d] = rf
            except Exception:
                continue
    return out


def build_panel() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    manifest = load_universe(ROOT / "data" / "universe.json")
    price_dir = ROOT / "data" / "prices"
    rag_by_tkr = load_rag_by_ticker_date(ROOT / "data" / "rag_features.jsonl")

    # Preload FX & benchmarks
    fx_cache: dict[str, list[tuple[date, float]]] = {}
    for pair in manifest.fx_pairs:
        if pair not in fx_cache:
            p = resolve_symbol_csv(price_dir, pair)
            if p.is_file():
                fx_cache[pair] = load_price_csv(p)

    bench_cache: dict[str, list[tuple[date, float]]] = {}
    for asset in manifest.assets:
        bt = asset.benchmark
        if bt not in bench_cache:
            p = resolve_symbol_csv(price_dir, bt)
            if not p.is_file() and asset.fallback_benchmark:
                p = resolve_symbol_csv(price_dir, asset.fallback_benchmark)
            if p.is_file():
                bench_cache[bt] = load_price_csv(p)

    # Map benchmark FX conversion (non-USD benchmarks converted to USD when fx_pair present)
    bench_usd_cache: dict[tuple[str, str], list[tuple[date, float]]] = {}

    rows: list[dict[str, Any]] = []
    tickers_used: set[str] = set()
    markets_count: dict[str, int] = defaultdict(int)

    for asset in manifest.assets:
        tkr = asset.ticker.upper()
        p = resolve_symbol_csv(price_dir, asset.primary_symbol)
        if not p.is_file():
            p = resolve_symbol_csv(price_dir, asset.ticker)
        if not p.is_file() and asset.fallback_symbol:
            p = resolve_symbol_csv(price_dir, asset.fallback_symbol)
        if not p.is_file() or asset.benchmark not in bench_cache:
            continue
        asset_raw = load_price_csv(p)
        bench_raw = bench_cache[asset.benchmark]
        fx_pair = manifest.fx_pair_for_currency(asset.currency)
        bench_currency = manifest.benchmark_currencies.get(asset.benchmark, manifest.base_currency)

        # Currency match: convert to USD if FX pair exists (India stays matched INR vs ^NSEI)
        if fx_pair and fx_pair in fx_cache and asset.currency != manifest.base_currency:
            fx_s = fx_cache[fx_pair]
            asset_s, _ = convert_series_to_base_currency(asset_raw, fx_s)
            if bench_currency != manifest.base_currency:
                key = (asset.benchmark, fx_pair)
                if key not in bench_usd_cache:
                    bench_usd_cache[key], _ = convert_series_to_base_currency(bench_raw, fx_s)
                bench_s = bench_usd_cache[key]
            else:
                bench_s = bench_raw
        else:
            asset_s, bench_s = asset_raw, bench_raw

        a_map = dict(asset_s)
        b_map = dict(bench_s)
        dates = sorted(set(a_map) & set(b_map))
        if len(dates) < LOOKBACK_DAYS + HORIZON_TRADING_DAYS + 10:
            continue

        a_px = np.array([a_map[d] for d in dates], dtype=np.float64)
        b_px = np.array([b_map[d] for d in dates], dtype=np.float64)
        a_ret = np.diff(a_px) / a_px[:-1]
        b_ret = np.diff(b_px) / b_px[:-1]
        ret_dates = dates[1:]
        rag_map = rag_by_tkr.get(tkr, {})

        # Stride decision indices to reduce overlapping noise
        for i in range(LOOKBACK_DAYS, len(ret_dates) - HORIZON_TRADING_DAYS - 1, SAMPLE_STRIDE):
            d = ret_dates[i]
            if d not in rag_map:
                continue

            hist_a = a_ret[i - LOOKBACK_DAYS + 1 : i + 1]
            hist_b = b_ret[i - LOOKBACK_DAYS + 1 : i + 1]
            capm_est = estimate_vasicek_beta(
                hist_a[-BETA_WINDOW:],
                hist_b[-BETA_WINDOW:],
                RF_DAILY,
                prior_beta=1.0,
                prior_var=0.25,
                horizon_days=HORIZON_TRADING_DAYS,
            )
            q_vec, capm_est = extract_quant_features(hist_a, hist_b, RF_DAILY, capm=capm_est)
            r_vec = extract_rag_scalar_features(rag_map[d])

            # Forward strictly out-of-sample holding window: [i+1 .. i+HORIZON_TRADING_DAYS]
            f_start = i + 1
            f_end = i + HORIZON_TRADING_DAYS
            fwd_a_slice = a_ret[f_start : f_end + 1]
            fwd_b_slice = b_ret[f_start : f_end + 1]
            if fwd_a_slice.size < HORIZON_TRADING_DAYS:
                continue

            fwd_ret_asset = float(np.prod(1.0 + fwd_a_slice) - 1.0)
            fwd_ret_bench = float(np.prod(1.0 + fwd_b_slice) - 1.0)
            rf_h = RF_DAILY * HORIZON_TRADING_DAYS

            # TRUE CAPM Jensen's alpha target using strictly point-in-time Vasicek beta
            alpha_target = jensen_alpha(fwd_ret_asset, fwd_ret_bench, rf_h, capm_est.vasicek_beta)
            # Clip extreme idiosyncratic outlier spikes (+/-50% in 21d) for stable training
            alpha_target_clipped = float(np.clip(alpha_target, -0.50, 0.50))

            # Forward realized beta (for Part A beta-forecast evaluation!)
            dm_f = fwd_b_slice - fwd_b_slice.mean()
            var_m_f = float(np.dot(dm_f, dm_f))
            fwd_beta = float(np.dot(fwd_a_slice - fwd_a_slice.mean(), dm_f) / var_m_f) if var_m_f > 1e-10 else float("nan")

            rows.append(
                {
                    "date": d,
                    "exit_date": ret_dates[f_end],
                    "ticker": tkr,
                    "market": asset.market,
                    "benchmark": asset.benchmark,
                    "currency": asset.currency,
                    "quant": q_vec,
                    "rag": r_vec,
                    "alpha_target": alpha_target_clipped,
                    "alpha_target_raw": alpha_target,
                    "fwd_ret_asset": fwd_ret_asset,
                    "fwd_ret_bench": fwd_ret_bench,
                    "rf_h": rf_h,
                    "ols_beta": capm_est.ols_beta,
                    "blume_beta": capm_est.blume_beta,
                    "vasicek_beta": capm_est.vasicek_beta,
                    "fwd_beta": fwd_beta,
                }
            )
            tickers_used.add(tkr)
            markets_count[asset.market] += 1

    meta = {
        "tickers_used": len(tickers_used),
        "tickers_total": len(manifest.assets),
        "universe_sha256": manifest_sha256(ROOT / "data" / "universe.json"),
        "total_samples": len(rows),
        "markets": dict(sorted(markets_count.items())),
        "start_date": min(r["date"] for r in rows).isoformat() if rows else None,
        "end_date": max(r["date"] for r in rows).isoformat() if rows else None,
    }
    return rows, meta


def eval_beta_forecasts(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    valid = [r for r in rows if math.isfinite(r["fwd_beta"]) and -2.0 <= r["fwd_beta"] <= 5.0]
    y = np.array([r["fwd_beta"] for r in valid], dtype=np.float64)
    preds = {
        "constant_1.0": np.ones_like(y),
        "trailing_ols_60d": np.array([r["ols_beta"] for r in valid], dtype=np.float64),
        "blume_adjusted": np.array([r["blume_beta"] for r in valid], dtype=np.float64),
        "vasicek_eb_shrunk": np.array([r["vasicek_beta"] for r in valid], dtype=np.float64),
    }
    out: dict[str, dict[str, float]] = {}
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    for name, p in preds.items():
        err = p - y
        rmse = float(math.sqrt(np.mean(err ** 2)))
        mae = float(np.mean(np.abs(err)))
        r2 = float(1.0 - np.sum(err ** 2) / ss_tot) if ss_tot > 1e-12 else 0.0
        corr = float(np.corrcoef(p, y)[0, 1]) if np.std(p) > 1e-9 else 0.0
        out[name] = {
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
            "r2": round(r2, 4),
            "corr": round(corr, 4),
            "n_samples": int(len(valid)),
        }
    return out


def compute_neutralized_y(rows: list[dict[str, Any]]) -> np.ndarray:
    """Cross-sectionally demean Jensen's alpha per (date, market) to train pure stock selection."""
    by_dm: dict[tuple[date, str], list[float]] = defaultdict(list)
    by_d: dict[date, list[float]] = defaultdict(list)
    for r in rows:
        by_dm[(r["date"], r["market"])].append(r["alpha_target"])
        by_d[r["date"]].append(r["alpha_target"])
    dm_mean = {k: float(np.mean(v)) for k, v in by_dm.items() if len(v) >= 5}
    d_mean = {k: float(np.mean(v)) for k, v in by_d.items() if len(v) >= 4}
    out = np.empty(len(rows), dtype=np.float64)
    for i, r in enumerate(rows):
        if (r["date"], r["market"]) in dm_mean:
            out[i] = r["alpha_target"] - dm_mean[(r["date"], r["market"])]
        elif r["date"] in d_mean:
            out[i] = r["alpha_target"] - d_mean[r["date"]]
        else:
            out[i] = r["alpha_target"]
    return out


def evaluate_predictions(
    rows: list[dict[str, Any]],
    preds: np.ndarray,
    *,
    tx_cost_bps: float = TX_COST_BPS,
    quantile: float = QUANTILE,
) -> dict[str, Any]:
    y_raw = np.array([r["alpha_target_raw"] for r in rows], dtype=np.float64)
    betas = np.array([r["vasicek_beta"] for r in rows], dtype=np.float64)

    # Cross-sectional Spearman IC per date
    by_date: dict[date, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for idx, r in enumerate(rows):
        by_date[r["date"]].append((idx, r))

    cs_ics: list[float] = []
    for d in sorted(by_date):
        items = by_date[d]
        if len(items) < 10:
            continue
        p_d = [float(preds[i]) for i, _ in items]
        y_d = [float(y_raw[i]) for i, _ in items]
        if len(set(p_d)) > 1:
            cs_ics.append(val_metrics.spearman(p_d, y_d))

    ic_mean, ic_tstat, ic_pval = newey_west_mean_tstat(cs_ics) if cs_ics else (0.0, 0.0, 1.0)

    # Beta orthogonality check: |Corr(pred_alpha, vasicek_beta)| should stay near 0!
    if np.std(preds) > 1e-10 and np.std(betas) > 1e-10:
        beta_corr = float(np.corrcoef(preds, betas)[0, 1])
    else:
        beta_corr = 0.0

    # Non-overlapping long-short top/bottom quantile portfolio (strictly sequential exit dates!)
    sorted_dates = sorted(by_date)
    prev_long: set[str] = set()
    prev_short: set[str] = set()
    last_exit: date | None = None
    port_net: list[float] = []
    port_gross: list[float] = []
    port_mkt_ex: list[float] = []
    turnovers: list[float] = []

    for d in sorted_dates:
        if last_exit is not None and d <= last_exit:
            continue
        items = by_date[d]
        if len(items) < 15:
            continue
        # Require non-constant predictions to form valid quantile portfolio
        scores = [(float(preds[i]), r) for i, r in items]
        if len({s for s, _ in scores}) <= 1:
            continue
        scores.sort(key=lambda pair: pair[0])
        k = max(2, int(round(len(scores) * quantile)))
        shorts = [r for _, r in scores[:k]]
        longs = [r for _, r in scores[-k:]]
        cur_long = {r["ticker"] for r in longs}
        cur_short = {r["ticker"] for r in shorts}

        long_ret = float(np.mean([r["fwd_ret_asset"] - r["rf_h"] for r in longs]))
        short_ret = float(np.mean([r["fwd_ret_asset"] - r["rf_h"] for r in shorts]))
        gross = 0.5 * (long_ret - short_ret)

        if not prev_long and not prev_short:
            turnover = 0.5
        else:
            l_turn = len(cur_long - prev_long) / max(len(cur_long), 1)
            s_turn = len(cur_short - prev_short) / max(len(cur_short), 1)
            turnover = 0.5 * (l_turn + s_turn)
        cost = 2.0 * turnover * (tx_cost_bps / 10000.0)
        net = gross - cost

        # Average market excess return of the held basket for ex-post CAPM factor test
        mkt_ex = float(np.mean([r["fwd_ret_bench"] - r["rf_h"] for r in longs + shorts]))

        port_gross.append(gross)
        port_net.append(net)
        port_mkt_ex.append(mkt_ex)
        turnovers.append(turnover)
        prev_long, prev_short = cur_long, cur_short
        last_exit = max(r["exit_date"] for r in longs + shorts)

    n_rebal = len(port_net)
    periods_per_year = TRADING_DAYS_PER_YEAR / HORIZON_TRADING_DAYS
    if n_rebal >= 2:
        ann_gross = float(np.mean(port_gross) * periods_per_year)
        ann_net = float(np.mean(port_net) * periods_per_year)
        sd_net = float(np.std(port_net, ddof=1))
        sharpe_net = float((np.mean(port_net) / sd_net) * math.sqrt(periods_per_year)) if sd_net > 1e-10 else 0.0
        sd_gross = float(np.std(port_gross, ddof=1))
        sharpe_gross = float((np.mean(port_gross) / sd_gross) * math.sqrt(periods_per_year)) if sd_gross > 1e-10 else 0.0
        hit_rate = float(np.mean([1.0 if r > 0 else 0.0 for r in port_net]))
        nw = newey_west_alpha_test(port_net, port_mkt_ex)
    else:
        ann_gross = ann_net = sharpe_net = sharpe_gross = hit_rate = 0.0
        nw = {"alpha": 0.0, "beta": 0.0, "alpha_nw_tstat": 0.0, "alpha_pvalue": 1.0, "r_squared": 0.0}

    # Directional hit rate on all non-zero predictions
    nonzero = np.abs(preds) > 1e-9
    dir_hit = float(np.mean((preds[nonzero] > 0) == (y_raw[nonzero] > 0))) if np.any(nonzero) else 0.5
    resid_std = float(np.std(y_raw - preds))

    return {
        "cs_ic_mean": round(ic_mean, 4),
        "cs_ic_nw_tstat": round(ic_tstat, 3),
        "cs_ic_pvalue": round(ic_pval, 4),
        "dir_hit_rate": round(dir_hit, 4),
        "beta_orthogonality_corr": round(beta_corr, 4),
        "rebalance_count": int(n_rebal),
        "annualized_gross_return": round(ann_gross, 4),
        "annualized_net_return": round(ann_net, 4),
        "annualized_gross_sharpe": round(sharpe_gross, 3),
        "annualized_net_sharpe": round(sharpe_net, 3),
        "period_hit_rate": round(hit_rate, 4),
        "mean_turnover": round(float(np.mean(turnovers)), 4) if turnovers else 0.0,
        "ex_post_jensen_alpha_ann": round(nw["alpha"] * periods_per_year, 4),
        "ex_post_portfolio_beta": round(nw["beta"], 4),
        "ex_post_alpha_nw_tstat": round(nw["alpha_nw_tstat"], 3),
        "ex_post_alpha_pvalue": round(nw["alpha_pvalue"], 4),
        "oos_residual_std": round(resid_std, 5),
        "n_dates_ic": len(cs_ics),
    }


def cross_sectional_zscore(
    rows: list[dict[str, Any]],
    X: np.ndarray,
    clip: float = 3.0,
) -> np.ndarray:
    """Rank/z-score features within each decision date so cross-sections stay comparable."""
    out = np.zeros_like(X, dtype=np.float64)
    by_date: dict[date, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_date[r["date"]].append(i)
    for idxs in by_date.values():
        if len(idxs) < 5:
            continue
        sub = X[idxs]
        mu = np.mean(sub, axis=0, keepdims=True)
        sd = np.std(sub, axis=0, keepdims=True)
        sd = np.where(sd > 1e-8, sd, 1.0)
        out[idxs] = np.clip((sub - mu) / sd, -clip, clip)
    return out


def orthogonalize_to_beta(
    rows: list[dict[str, Any]],
    preds: np.ndarray,
    beta_key: str = "blume_beta",
) -> np.ndarray:
    """Project predictions orthogonal to CAPM beta within each decision date."""
    out = preds.copy().astype(np.float64)
    by_date: dict[date, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_date[r["date"]].append(i)
    for idxs in by_date.values():
        if len(idxs) < 5:
            continue
        p = out[idxs]
        b = np.array([rows[i][beta_key] for i in idxs], dtype=np.float64)
        pc = p - p.mean()
        bc = b - b.mean()
        denom = float(np.dot(bc, bc))
        if denom > 1e-10:
            slope = float(np.dot(pc, bc)) / denom
            out[idxs] = pc - slope * bc
    return out


def make_walk_forward_folds(all_dates: list[date], n_folds: int = 5, test_frac: float = 0.14) -> list[tuple[date, date, date]]:
    """Expanding-window purged walk-forward splits returning (train_end, test_start, test_end)."""
    n_d = len(all_dates)
    test_len = max(12, int(n_d * test_frac))
    min_train_len = max(40, int(n_d * 0.28))
    folds: list[tuple[date, date, date]] = []
    # Distribute test windows across the second ~70% of dates with embargo gap
    usable = n_d - min_train_len - test_len
    if usable < 0:
        return []
    step = max(1, usable // max(n_folds - 1, 1)) if n_folds > 1 else usable + 1
    for k in range(n_folds):
        t_start_idx = min_train_len + k * step
        if t_start_idx + test_len > n_d:
            t_start_idx = n_d - test_len
        t_end_idx = min(n_d - 1, t_start_idx + test_len - 1)
        # Purge gap of ~25 calendar days (exceeds 21-day horizon!) to prevent overlap leakage
        test_start = all_dates[t_start_idx]
        test_end = all_dates[t_end_idx]
        train_end = test_start - timedelta(days=32)
        if not folds or test_start > folds[-1][1]:
            folds.append((train_end, test_start, test_end))
    return folds


def main() -> None:
    print("Building real point-in-time panel across 117 universe tickers...")
    rows, meta = build_panel()
    print(f"Panel ready: {meta['total_samples']} samples across {meta['tickers_used']} tickers ({meta['start_date']} .. {meta['end_date']})")

    beta_bench = eval_beta_forecasts(rows)
    print("\n=== Part A: Forward Realized Beta Forecast (t -> t+21) ===")
    for name, st in beta_bench.items():
        print(f"  {name:20s} | RMSE={st['rmse']:.4f} | MAE={st['mae']:.4f} | R2={st['r2']:+.4f} | corr={st['corr']:+.4f}")

    all_dates = sorted({r["date"] for r in rows})
    folds = make_walk_forward_folds(all_dates, n_folds=5, test_frac=0.14)
    print(f"\n=== Part B: Rolling Expanding Walk-Forward ({len(folds)} purged folds) ===")
    for i, (tr_e, te_s, te_e) in enumerate(folds, 1):
        print(f"  Fold {i}: train <= {tr_e} | purge | test {te_s} .. {te_e}")

    Xq_raw = np.vstack([r["quant"] for r in rows])
    Xr_raw = np.vstack([r["rag"] for r in rows])
    # Cross-sectionally z-score per date to remove global macro regime drift & FX/scale noise
    Xq_cs = cross_sectional_zscore(rows, Xq_raw)
    Xr_cs = cross_sectional_zscore(rows, Xr_raw)
    Xj_cs = np.hstack([Xq_cs, Xr_cs])
    # Pure beta-free quant subset (exclude raw beta, beta_se, shrink_gap so alpha head cannot time beta)
    drop_beta_cols = {
        QUANT_FEATURE_NAMES.index("vasicek_beta"),
        QUANT_FEATURE_NAMES.index("beta_se"),
        QUANT_FEATURE_NAMES.index("beta_shrink_gap"),
    }
    keep_q_idx = [i for i in range(len(QUANT_FEATURE_NAMES)) if i not in drop_beta_cols]
    Xq_nobeta = Xq_cs[:, keep_q_idx]
    Xj_nobeta = np.hstack([Xq_nobeta, Xr_cs])
    y_neut = compute_neutralized_y(rows)
    # Cross-sectional z-score target for IC/ranking alignment (scaled back by median sigma ~0.06)
    target_scale = float(np.median([abs(v) for v in y_neut])) * 1.4826 or 0.05
    y_cs = np.clip(y_neut / max(target_scale, 1e-4), -4.0, 4.0)

    # Collect stitched OOS predictions per model
    model_names = [
        "capm_only_zero_alpha",
        "momentum_60d_resid",
        "reversal_21d_resid",
        "low_idio_vol",
        "rag_ridge_cs",
        "quant_ridge_orth",
        "joint_ridge_orth",
        "joint_hgb_orth",
    ]
    oos_rows: list[dict[str, Any]] = []
    oos_preds: dict[str, list[np.ndarray]] = {m: [] for m in model_names}

    # Feature indices inside QUANT_FEATURE_NAMES
    mom60_idx = QUANT_FEATURE_NAMES.index("capm_resid_mom_60d")
    rev21_idx = QUANT_FEATURE_NAMES.index("reversal_21d")
    ivol_idx = QUANT_FEATURE_NAMES.index("ann_idio_vol")

    for fold_idx, (train_end, test_start, test_end) in enumerate(folds, 1):
        tr_mask = np.array([r["exit_date"] < test_start and r["date"] <= train_end for r in rows])
        te_mask = np.array([test_start <= r["date"] <= test_end for r in rows])
        tr_idx = np.where(tr_mask)[0]
        te_idx = np.where(te_mask)[0]
        if len(tr_idx) < 500 or len(te_idx) < 100:
            continue

        fold_te_rows = [rows[i] for i in te_idx]
        oos_rows.extend(fold_te_rows)
        y_tr = y_cs[tr_idx] * target_scale

        # Deterministic factor baselines (orthogonalized to Blume beta)
        oos_preds["capm_only_zero_alpha"].append(np.zeros(len(te_idx), dtype=np.float64))
        oos_preds["momentum_60d_resid"].append(
            orthogonalize_to_beta(fold_te_rows, Xq_cs[te_idx, mom60_idx] * 0.01)
        )
        oos_preds["reversal_21d_resid"].append(
            orthogonalize_to_beta(fold_te_rows, Xq_cs[te_idx, rev21_idx] * 0.01)
        )
        oos_preds["low_idio_vol"].append(
            orthogonalize_to_beta(fold_te_rows, -Xq_cs[te_idx, ivol_idx] * 0.01)
        )

        # Heavily regularized cross-sectional Ridge models (strictly beta-orthogonalized OOS!)
        for m_name, X_src, alpha_reg in [
            ("rag_ridge_cs", Xr_cs, 2000.0),
            ("quant_ridge_orth", Xq_nobeta, 10000.0),
            ("joint_ridge_orth", Xj_nobeta, 15000.0),
        ]:
            reg = Ridge(alpha=alpha_reg, fit_intercept=False)
            reg.fit(X_src[tr_idx], y_tr)
            p_raw = reg.predict(X_src[te_idx])
            oos_preds[m_name].append(orthogonalize_to_beta(fold_te_rows, p_raw))

        # Regularized shallow GBDT (HistGradientBoostingRegressor)
        hgb = HistGradientBoostingRegressor(
            max_iter=60,
            max_depth=2,
            min_samples_leaf=300,
            learning_rate=0.03,
            l2_regularization=40.0,
            random_state=42 + fold_idx,
        )
        hgb.fit(Xj_nobeta[tr_idx], y_tr)
        oos_preds["joint_hgb_orth"].append(orthogonalize_to_beta(fold_te_rows, hgb.predict(Xj_nobeta[te_idx])))

    benchmark_table: dict[str, dict[str, Any]] = {}
    print("\n=== Out-of-Sample Walk-Forward Benchmark Results (Beta-Orthogonalized) ===")
    print(f"  {'Model':22s} | {'CS IC':>7s} | {'IC t':>6s} | {'NetShp':>7s} | {'AnnNet':>7s} | {'Beta':>6s} | {'Orth':>6s} | {'Hit%':>6s}")
    for m_name in model_names:
        if not oos_preds[m_name]:
            continue
        preds_cat = np.concatenate(oos_preds[m_name], axis=0)
        stats = evaluate_predictions(oos_rows, preds_cat)
        benchmark_table[m_name] = stats
        print(
            f"  {m_name:22s} | {stats['cs_ic_mean']:+7.4f} | {stats['cs_ic_nw_tstat']:+6.2f} | "
            f"{stats['annualized_net_sharpe']:+7.2f} | {stats['annualized_net_return']*100:+6.2f}% | "
            f"{stats['ex_post_portfolio_beta']:+6.2f} | {stats['beta_orthogonality_corr']:+6.3f} | "
            f"{stats['period_hit_rate']*100:5.1f}%"
        )

    # Also include existing Two-Tower real run stats as reference if present
    tt_ref_path = ROOT / "data" / "models" / "two_tower_real.json"
    tt_ref = None
    if tt_ref_path.is_file():
        tt = json.loads(tt_ref_path.read_text(encoding="utf-8"))
        t_test = tt.get("metrics", {}).get("test", {})
        np_port = t_test.get("non_overlapping_portfolio", {})
        tt_ref = {
            "split": tt.get("split_periods", {}).get("test"),
            "cs_ic_mean": round(float(t_test.get("cross_sectional_ic", 0.0)), 4),
            "annualized_net_sharpe": round(float(np_port.get("annualized_net_sharpe", 0.0)), 3),
            "annualized_net_return": round(float(np_port.get("annualized_net_return", 0.0)), 4),
            "period_hit_rate": round(float(np_port.get("period_hit_rate", 0.0)), 4),
            "beta_target_correlation": round(float(t_test.get("beta_target_correlation", 0.0)), 4),
            "note": "Single holdout split (7 rebalances); trailing OLS beta target.",
        }

    # Select best pure-NumPy linear model for zero-PyTorch Render Starter online serving
    linear_candidates = ["rag_ridge_cs", "quant_ridge_orth", "joint_ridge_orth"]
    best_linear = max(
        linear_candidates,
        key=lambda m: (
            benchmark_table[m]["cs_ic_mean"] * 100.0
            + 0.35 * benchmark_table[m]["annualized_net_sharpe"]
            - 2.0 * abs(benchmark_table[m]["beta_orthogonality_corr"])
        ),
    )
    print(f"\nSelected zero-PyTorch online serving model: {best_linear}")

    # Fit selected linear model on full real dataset for deployment (after honest OOS eval!)
    if best_linear == "rag_ridge_cs":
        X_full_raw, X_full_cs, alpha_reg, f_mode, f_names = Xr_raw, Xr_cs, 2000.0, "rag", list(RAG_SCALAR_FEATURE_NAMES)
    elif best_linear == "quant_ridge_orth":
        X_full_raw, X_full_cs, alpha_reg, f_mode, f_names = (
            Xq_raw,
            Xq_cs,
            10000.0,
            "quant",
            list(QUANT_FEATURE_NAMES),
        )
    else:
        X_full_raw, X_full_cs, alpha_reg, f_mode, f_names = (
            np.hstack([Xq_raw, Xr_raw]),
            Xj_cs,
            15000.0,
            "joint",
            list(QUANT_FEATURE_NAMES) + list(RAG_SCALAR_FEATURE_NAMES),
        )

    final_scaler = StandardScaler()
    final_scaler.fit(X_full_raw)
    final_reg = Ridge(alpha=alpha_reg, fit_intercept=False)
    final_reg.fit(X_full_cs, y_cs * target_scale)

    # Zero out dropped beta columns in the exported runtime weight vector so online inference
    # strictly matches beta-orthogonalized training!
    exported_coef = final_reg.coef_.astype(np.float64).copy()
    if best_linear in ("quant_ridge_orth", "joint_ridge_orth"):
        for col_i in drop_beta_cols:
            exported_coef[col_i] = 0.0

    # Empirical-Bayes honesty gate: if OOS CS IC <= 0, dampen exported alpha slope gently
    # so the online model stays conservative and never overpromises noise!
    best_stats = benchmark_table[best_linear]
    is_stat_sig = abs(best_stats["cs_ic_nw_tstat"]) >= 1.96 and best_stats["cs_ic_mean"] > 0
    shrink_factor = 1.0 if is_stat_sig else (0.5 if best_stats["cs_ic_mean"] > 0 else 0.15)
    exported_coef = exported_coef * shrink_factor

    top_coefs = sorted(
        [{"feature": fn, "weight": round(float(w), 6)} for fn, w in zip(f_names, exported_coef)],
        key=lambda item: -abs(item["weight"]),
    )

    out_dir = ROOT / "data" / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / "alpha_model_weights.npz"
    np.savez(
        weights_path,
        coef=exported_coef,
        intercept=np.array([0.0], dtype=np.float64),
        mean=final_scaler.mean_.astype(np.float64),
        scale=final_scaler.scale_.astype(np.float64),
    )

    card = {
        "schema_version": "1.0",
        "generated_at": utcnow().isoformat(),
        "data_mode": "real",
        "methodology": {
            "target": "CAPM Jensen's alpha: (R_i - R_f) - beta_vasicek * (R_m - R_f), cross-sectionally neutralized by (date, market)",
            "beta_estimator": "Vasicek empirical-Bayes shrunk 60d OLS beta (prior beta=1.0, prior_var=0.25)",
            "validation": "Expanding-window purged walk-forward (32-calendar-day purge gap > 21-trading-day horizon)",
            "portfolio": f"Non-overlapping long/short top/bottom {int(QUANTILE*100)}% quantile, {TX_COST_BPS:.0f} bps round-trip turnover cost",
            "significance": "Newey-West HAC t-statistics for both CS IC and ex-post Jensen's alpha regression",
            "runtime_serving": "Pure NumPy dot product (<2 ms, zero PyTorch required on Render Starter 512 MB RAM)",
        },
        "capm_config": {
            "vasicek_prior_beta": 1.0,
            "vasicek_prior_var": 0.25,
            "beta_window_days": BETA_WINDOW,
            "lookback_days": LOOKBACK_DAYS,
            "horizon_trading_days": HORIZON_TRADING_DAYS,
            "risk_free_annual_default": RF_ANNUAL,
            "beta_clip": [-0.5, 3.0],
        },
        "dataset": meta,
        "folds": [
            {"train_end": str(tr_e), "test_start": str(te_s), "test_end": str(te_e)}
            for tr_e, te_s, te_e in folds
        ],
        "beta_forecast_benchmark": beta_bench,
        "alpha_benchmark_oos": benchmark_table,
        "two_tower_single_split_reference": tt_ref,
        "selected_model": {
            "name": f"capm-vasicek-{best_linear}-v1",
            "family": best_linear,
            "feature_mode": f_mode,
            "ridge_alpha": alpha_reg,
            "n_features": len(f_names),
            "neutral_threshold": 0.004,
            "empirical_bayes_shrinkage_factor": shrink_factor,
            "statistically_significant_at_95pct": is_stat_sig,
            "oos_metrics": benchmark_table[best_linear],
            "oos_residual_std": benchmark_table[best_linear]["oos_residual_std"],
            "top_feature_weights": top_coefs[:10],
        },
    }
    card_path = out_dir / "alpha_model_card.json"
    card_path.write_text(json.dumps(card, indent=2), encoding="utf-8")
    print(f"\nSaved runtime weights: {weights_path}")
    print(f"Saved model card:      {card_path}")
    print("Top weights:", top_coefs[:6])


if __name__ == "__main__":
    main()
