"""Lightweight online inference runtime for the winning CAPM + Alpha model.

Pure NumPy + stdlib JSON (zero PyTorch / scikit-learn required at serving time),
making it instant (<2 ms) and safe inside Render Starter (512 MB RAM, CPU-only).
"""

from __future__ import annotations

import json
import math
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np

from alpha.models.capm import (
    EXTRA_QUANT_FEATURE_NAMES,
    FUNDAMENTAL_FEATURE_NAMES,
    QUANT_FEATURE_NAMES,
    RAG_SCALAR_FEATURE_NAMES,
    TRADING_DAYS_PER_YEAR,
    CAPMEstimate,
    estimate_vasicek_beta,
    extract_extra_quant_features,
    extract_quant_features,
    extract_rag_scalar_features,
)
from alpha.schemas import CAPMFeatures, Direction, FusionSignal, RAGFeatures
from alpha.utils import stable_id

DEFAULT_MODEL_CARD_PATH = Path("data/models/alpha_model_card.json")
DEFAULT_MODEL_WEIGHTS_PATH = Path("data/models/alpha_model_weights.npz")


class RuntimeCAPMAlphaModel:
    """Zero-PyTorch serving artifact for Vasicek CAPM + residual Jensen's alpha."""

    def __init__(
        self,
        card: dict[str, Any],
        weights: np.ndarray,
        bias: float,
        mean: np.ndarray,
        scale: np.ndarray,
        fundamental_snapshot: dict[str, list[float]] | None = None,
    ) -> None:
        self.card = card
        self.weights = weights.astype(np.float64)
        self.bias = float(bias)
        self.mean = mean.astype(np.float64)
        self.scale = np.where(np.abs(scale.astype(np.float64)) > 1e-8, scale.astype(np.float64), 1.0)
        self.fundamental_snapshot = fundamental_snapshot or {}
        self.model_version = str(card.get("selected_model", {}).get("name", "capm-vasicek-ridge-v1"))
        self.feature_mode = str(card.get("selected_model", {}).get("feature_mode", "joint"))
        self.resid_std = float(card.get("selected_model", {}).get("oos_residual_std", 0.06))
        self.neutral_threshold = float(card.get("selected_model", {}).get("neutral_threshold", 0.004))
        self.prior_var = float(card.get("capm_config", {}).get("vasicek_prior_var", 0.25))
        self.beta_clip = tuple(card.get("capm_config", {}).get("beta_clip", [-0.5, 3.0]))

    @classmethod
    def load(
        cls,
        card_path: Path = DEFAULT_MODEL_CARD_PATH,
        weights_path: Path = DEFAULT_MODEL_WEIGHTS_PATH,
    ) -> RuntimeCAPMAlphaModel | None:
        if not card_path.is_file() or not weights_path.is_file():
            return None
        card = json.loads(card_path.read_text(encoding="utf-8"))
        data = np.load(weights_path)
        fund_snap: dict[str, list[float]] = {}
        snap_path = card_path.parent / "fundamental_snapshot.json"
        if snap_path.is_file():
            try:
                raw_snap = json.loads(snap_path.read_text(encoding="utf-8"))
                tickers_map = raw_snap.get("tickers", raw_snap) if isinstance(raw_snap, dict) else {}
                if isinstance(tickers_map, dict):
                    fund_snap = {str(k).upper(): [float(x) for x in v] for k, v in tickers_map.items() if isinstance(v, list)}
            except Exception:
                fund_snap = {}
        return cls(
            card=card,
            weights=data["coef"],
            bias=float(data["intercept"][0]),
            mean=data["mean"],
            scale=data["scale"],
            fundamental_snapshot=fund_snap,
        )

    def _build_feature_vector(
        self,
        quant_vec: np.ndarray,
        rag_vec: np.ndarray,
        extra_quant_vec: np.ndarray | None = None,
        fund_vec: np.ndarray | None = None,
    ) -> tuple[np.ndarray, bool]:
        if self.feature_mode == "quant_fundamental":
            eq = extra_quant_vec if extra_quant_vec is not None else np.zeros(len(EXTRA_QUANT_FEATURE_NAMES), dtype=np.float64)
            has_f = fund_vec is not None
            fv = fund_vec if fund_vec is not None else np.zeros(len(FUNDAMENTAL_FEATURE_NAMES), dtype=np.float64)
            raw = np.concatenate([quant_vec, eq, fv], axis=0)
            if raw.size < self.weights.size:
                raw = np.pad(raw, (0, self.weights.size - raw.size))
            elif raw.size > self.weights.size:
                raw = raw[: self.weights.size]
            return raw, has_f
        if self.feature_mode == "rag":
            raw = rag_vec
        elif self.feature_mode == "quant":
            raw = quant_vec
        else:
            raw = np.concatenate([quant_vec, rag_vec], axis=0)
        if raw.size < self.weights.size:
            raw = np.pad(raw, (0, self.weights.size - raw.size))
        elif raw.size > self.weights.size:
            raw = raw[: self.weights.size]
        return raw, True

    def predict(
        self,
        *,
        ticker: str,
        as_of: datetime,
        asset_series: list[tuple[date, float]],
        bench_series: list[tuple[date, float]],
        rag_features: RAGFeatures | None = None,
        benchmark_ticker: str = "SPY",
        currency: str = "USD",
        rf_annual: float = 0.04,
        market_exp_annual: float = 0.08,
        horizon_days: int = 21,
    ) -> tuple[FusionSignal, CAPMFeatures, CAPMEstimate]:
        """Compute strictly point-in-time Vasicek CAPM baseline + residual alpha forecast."""
        as_of_date = as_of.date()
        a_map = {d: p for d, p in asset_series if d <= as_of_date and p > 0}
        b_map = {d: p for d, p in bench_series if d <= as_of_date and p > 0}
        common = sorted(set(a_map) & set(b_map))
        if len(common) < 25:
            raise ValueError(f"Insufficient aligned price history for {ticker} ({len(common)} bars < 25)")

        asset_rets = np.array(
            [(a_map[common[i]] - a_map[common[i - 1]]) / a_map[common[i - 1]] for i in range(1, len(common))],
            dtype=np.float64,
        )
        bench_rets = np.array(
            [(b_map[common[i]] - b_map[common[i - 1]]) / b_map[common[i - 1]] for i in range(1, len(common))],
            dtype=np.float64,
        )
        rf_daily = rf_annual / TRADING_DAYS_PER_YEAR

        capm_est = estimate_vasicek_beta(
            asset_rets[-60:],
            bench_rets[-60:],
            rf_daily,
            prior_beta=1.0,
            prior_var=self.prior_var,
            beta_clip=(float(self.beta_clip[0]), float(self.beta_clip[1])),
            market_exp_annual=market_exp_annual,
            horizon_days=horizon_days,
        )
        # Higher-R2 diagnostic beta (10y benchmark: 252d Vasicek R2 +0.431 vs 60d +0.387)
        # Exposed as metadata only so 60d-trained model weights have zero train/serve skew.
        capm_252 = (
            estimate_vasicek_beta(
                asset_rets[-252:],
                bench_rets[-252:],
                rf_daily,
                prior_beta=1.0,
                prior_var=self.prior_var,
                beta_clip=(float(self.beta_clip[0]), float(self.beta_clip[1])),
                market_exp_annual=market_exp_annual,
                horizon_days=horizon_days,
            )
            if asset_rets.size >= 120
            else capm_est
        )
        quant_vec, capm_est = extract_quant_features(asset_rets, bench_rets, rf_daily, capm=capm_est)
        rag_vec = extract_rag_scalar_features(rag_features)
        asset_px = np.array([a_map[d] for d in common], dtype=np.float64)
        extra_q_vec = extract_extra_quant_features(asset_px, asset_rets, bench_rets, rf_daily)
        snap_vals = self.fundamental_snapshot.get(ticker.upper())
        fund_vec = np.array(snap_vals, dtype=np.float64) if snap_vals and len(snap_vals) == len(FUNDAMENTAL_FEATURE_NAMES) else None
        x, has_fund = self._build_feature_vector(quant_vec, rag_vec, extra_q_vec, fund_vec)
        x_norm = np.clip((x - self.mean) / self.scale, -6.0, 6.0)
        # Missing SEC fundamentals for non-US/unseen tickers stay strictly neutral (z = 0.0)
        if self.feature_mode == "quant_fundamental" and not has_fund:
            q_len = len(QUANT_FEATURE_NAMES) + len(EXTRA_QUANT_FEATURE_NAMES)
            if x_norm.size > q_len:
                x_norm[q_len:] = 0.0

        pred_alpha = float(np.dot(x_norm, self.weights) + self.bias)
        pred_alpha = float(np.clip(pred_alpha, -0.15, 0.15))

        # Calibrated uncertainty scaled slightly by idiosyncratic vol ratio vs typical 25% vol
        vol_scale = max(0.65, min(2.0, capm_est.annualized_idio_vol / 0.25)) if capm_est.annualized_idio_vol > 0 else 1.0
        unc = max(0.01, self.resid_std * vol_scale)
        ci_half = 1.96 * unc

        # Calibrated conviction bounded carefully to prevent overconfident quant claims
        snr = abs(pred_alpha) / max(unc, 1e-4)
        conf = float(max(0.25, min(0.75, 1.0 / (1.0 + math.exp(-(snr * 3.0 - 0.6))))))

        if pred_alpha > self.neutral_threshold:
            direction = Direction.LONG
        elif pred_alpha < -self.neutral_threshold:
            direction = Direction.SHORT
        else:
            direction = Direction.NEUTRAL

        capm_features = CAPMFeatures(
            ticker=ticker,
            as_of=as_of,
            beta=round(capm_est.vasicek_beta, 4),
            expected_return=round(capm_est.capm_expected_return_horizon, 6),
            market_return=round(market_exp_annual, 4),
            risk_free_rate=round(rf_annual, 4),
            volatility=round(capm_est.annualized_idio_vol, 4),
            feature_vector=[round(float(v), 5) for v in quant_vec.tolist()],
            metadata={
                "benchmark_ticker": benchmark_ticker,
                "currency": currency,
                "capm_method": "vasicek_empirical_bayes",
                **capm_est.to_dict(),
            },
        )

        sig_id = stable_id(ticker, as_of.isoformat(), f"runtime:{self.model_version}")
        fusion = FusionSignal(
            signal_id=sig_id,
            ticker=ticker,
            as_of=as_of,
            predicted_alpha=round(pred_alpha, 6),
            confidence=round(conf, 4),
            ci_lower=round(pred_alpha - ci_half, 6),
            ci_upper=round(pred_alpha + ci_half, 6),
            uncertainty=round(unc, 6),
            direction=direction,
            horizon_days=horizon_days,
            rag_features=rag_features,
            capm_features=capm_features,
            metadata={
                "model_version": self.model_version,
                "is_trained": True,
                "runtime": "numpy_zero_torch",
                "capm_expected_return": capm_features.expected_return,
                "dynamic_beta": capm_est.vasicek_beta,
                "vasicek_beta_252d": capm_252.vasicek_beta,
                "ols_beta_252d": capm_252.ols_beta,
                "ols_beta": capm_est.ols_beta,
                "blume_beta": capm_est.blume_beta,
                "beta_se": capm_est.beta_se,
                "shrinkage_weight": capm_est.shrinkage_weight,
                "idio_vol": capm_est.annualized_idio_vol,
                "r_squared": capm_est.r_squared,
                "benchmark_ticker": benchmark_ticker,
                "currency": currency,
                "feature_names": (
                    list(QUANT_FEATURE_NAMES) + list(EXTRA_QUANT_FEATURE_NAMES) + list(FUNDAMENTAL_FEATURE_NAMES)
                    if self.feature_mode == "quant_fundamental"
                    else list(QUANT_FEATURE_NAMES) + list(RAG_SCALAR_FEATURE_NAMES)
                ),
                "has_sec_fundamentals": bool(self.feature_mode == "quant_fundamental" and has_fund),
            },
        )
        fusion.assert_point_in_time()
        return fusion, capm_features, capm_est


def load_model_card(card_path: Path = DEFAULT_MODEL_CARD_PATH) -> dict[str, Any] | None:
    """Read-only helper for exposing transparent benchmark metrics via /model/card."""
    if not card_path.is_file():
        return None
    try:
        return json.loads(card_path.read_text(encoding="utf-8"))
    except Exception:
        return None
