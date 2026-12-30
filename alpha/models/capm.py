"""Rigorous, pure-NumPy/stdlib CAPM estimation & econometric testing utilities.

Zero PyTorch dependency — safe to import on lightweight CPU hosts (e.g., Render Starter 512 MB).

Key formulas (all strictly point-in-time using returns <= t):
- Trailing OLS Beta:
    beta_ols = Cov(R_i - R_f, R_m - R_f) / Var(R_m - R_f)
- Blume-Adjusted Beta (mean-reversion adjustment toward market prior 1.0):
    beta_blume = (2/3) * beta_ols + (1/3) * 1.0
- Vasicek Empirical-Bayes Shrunk Beta (shrinks noisy betas more strongly):
    w_i = prior_var / (prior_var + SE(beta_ols)^2)
    beta_vasicek = w_i * beta_ols + (1 - w_i) * prior_beta
- CAPM Expected Return:
    E(R_i) = R_f + beta_i * (E(R_m) - R_f)
- Realized Jensen's Alpha (systematic risk removed):
    alpha_i = (R_i - R_f) - beta_i * (R_m - R_f)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

TRADING_DAYS_PER_YEAR = 252.0


@dataclass(frozen=True)
class CAPMEstimate:
    """Point-in-time CAPM beta, risk decomposition, and systematic expectation."""

    ols_beta: float
    blume_beta: float
    vasicek_beta: float
    beta_se: float
    shrinkage_weight: float
    annualized_total_vol: float
    annualized_idio_vol: float
    annualized_bench_vol: float
    r_squared: float
    trailing_annualized_alpha: float
    risk_free_annual: float
    market_exp_annual: float
    capm_expected_return_annual: float
    capm_expected_return_horizon: float
    n_obs: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "ols_beta": round(self.ols_beta, 5),
            "blume_beta": round(self.blume_beta, 5),
            "vasicek_beta": round(self.vasicek_beta, 5),
            "beta_se": round(self.beta_se, 5),
            "shrinkage_weight": round(self.shrinkage_weight, 4),
            "annualized_total_vol": round(self.annualized_total_vol, 5),
            "annualized_idio_vol": round(self.annualized_idio_vol, 5),
            "annualized_bench_vol": round(self.annualized_bench_vol, 5),
            "r_squared": round(self.r_squared, 4),
            "trailing_annualized_alpha": round(self.trailing_annualized_alpha, 5),
            "risk_free_annual": round(self.risk_free_annual, 5),
            "market_exp_annual": round(self.market_exp_annual, 5),
            "capm_expected_return_annual": round(self.capm_expected_return_annual, 5),
            "capm_expected_return_horizon": round(self.capm_expected_return_horizon, 5),
            "n_obs": self.n_obs,
        }


def capm_expected_return(beta: float, market_exp_return: float, rf_rate: float) -> float:
    """Standard CAPM security market line: E[R_i] = R_f + beta * (E[R_m] - R_f)."""
    return float(rf_rate + beta * (market_exp_return - rf_rate))


def jensen_alpha(
    realized_asset_ret: float,
    realized_bench_ret: float,
    rf_ret: float,
    beta: float,
) -> float:
    """Realized Jensen's alpha over a holding horizon: (R_i - R_f) - beta * (R_m - R_f)."""
    return float((realized_asset_ret - rf_ret) - beta * (realized_bench_ret - rf_ret))


def estimate_vasicek_beta(
    asset_rets: Sequence[float] | np.ndarray,
    bench_rets: Sequence[float] | np.ndarray,
    rf_rets: Sequence[float] | np.ndarray | float = 0.04 / TRADING_DAYS_PER_YEAR,
    *,
    prior_beta: float = 1.0,
    prior_var: float = 0.25,
    beta_clip: tuple[float, float] = (-0.5, 3.0),
    market_exp_annual: float = 0.08,
    horizon_days: int = 21,
) -> CAPMEstimate:
    """Estimate point-in-time OLS, Blume, and Vasicek empirical-Bayes CAPM betas."""
    r_i = np.asarray(asset_rets, dtype=np.float64)
    r_m = np.asarray(bench_rets, dtype=np.float64)
    n = int(min(r_i.size, r_m.size))
    if n < 2:
        rf_ann = float(np.mean(rf_rets) * TRADING_DAYS_PER_YEAR) if np.ndim(rf_rets) else float(rf_rets * TRADING_DAYS_PER_YEAR)
        er_ann = capm_expected_return(prior_beta, market_exp_annual, rf_ann)
        return CAPMEstimate(
            ols_beta=prior_beta,
            blume_beta=prior_beta,
            vasicek_beta=prior_beta,
            beta_se=1.0,
            shrinkage_weight=0.0,
            annualized_total_vol=0.0,
            annualized_idio_vol=0.0,
            annualized_bench_vol=0.0,
            r_squared=0.0,
            trailing_annualized_alpha=0.0,
            risk_free_annual=rf_ann,
            market_exp_annual=market_exp_annual,
            capm_expected_return_annual=er_ann,
            capm_expected_return_horizon=er_ann * (horizon_days / TRADING_DAYS_PER_YEAR),
            n_obs=n,
        )

    r_i = r_i[-n:]
    r_m = r_m[-n:]
    if np.ndim(rf_rets) == 0:
        r_f = np.full(n, float(rf_rets), dtype=np.float64)
    else:
        r_f = np.asarray(rf_rets, dtype=np.float64)[-n:]

    ex_i = r_i - r_f
    ex_m = r_m - r_f
    ex_i_mean = float(ex_i.mean())
    ex_m_mean = float(ex_m.mean())
    di = ex_i - ex_i_mean
    dm = ex_m - ex_m_mean

    s_mm = float(np.dot(dm, dm))
    s_im = float(np.dot(di, dm))
    s_ii = float(np.dot(di, di))

    if s_mm <= 1e-12 or n < 5:
        ols_beta = prior_beta
        alpha_daily = ex_i_mean - ols_beta * ex_m_mean
        resid = ex_i - (alpha_daily + ols_beta * ex_m)
        beta_se = 1.0
        r_sq = 0.0
    else:
        ols_beta = s_im / s_mm
        alpha_daily = ex_i_mean - ols_beta * ex_m_mean
        resid = ex_i - (alpha_daily + ols_beta * ex_m)
        dof = max(n - 2, 1)
        s_eps_sq = float(np.dot(resid, resid)) / dof
        beta_se = math.sqrt(max(s_eps_sq / s_mm, 1e-12))
        r_sq = max(0.0, min(1.0, (s_im * s_im) / max(s_ii * s_mm, 1e-12)))

    # Vasicek empirical-Bayes shrinkage toward cross-sectional market beta prior
    se_sq = beta_se * beta_se
    w_i = prior_var / (prior_var + se_sq) if (prior_var + se_sq) > 0 else 0.0
    vasicek_beta = w_i * ols_beta + (1.0 - w_i) * prior_beta
    blume_beta = (2.0 / 3.0) * ols_beta + (1.0 / 3.0) * prior_beta

    lo, hi = beta_clip
    ols_c = float(max(lo, min(hi, ols_beta)))
    blume_c = float(max(lo, min(hi, blume_beta)))
    vasicek_c = float(max(lo, min(hi, vasicek_beta)))

    sqrt_ann = math.sqrt(TRADING_DAYS_PER_YEAR)
    total_vol = float(np.std(r_i, ddof=1) * sqrt_ann) if n > 1 else 0.0
    bench_vol = float(np.std(r_m, ddof=1) * sqrt_ann) if n > 1 else 0.0
    idio_vol = float(np.std(resid, ddof=1) * sqrt_ann) if n > 2 else total_vol

    rf_ann = float(r_f[-1] * TRADING_DAYS_PER_YEAR)
    er_ann = capm_expected_return(vasicek_c, market_exp_annual, rf_ann)
    # Use standard trading-day scaling (~21 trading days per month; caller passes trading horizon)
    er_h = (rf_ann / TRADING_DAYS_PER_YEAR + vasicek_c * (market_exp_annual - rf_ann) / TRADING_DAYS_PER_YEAR) * float(horizon_days)

    return CAPMEstimate(
        ols_beta=ols_c,
        blume_beta=blume_c,
        vasicek_beta=vasicek_c,
        beta_se=float(min(beta_se, 5.0)),
        shrinkage_weight=float(max(0.0, min(1.0, w_i))),
        annualized_total_vol=total_vol,
        annualized_idio_vol=idio_vol,
        annualized_bench_vol=bench_vol,
        r_squared=r_sq,
        trailing_annualized_alpha=float(alpha_daily * TRADING_DAYS_PER_YEAR),
        risk_free_annual=rf_ann,
        market_exp_annual=market_exp_annual,
        capm_expected_return_annual=er_ann,
        capm_expected_return_horizon=er_h,
        n_obs=n,
    )


def _normal_two_sided_pvalue(z: float) -> float:
    """Two-sided p-value using math.erfc (stdlib only, no scipy needed at runtime)."""
    return float(math.erfc(abs(z) / math.sqrt(2.0)))


def newey_west_mean_tstat(series: Sequence[float] | np.ndarray, max_lag: int | None = None) -> tuple[float, float, float]:
    """Newey-West HAC mean, t-statistic, and approximate two-sided p-value."""
    x = np.asarray(series, dtype=np.float64)
    n = x.size
    if n == 0:
        return 0.0, 0.0, 1.0
    mu = float(x.mean())
    if n < 3:
        return mu, 0.0, 1.0
    lag = max_lag if max_lag is not None else int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    lag = max(0, min(lag, n - 2))
    xc = x - mu
    gamma0 = float(np.dot(xc, xc) / n)
    var_sum = gamma0
    for k in range(1, lag + 1):
        w = 1.0 - k / (lag + 1.0)
        cov_k = float(np.dot(xc[k:], xc[:-k]) / n)
        var_sum += 2.0 * w * cov_k
    se = math.sqrt(max(var_sum / n, 1e-18))
    if se <= 1e-12:
        return mu, 0.0, 1.0
    t_stat = mu / se
    return mu, float(t_stat), _normal_two_sided_pvalue(t_stat)


def newey_west_alpha_test(
    portfolio_excess_rets: Sequence[float] | np.ndarray,
    market_excess_rets: Sequence[float] | np.ndarray,
    max_lag: int | None = None,
) -> dict[str, float]:
    """OLS factor regression R_p - R_f = alpha + beta * (R_m - R_f) + eps with Newey-West HAC SEs."""
    y = np.asarray(portfolio_excess_rets, dtype=np.float64)
    m = np.asarray(market_excess_rets, dtype=np.float64)
    n = int(min(y.size, m.size))
    if n < 4:
        mu = float(y.mean()) if y.size else 0.0
        return {
            "alpha": mu,
            "beta": 0.0,
            "alpha_nw_tstat": 0.0,
            "alpha_pvalue": 1.0,
            "r_squared": 0.0,
            "n_periods": float(n),
        }

    y = y[:n]
    m = m[:n]
    X = np.column_stack([np.ones(n, dtype=np.float64), m])
    xtx = X.T @ X
    if np.linalg.det(xtx) <= 1e-16:
        mu, tstat, pval = newey_west_mean_tstat(y, max_lag=max_lag)
        return {
            "alpha": mu,
            "beta": 0.0,
            "alpha_nw_tstat": tstat,
            "alpha_pvalue": pval,
            "r_squared": 0.0,
            "n_periods": float(n),
        }
    xtx_inv = np.linalg.inv(xtx)
    coef = xtx_inv @ (X.T @ y)
    alpha, beta = float(coef[0]), float(coef[1])
    resid = y - X @ coef

    ss_tot = float(np.sum((y - y.mean()) ** 2))
    ss_res = float(np.sum(resid ** 2))
    r_sq = max(0.0, min(1.0, 1.0 - ss_res / ss_tot)) if ss_tot > 1e-16 else 0.0

    # Newey-West HAC covariance matrix
    lag = max_lag if max_lag is not None else int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    lag = max(0, min(lag, n - 2))
    scores = X * resid[:, None]  # (n, 2)
    meat = scores.T @ scores
    for k in range(1, lag + 1):
        w = 1.0 - k / (lag + 1.0)
        g_k = scores[k:].T @ scores[:-k]
        meat = meat + w * (g_k + g_k.T)
    cov_nw = xtx_inv @ meat @ xtx_inv
    se_alpha = math.sqrt(max(float(cov_nw[0, 0]), 1e-18))
    t_alpha = alpha / se_alpha if se_alpha > 1e-12 else 0.0

    return {
        "alpha": alpha,
        "beta": beta,
        "alpha_nw_tstat": float(t_alpha),
        "alpha_pvalue": _normal_two_sided_pvalue(t_alpha),
        "r_squared": float(r_sq),
        "n_periods": float(n),
    }


QUANT_FEATURE_NAMES: tuple[str, ...] = (
    "vasicek_beta",
    "beta_se",
    "beta_shrink_gap",
    "ann_total_vol",
    "ann_idio_vol",
    "r_squared",
    "capm_resid_mom_60d",
    "capm_resid_mom_120d",
    "reversal_5d",
    "reversal_21d",
    "drawdown_60d",
    "return_skew_60d",
    "idio_vol_ratio",
    "vol_trend_21_60",
)


def extract_quant_features(
    asset_rets: Sequence[float] | np.ndarray,
    bench_rets: Sequence[float] | np.ndarray,
    rf_daily: float = 0.04 / TRADING_DAYS_PER_YEAR,
    *,
    capm: CAPMEstimate | None = None,
) -> tuple[np.ndarray, CAPMEstimate]:
    """Compute strictly causal point-in-time quant/CAPM feature vector (14 dims)."""
    r_i = np.asarray(asset_rets, dtype=np.float64)
    r_m = np.asarray(bench_rets, dtype=np.float64)
    n = int(min(r_i.size, r_m.size))
    r_i = r_i[-n:]
    r_m = r_m[-n:]

    est = capm or estimate_vasicek_beta(r_i[-60:], r_m[-60:], rf_daily)
    beta_v = est.vasicek_beta

    # Residual (beta-adjusted) daily returns for factor-clean momentum/reversal
    ex_i = r_i - rf_daily
    ex_m = r_m - rf_daily
    resid_daily = ex_i - beta_v * ex_m

    w60 = resid_daily[-60:] if n >= 60 else resid_daily
    w120 = resid_daily[-120:] if n >= 120 else resid_daily
    rev5 = float(np.sum(resid_daily[-5:])) if n >= 5 else float(np.sum(resid_daily))
    rev21 = float(np.sum(resid_daily[-21:])) if n >= 21 else float(np.sum(resid_daily))

    # Cumulative drawdown proxy over last 60 trading days
    ri60 = r_i[-60:] if n >= 60 else r_i
    if ri60.size >= 2:
        cum = np.cumprod(1.0 + np.clip(ri60, -0.5, 1.0))
        peak = np.maximum.accumulate(cum)
        drawdown = float((cum[-1] - peak[-1]) / max(peak[-1], 1e-8))
    else:
        drawdown = 0.0

    # Return skewness proxy over 60d
    if w60.size >= 10 and float(np.std(w60)) > 1e-8:
        zc = (w60 - float(w60.mean())) / float(np.std(w60))
        skew = float(np.clip(np.mean(zc ** 3), -4.0, 4.0))
    else:
        skew = 0.0

    # Volatility regime: short 21d vol / 60d vol
    vol21 = float(np.std(r_i[-21:], ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR)) if n >= 21 else est.annualized_total_vol
    vol_trend = float(np.clip(vol21 / max(est.annualized_total_vol, 0.05) - 1.0, -1.0, 2.0))
    idio_ratio = float(np.clip(est.annualized_idio_vol / max(est.annualized_total_vol, 0.05), 0.0, 1.5))

    feats = np.array(
        [
            beta_v - 1.0,                               # centered Vasicek beta
            min(est.beta_se, 2.0),                      # beta estimation uncertainty
            est.ols_beta - beta_v,                      # empirical-Bayes shrinkage adjustment
            min(est.annualized_total_vol, 2.0),         # total annualized volatility
            min(est.annualized_idio_vol, 2.0),          # idiosyncratic annualized volatility
            est.r_squared,                              # systematic variance share
            float(np.clip(np.sum(w60), -1.0, 1.0)),     # 60d CAPM-residual momentum
            float(np.clip(np.sum(w120), -1.5, 1.5)),    # 120d CAPM-residual momentum
            float(np.clip(-rev5, -0.4, 0.4)),           # 5d residual reversal
            float(np.clip(-rev21, -0.6, 0.6)),          # 21d residual reversal
            float(np.clip(drawdown, -0.8, 0.0)),        # 60d drawdown
            skew,                                       # 60d residual skew
            idio_ratio,                                 # idiosyncratic / total vol
            vol_trend,                                  # short vs medium vol shift
        ],
        dtype=np.float64,
    )
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    return feats, est


RAG_SCALAR_FEATURE_NAMES: tuple[str, ...] = (
    "sentiment_score",
    "sentiment_confidence",
    "risk_score",
    "catalyst_score",
    "trend_score",
    "sentiment_x_conf",
    "net_catalyst_risk",
)

EXTRA_QUANT_FEATURE_NAMES: tuple[str, ...] = (
    "capm_resid_mom_12_1m",
    "high_52w_ratio",
)

FUNDAMENTAL_FEATURE_NAMES: tuple[str, ...] = (
    "sue_ni_yoy",
    "eps_sue_same_filing",
    "gross_margin_yoy",
    "revenue_yoy",
    "revenue_accel",
    "neg_sloan_accruals",
    "gross_profitability",
    "roa_ttm",
    "pead_freshness",
)


def extract_extra_quant_features(
    asset_prices: Sequence[float] | np.ndarray,
    asset_rets: Sequence[float] | np.ndarray,
    bench_rets: Sequence[float] | np.ndarray,
    rf_daily: float = 0.04 / TRADING_DAYS_PER_YEAR,
) -> np.ndarray:
    """Compute skip-1m CAPM residual momentum (12-1m) and 52w-high proximity (2 dims)."""
    r_i = np.asarray(asset_rets, dtype=np.float64)
    r_m = np.asarray(bench_rets, dtype=np.float64)
    px = np.asarray(asset_prices, dtype=np.float64)
    n = int(min(r_i.size, r_m.size))
    if n < 25:
        return np.zeros(len(EXTRA_QUANT_FEATURE_NAMES), dtype=np.float64)
    win = min(n, 252)
    ri_w = r_i[-win:]
    rm_w = r_m[-win:]
    est = estimate_vasicek_beta(ri_w, rm_w, rf_daily, prior_beta=1.0, prior_var=0.25)
    resid = (ri_w - rf_daily) - est.vasicek_beta * (rm_w - rf_daily)
    mom_12_1 = float(np.clip(np.sum(resid[:-21]), -2.0, 2.0)) if resid.size > 21 else 0.0
    px_w = px[-min(px.size, 253) :]
    hi_52w = float(px_w[-1] / max(float(np.max(px_w)), 1e-8)) - 1.0 if px_w.size >= 2 else 0.0
    arr = np.array([mom_12_1, hi_52w], dtype=np.float64)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def extract_rag_scalar_features(rag: Any | None) -> np.ndarray:
    """Extract compact, interpretable point-in-time RAG scalars (7 dims) without PyTorch."""
    if rag is None:
        return np.zeros(len(RAG_SCALAR_FEATURE_NAMES), dtype=np.float64)
    sent = float(getattr(rag, "sentiment_score", 0.0) or 0.0)
    sconf = float(getattr(rag, "sentiment_confidence", 0.5) or 0.5)
    risk = float(getattr(rag, "risk_score", 0.0) or 0.0)
    cat = float(getattr(rag, "catalyst_score", 0.0) or 0.0)
    trend = float(getattr(rag, "trend_score", 0.0) or 0.0)
    arr = np.array(
        [
            sent,
            sconf,
            risk,
            cat,
            trend,
            sent * sconf,
            cat + trend - risk,
        ],
        dtype=np.float64,
    )
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
