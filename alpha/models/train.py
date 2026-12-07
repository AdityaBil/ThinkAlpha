"""Differentiable Composite Quant Loss, Joint Training Loop, and Portfolio Evaluation."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from alpha.models.dataset import (
    DateBatchSampler,
    FinancialTwoTowerDataset,
    FinancialTwoTowerSample,
    compute_market_balanced_weights,
    compute_neutralized_targets,
    sample_as_of_date,
)
from alpha.models.fusion_net import NeuralFusionNet
from alpha.models.time_series import CAPMTimeSeriesModel
from alpha.validation import metrics as val_metrics


def compute_trailing_capm_targets(
    ts_tensor: torch.Tensor,
    annualize: float = 252.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute strictly point-in-time trailing OLS beta, annualized vol, and CAPM E(R)."""
    batch_size = ts_tensor.shape[0]
    in_feat = ts_tensor.shape[2]
    r_i = ts_tensor[:, :, 0]
    realized_vol = torch.clamp(
        torch.std(r_i, dim=1, unbiased=False, keepdim=True) * math.sqrt(annualize),
        min=1e-3,
        max=5.0,
    )
    if in_feat > 1:
        r_m = ts_tensor[:, :, 1]
        r_f = ts_tensor[:, :, 2] if in_feat > 2 else torch.zeros_like(r_i)
        ex_i = r_i - r_f
        ex_m = r_m - r_f
        ex_i_c = ex_i - torch.mean(ex_i, dim=1, keepdim=True)
        ex_m_c = ex_m - torch.mean(ex_m, dim=1, keepdim=True)
        cov = torch.mean(ex_i_c * ex_m_c, dim=1, keepdim=True)
        var_m = torch.mean(ex_m_c * ex_m_c, dim=1, keepdim=True)
        ridge = 1e-6
        realized_beta = torch.clamp(
            (cov + ridge * 1.0) / (var_m + ridge),
            min=-0.5,
            max=3.5,
        )
        rf_last = (
            ts_tensor[:, -1, 2:3]
            if in_feat > 2
            else torch.zeros((batch_size, 1), device=ts_tensor.device, dtype=ts_tensor.dtype)
        )
        rm_mean = torch.mean(r_m, dim=1, keepdim=True)
        target_capm_ret = rf_last + realized_beta * (rm_mean - rf_last)
    else:
        realized_beta = torch.ones((batch_size, 1), device=ts_tensor.device, dtype=ts_tensor.dtype)
        target_capm_ret = torch.mean(r_i, dim=1, keepdim=True)
    return realized_beta, realized_vol, target_capm_ret


def _weighted_mean(values: torch.Tensor, weights: torch.Tensor | None) -> torch.Tensor:
    if weights is None:
        return torch.mean(values)
    w = weights.view(-1)
    denom = torch.sum(w) + 1e-8
    return torch.sum(w * values.view(-1)) / denom


class SharpeRatioLoss(nn.Module):
    """Differentiable loss supporting pure Sharpe and composite calibrated alpha objectives."""

    def __init__(
        self,
        epsilon: float = 1e-6,
        temperature: float = 1.0,
        objective: str = "portfolio_return",
        alpha_l2: float = 0.0,
        sharpe_weight: float = 0.75,
        ic_weight: float = 1.0,
        return_weight: float = 6.0,
        mean_bias_weight: float = 40.0,
        uncertainty_weight: float = 2.0,
        unc_corr_weight: float = 0.5,
        beta_weight: float = 1.0,
        vol_weight: float = 1.0,
        capm_ret_weight: float = 1.0,
        beta_ortho_weight: float = 1.5,
    ) -> None:
        super().__init__()
        self.epsilon = epsilon
        self.temperature = temperature
        self.objective = objective
        self.alpha_l2 = alpha_l2
        self.sharpe_weight = sharpe_weight
        self.ic_weight = ic_weight
        self.return_weight = return_weight
        self.mean_bias_weight = mean_bias_weight
        self.uncertainty_weight = uncertainty_weight
        self.unc_corr_weight = unc_corr_weight
        self.beta_weight = beta_weight
        self.vol_weight = vol_weight
        self.capm_ret_weight = capm_ret_weight
        self.beta_ortho_weight = beta_ortho_weight
        self.last_components: dict[str, float] = {}

    def forward(
        self,
        predicted_alpha: torch.Tensor,
        future_return_target: torch.Tensor,
        confidence: torch.Tensor | None = None,
        *,
        uncertainty: torch.Tensor | None = None,
        beta: torch.Tensor | None = None,
        volatility: torch.Tensor | None = None,
        expected_return: torch.Tensor | None = None,
        target_beta: torch.Tensor | None = None,
        target_volatility: torch.Tensor | None = None,
        target_expected_return: torch.Tensor | None = None,
        sample_weights: torch.Tensor | None = None,
        fwd_asset_return: torch.Tensor | None = None,
        fwd_bench_return: torch.Tensor | None = None,
        horizon_days: int = 21,
    ) -> torch.Tensor:
        if self.objective == "pure_residual":
            residuals = predicted_alpha.view(-1)
            mu = torch.mean(residuals)
            sigma = torch.std(residuals, unbiased=False)
            return -mu / (sigma + self.epsilon)

        if self.objective == "portfolio_return":
            positions = torch.tanh(predicted_alpha.view(-1) / self.temperature)
            if confidence is not None:
                positions = positions * confidence.view(-1)

            returns = future_return_target.view(-1)
            strategy_returns = positions * returns

            if strategy_returns.numel() < 2:
                return F.smooth_l1_loss(positions, returns)

            mu = torch.mean(strategy_returns)
            sigma = torch.std(strategy_returns, unbiased=False)
            sharpe = mu / (sigma + self.epsilon)
            loss = -sharpe
            if self.alpha_l2 > 0.0:
                loss = loss + self.alpha_l2 * torch.mean(predicted_alpha.view(-1) ** 2)
            return loss

        # Composite Calibrated Loss
        alpha = predicted_alpha.view(-1)
        returns = future_return_target.view(-1)
        w: torch.Tensor | None = None
        if sample_weights is not None:
            w_raw = sample_weights.view(-1).to(device=alpha.device, dtype=alpha.dtype)
            w = w_raw / (torch.mean(w_raw) + 1e-8)

        zero = torch.zeros((), device=alpha.device, dtype=alpha.dtype)
        sharpe_loss = zero
        ic_loss = zero

        if alpha.numel() >= 2:
            alpha_mean = _weighted_mean(alpha, w)
            ret_mean = _weighted_mean(returns, w)
            alpha_c = alpha - alpha_mean
            ret_c = returns - ret_mean

            positions = torch.tanh(alpha_c / self.temperature)
            if confidence is not None:
                positions = positions * confidence.view(-1).detach()

            strat = positions * ret_c
            mu_p = _weighted_mean(strat, w)
            var_p = _weighted_mean((strat - mu_p) ** 2, w)
            sd_p = torch.sqrt(var_p + self.epsilon ** 2)
            sharpe_loss = -mu_p / (sd_p + self.epsilon)

            cov_ar = _weighted_mean(alpha_c * ret_c, w)
            norm_a = torch.sqrt(_weighted_mean(alpha_c ** 2, w) + 1e-8)
            norm_r = torch.sqrt(_weighted_mean(ret_c ** 2, w) + 1e-8)
            ic_loss = -cov_ar / (norm_a * norm_r + self.epsilon)
        else:
            alpha_mean = alpha.mean()

        huber_err = F.smooth_l1_loss(alpha, returns, beta=0.05, reduction="none")
        huber_loss = _weighted_mean(huber_err, w)
        mean_penalty = alpha_mean ** 2
        return_loss = self.return_weight * huber_loss + self.mean_bias_weight * mean_penalty

        unc_loss = zero
        if uncertainty is not None:
            unc = uncertainty.view(-1)
            err_target = torch.clamp(torch.abs(alpha.detach() - returns), min=5e-3, max=1.0)
            unc_err = F.smooth_l1_loss(unc, err_target, beta=0.02, reduction="none")
            # Heteroscedastic Gaussian NLL (scaled gently) + cross-sectional error-rank correlation
            var_u = unc ** 2 + 1e-6
            nll = 0.5 * (torch.log(var_u) + ((alpha.detach() - returns) ** 2) / var_u)
            unc_loss = self.uncertainty_weight * _weighted_mean(unc_err, w) + 0.05 * _weighted_mean(nll, w)
            if unc.numel() >= 3:
                u_c = unc - _weighted_mean(unc, w)
                e_c = err_target - _weighted_mean(err_target, w)
                u_corr = _weighted_mean(u_c * e_c, w) / (
                    torch.sqrt(_weighted_mean(u_c ** 2, w) + 1e-8)
                    * torch.sqrt(_weighted_mean(e_c ** 2, w) + 1e-8)
                    + self.epsilon
                )
                unc_loss = unc_loss - self.unc_corr_weight * u_corr

        beta_ortho_loss = zero
        if self.beta_ortho_weight > 0.0 and target_beta is not None and alpha.numel() >= 3:
            tb = target_beta.view(-1)
            tb_c = tb - _weighted_mean(tb, w)
            a_c = alpha - _weighted_mean(alpha, w)
            b_corr = _weighted_mean(a_c * tb_c, w) / (
                torch.sqrt(_weighted_mean(a_c ** 2, w) + 1e-8)
                * torch.sqrt(_weighted_mean(tb_c ** 2, w) + 1e-8)
                + self.epsilon
            )
            beta_ortho_loss = self.beta_ortho_weight * (b_corr ** 2)

        beta_loss = zero
        if beta is not None and target_beta is not None:
            b_err = F.smooth_l1_loss(
                beta.view(-1), target_beta.view(-1), beta=0.1, reduction="none"
            )
            beta_loss = self.beta_weight * _weighted_mean(b_err, w)
            if fwd_asset_return is not None and fwd_bench_return is not None:
                rf_h = (0.04 / 252.0) * float(max(horizon_days, 1))
                fwd_capm = rf_h + beta.view(-1) * (fwd_bench_return.view(-1) - rf_h)
                fwd_err = F.smooth_l1_loss(
                    fwd_capm, fwd_asset_return.view(-1), beta=0.05, reduction="none"
                )
                beta_loss = beta_loss + 0.5 * self.beta_weight * _weighted_mean(fwd_err, w)

        vol_loss = zero
        if volatility is not None and target_volatility is not None:
            v_err = F.smooth_l1_loss(
                volatility.view(-1), target_volatility.view(-1), beta=0.05, reduction="none"
            )
            vol_loss = self.vol_weight * _weighted_mean(v_err, w)

        capm_ret_loss = zero
        if expected_return is not None and target_expected_return is not None:
            er_err = F.smooth_l1_loss(
                expected_return.view(-1),
                target_expected_return.view(-1),
                beta=0.005,
                reduction="none",
            )
            capm_ret_loss = self.capm_ret_weight * _weighted_mean(er_err, w)

        l2_reg = self.alpha_l2 * _weighted_mean(alpha ** 2, w) if self.alpha_l2 > 0.0 else zero

        total = (
            self.sharpe_weight * sharpe_loss
            + self.ic_weight * ic_loss
            + return_loss
            + unc_loss
            + beta_ortho_loss
            + beta_loss
            + vol_loss
            + capm_ret_loss
            + l2_reg
        )
        self.last_components = {
            "sharpe_loss": float(sharpe_loss.item()),
            "ic_loss": float(ic_loss.item()),
            "return_loss": float(return_loss.item()),
            "unc_loss": float(unc_loss.item()),
            "beta_ortho_loss": float(beta_ortho_loss.item()),
            "beta_loss": float(beta_loss.item()),
            "vol_loss": float(vol_loss.item()),
            "capm_ret_loss": float(capm_ret_loss.item()),
        }
        return total


class CompositeAlphaLoss(SharpeRatioLoss):
    """Calibrated multi-objective loss for Two-Tower alpha, beta, volatility, and uncertainty."""

    def __init__(
        self,
        epsilon: float = 1e-6,
        temperature: float = 0.05,
        alpha_l2: float = 0.5,
        sharpe_weight: float = 0.75,
        ic_weight: float = 1.0,
        return_weight: float = 6.0,
        mean_bias_weight: float = 40.0,
        uncertainty_weight: float = 2.0,
        unc_corr_weight: float = 0.5,
        beta_weight: float = 1.0,
        vol_weight: float = 1.0,
        capm_ret_weight: float = 1.0,
        beta_ortho_weight: float = 1.5,
    ) -> None:
        super().__init__(
            epsilon=epsilon,
            temperature=temperature,
            objective="composite",
            alpha_l2=alpha_l2,
            sharpe_weight=sharpe_weight,
            ic_weight=ic_weight,
            return_weight=return_weight,
            mean_bias_weight=mean_bias_weight,
            uncertainty_weight=uncertainty_weight,
            unc_corr_weight=unc_corr_weight,
            beta_weight=beta_weight,
            vol_weight=vol_weight,
            capm_ret_weight=capm_ret_weight,
            beta_ortho_weight=beta_ortho_weight,
        )


class _IndexedTrainDataset(Dataset):
    """Internal wrapper attaching precomputed targets, sample weights, and forward CAPM returns."""

    def __init__(
        self,
        base_dataset: FinancialTwoTowerDataset,
        targets: Sequence[float] | None = None,
        weights: Sequence[float] | None = None,
    ) -> None:
        self.base_dataset = base_dataset
        self.targets = list(targets) if targets is not None else None
        self.weights = list(weights) if weights is not None else None

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(
        self, idx: int
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        ts_t, rag_t, target_t = self.base_dataset[idx]
        if self.targets is not None:
            target_t = torch.tensor([float(self.targets[idx])], dtype=torch.float32)
        w = float(self.weights[idx]) if self.weights is not None else 1.0
        weight_t = torch.tensor(w, dtype=torch.float32)

        meta = self.base_dataset.samples[idx].metadata
        has_fwd = "asset_return" in meta and "bench_return" in meta
        fwd_a = float(meta.get("asset_return", 0.0)) if has_fwd else 0.0
        fwd_b = float(meta.get("bench_return", 0.0)) if has_fwd else 0.0
        return (
            ts_t,
            rag_t,
            target_t,
            weight_t,
            torch.tensor(fwd_a, dtype=torch.float32),
            torch.tensor(fwd_b, dtype=torch.float32),
            torch.tensor(1.0 if has_fwd else 0.0, dtype=torch.float32),
        )


def train_two_tower_step(
    ts_model: CAPMTimeSeriesModel,
    fusion_net: NeuralFusionNet,
    batch: tuple[torch.Tensor, ...],
    optimizer: torch.optim.Optimizer,
    criterion: SharpeRatioLoss,
    device: torch.device | str = "cpu",
    max_grad_norm: float = 1.0,
    horizon_days: int = 21,
) -> dict[str, float]:
    """Execute a single joint training step supervising both Tower B and Neural Fusion."""
    ts_model.train()
    fusion_net.train()

    sample_weights: torch.Tensor | None = None
    fwd_asset: torch.Tensor | None = None
    fwd_bench: torch.Tensor | None = None

    if len(batch) == 3:
        ts_tensor, rag_tensor, target_tensor = batch
    else:
        ts_tensor, rag_tensor, target_tensor, w_t, fa_t, fb_t, has_fwd_t = batch
        sample_weights = w_t.to(device)
        if bool(torch.all(has_fwd_t > 0.5).item()):
            fwd_asset = fa_t.to(device)
            fwd_bench = fb_t.to(device)

    ts_tensor = ts_tensor.to(device)
    rag_tensor = rag_tensor.to(device)
    target_tensor = target_tensor.to(device)

    optimizer.zero_grad()

    exp_return, beta, vol, x_dl = ts_model(ts_tensor)
    pred_alpha, uncertainty, confidence = fusion_net(rag_tensor, x_dl)
    target_beta, target_vol, target_capm_ret = compute_trailing_capm_targets(ts_tensor)

    loss = criterion(
        pred_alpha,
        target_tensor,
        confidence=confidence,
        uncertainty=uncertainty,
        beta=beta,
        volatility=vol,
        expected_return=exp_return,
        target_beta=target_beta,
        target_volatility=target_vol,
        target_expected_return=target_capm_ret,
        sample_weights=sample_weights,
        fwd_asset_return=fwd_asset,
        fwd_bench_return=fwd_bench,
        horizon_days=horizon_days,
    )
    loss.backward()
    if max_grad_norm > 0:
        torch.nn.utils.clip_grad_norm_(
            list(ts_model.parameters()) + list(fusion_net.parameters()),
            max_grad_norm,
        )
    optimizer.step()

    comp = getattr(criterion, "last_components", {})
    return {
        "loss": float(loss.item()),
        "mean_alpha": float(torch.mean(pred_alpha).item()),
        "mean_uncertainty": float(torch.mean(uncertainty).item()),
        "mean_beta": float(torch.mean(beta).item()),
        "std_beta": float(torch.std(beta, unbiased=False).item()) if beta.numel() > 1 else 0.0,
        "mean_volatility": float(torch.mean(vol).item()),
        "mean_expected_return": float(torch.mean(exp_return).item()),
        "beta_loss": float(comp.get("beta_loss", 0.0)),
        "vol_loss": float(comp.get("vol_loss", 0.0)),
        "unc_loss": float(comp.get("unc_loss", 0.0)),
    }


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2 or n != len(ys):
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = sum((x - mx) ** 2 for x in xs)
    dy = sum((y - my) ** 2 for y in ys)
    den = math.sqrt(dx * dy)
    return num / den if den > 1e-12 else 0.0


def compute_non_overlapping_portfolio_metrics(
    samples: Sequence[FinancialTwoTowerSample],
    alphas: Sequence[float],
    confidences: Sequence[float] | None = None,
    *,
    horizon_days: int = 21,
    quantile: float = 0.2,
    tx_cost_bps: float = 10.0,
) -> dict[str, Any]:
    """Simulate a non-overlapping long-short quantile portfolio rebalanced every horizon_days."""
    if not samples or len(samples) != len(alphas):
        return {}

    by_date: dict[date, list[tuple[FinancialTwoTowerSample, float, float]]] = defaultdict(list)
    confs = list(confidences) if confidences is not None else [1.0] * len(samples)
    for s, a, c in zip(samples, alphas, confs):
        by_date[sample_as_of_date(s)].append((s, float(a), float(c)))

    sorted_dates = sorted(by_date.keys())
    max_cs = max((len(v) for v in by_date.values()), default=0)
    min_req = 4 if max_cs >= 4 else 1

    prev_weights: dict[str, float] = {}
    periods: list[dict[str, Any]] = []
    next_eligible_date: date | None = None

    for d in sorted_dates:
        if next_eligible_date is not None and d <= next_eligible_date:
            continue
        rows = by_date[d]
        if len(rows) < min_req:
            continue

        rows_sorted = sorted(rows, key=lambda item: (-item[1], item[0].ticker))
        n_assets = len(rows_sorted)
        target_weights: dict[str, float] = {}

        if n_assets >= 2:
            k = max(1, min(n_assets // 2, int(round(n_assets * quantile))))
            long_w = 0.5 / k
            short_w = -0.5 / k
            for s, _a, _c in rows_sorted[:k]:
                target_weights[s.ticker] = long_w
            for s, _a, _c in rows_sorted[-k:]:
                target_weights[s.ticker] = short_w
            long_cnt, short_cnt = k, k
        else:
            s0, a0, _c0 = rows_sorted[0]
            w0 = 1.0 if a0 >= 0.0 else -1.0
            target_weights[s0.ticker] = w0
            long_cnt = 1 if w0 > 0 else 0
            short_cnt = 1 if w0 < 0 else 0

        ret_map = {s.ticker: float(s.future_return_target) for s, _a, _c in rows_sorted}
        gross_ret = sum(w * ret_map.get(tkr, 0.0) for tkr, w in target_weights.items())

        all_tkrs = set(target_weights.keys()) | set(prev_weights.keys())
        traded = sum(abs(target_weights.get(t, 0.0) - prev_weights.get(t, 0.0)) for t in all_tkrs)
        one_way_to = 0.5 * traded
        cost = traded * (float(tx_cost_bps) / 10_000.0)
        net_ret = gross_ret - cost

        hold_end = max(s.target_end_date for s, _a, _c in rows_sorted)
        hold_days = max(1, (hold_end - d).days)

        periods.append({
            "rebalance_date": d.isoformat(),
            "exit_date": hold_end.isoformat(),
            "hold_calendar_days": hold_days,
            "universe_size": n_assets,
            "long_count": long_cnt,
            "short_count": short_cnt,
            "gross_return": gross_ret,
            "cost": cost,
            "net_return": net_ret,
            "one_way_turnover": one_way_to,
        })
        prev_weights = target_weights
        next_eligible_date = hold_end

    if not periods:
        return {}

    n_per = len(periods)
    gross_rets = [float(p["gross_return"]) for p in periods]
    net_rets = [float(p["net_return"]) for p in periods]
    costs = [float(p["cost"]) for p in periods]
    turnovers = [float(p["one_way_turnover"]) for p in periods]
    rebalance_turnovers = turnovers[1:] if len(turnovers) > 1 else turnovers

    avg_cal_days = sum(float(p["hold_calendar_days"]) for p in periods) / n_per
    periods_per_year = 365.25 / max(avg_cal_days, 1.0)

    def _mean_sd(xs: list[float]) -> tuple[float, float]:
        m = sum(xs) / len(xs)
        if len(xs) < 2:
            return m, 0.0
        v = sum((x - m) ** 2 for x in xs) / (len(xs) - 1)
        return m, math.sqrt(v)

    g_mu, g_sd = _mean_sd(gross_rets)
    n_mu, n_sd = _mean_sd(net_rets)
    g_sharpe = (g_mu / g_sd) * math.sqrt(periods_per_year) if g_sd > 1e-12 else 0.0
    n_sharpe = (n_mu / n_sd) * math.sqrt(periods_per_year) if n_sd > 1e-12 else 0.0

    mean_to = sum(rebalance_turnovers) / len(rebalance_turnovers)

    return {
        "rebalance_count": n_per,
        "horizon_days": horizon_days,
        "quantile": quantile,
        "tx_cost_bps": float(tx_cost_bps),
        "periods_per_year": periods_per_year,
        "avg_hold_calendar_days": avg_cal_days,
        "gross_mean_period_return": g_mu,
        "net_mean_period_return": n_mu,
        "gross_period_std": g_sd,
        "net_period_std": n_sd,
        "annualized_gross_return": g_mu * periods_per_year,
        "annualized_net_return": n_mu * periods_per_year,
        "annualized_gross_sharpe": g_sharpe,
        "annualized_net_sharpe": n_sharpe,
        "mean_period_turnover": mean_to,
        "annualized_turnover": mean_to * periods_per_year,
        "total_cost_drag": sum(costs),
        "period_hit_rate": sum(1 for r in net_rets if r > 0.0) / n_per,
        "avg_long_count": sum(float(p["long_count"]) for p in periods) / n_per,
        "avg_short_count": sum(float(p["short_count"]) for p in periods) / n_per,
        "periods": periods,
    }


def _summarize_group(
    alphas: list[float],
    betas: list[float],
    uncertainties: list[float],
    confidences: list[float],
    targets: list[float],
    horizon_days: int = 21,
    vols: list[float] | None = None,
    exp_returns: list[float] | None = None,
    target_betas: list[float] | None = None,
    target_vols: list[float] | None = None,
) -> dict[str, float]:
    n = len(targets)
    if n == 0:
        return {}

    a_mean_all = sum(alphas) / n
    strat = [math.tanh((a - a_mean_all) / 0.05) * c * t for a, c, t in zip(alphas, confidences, targets)]
    mu = sum(strat) / n
    var = sum((x - mu) ** 2 for x in strat) / n
    sd = math.sqrt(var)
    sharpe = mu / (sd + 1e-6) if sd > 0 else 0.0
    ann_factor = math.sqrt(252.0 / max(horizon_days, 1))

    non_zero = [(a, t) for a, t in zip(alphas, targets) if t != 0.0]
    if non_zero:
        hits = sum(1 for a, t in non_zero if (a >= 0 and t > 0) or (a < 0 and t < 0))
        hit_rate = hits / len(non_zero)
    else:
        hit_rate = 0.5

    ic = val_metrics.spearman(alphas, targets) if n >= 3 else 0.0

    def _stats(vals: list[float]) -> tuple[float, float, float, float]:
        m = sum(vals) / len(vals)
        s = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))
        return m, s, min(vals), max(vals)

    a_m, a_s, a_min, a_max = _stats(alphas)
    b_m, b_s, b_min, b_max = _stats(betas)
    u_m, u_s, u_min, u_max = _stats(uncertainties)
    c_m, _, _, _ = _stats(confidences)

    abs_errs = [abs(a - t) for a, t in zip(alphas, targets)]
    unc_cal_corr = val_metrics.spearman(uncertainties, abs_errs) if n >= 3 else 0.0
    unc_mae = sum(abs(u - e) for u, e in zip(uncertainties, abs_errs)) / n

    summary: dict[str, float] = {
        "sample_count": n,
        "hit_rate": hit_rate,
        "information_coefficient": ic,
        "strategy_mean_return": mu,
        "strategy_std_return": sd,
        "strategy_sharpe": sharpe,
        "annualized_sharpe": sharpe * ann_factor,
        "mean_alpha": a_m,
        "std_alpha": a_s,
        "min_alpha": a_min,
        "max_alpha": a_max,
        "mean_beta": b_m,
        "std_beta": b_s,
        "min_beta": b_min,
        "max_beta": b_max,
        "mean_uncertainty": u_m,
        "std_uncertainty": u_s,
        "min_uncertainty": u_min,
        "max_uncertainty": u_max,
        "mean_confidence": c_m,
        "uncertainty_calibration_correlation": unc_cal_corr,
        "uncertainty_mae": unc_mae,
    }

    if vols:
        v_m, v_s, _, _ = _stats(vols)
        summary["mean_volatility"] = v_m
        summary["std_volatility"] = v_s
    if exp_returns:
        er_m, er_s, _, _ = _stats(exp_returns)
        summary["mean_expected_return"] = er_m
        summary["std_expected_return"] = er_s
    if target_betas:
        summary["beta_target_correlation"] = _pearson(betas, target_betas)
    if target_vols and vols:
        summary["volatility_target_correlation"] = _pearson(vols, target_vols)

    return summary


def evaluate_two_tower_model(
    ts_model: CAPMTimeSeriesModel,
    fusion_net: NeuralFusionNet,
    dataset: FinancialTwoTowerDataset,
    batch_size: int = 16,
    device: torch.device | str = "cpu",
    criterion: SharpeRatioLoss | None = None,
    detailed: bool = False,
    horizon_days: int = 21,
    tx_cost_bps: float = 10.0,
    portfolio_quantile: float = 0.2,
) -> dict[str, Any]:
    """Evaluate two-tower models on sample-level and non-overlapping portfolio metrics."""
    ts_model.eval()
    fusion_net.eval()
    if len(dataset) == 0:
        return {}

    crit = criterion or CompositeAlphaLoss()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    total_loss = 0.0
    all_alphas: list[torch.Tensor] = []
    all_betas: list[torch.Tensor] = []
    all_vols: list[torch.Tensor] = []
    all_exp_rets: list[torch.Tensor] = []
    all_uncertainties: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []
    all_confidences: list[torch.Tensor] = []
    all_target_betas: list[torch.Tensor] = []
    all_target_vols: list[torch.Tensor] = []

    with torch.no_grad():
        for batch in loader:
            ts_b, rag_b, target_b = batch
            ts_b = ts_b.to(device)
            rag_b = rag_b.to(device)
            target_b = target_b.to(device)

            exp_ret, beta, vol, x_dl = ts_model(ts_b)
            pred_alpha, uncertainty, confidence = fusion_net(rag_b, x_dl)
            t_beta, t_vol, t_capm_ret = compute_trailing_capm_targets(ts_b)

            loss = crit(
                pred_alpha,
                target_b,
                confidence=confidence,
                uncertainty=uncertainty,
                beta=beta,
                volatility=vol,
                expected_return=exp_ret,
                target_beta=t_beta,
                target_volatility=t_vol,
                target_expected_return=t_capm_ret,
                horizon_days=horizon_days,
            )
            total_loss += float(loss.item()) * len(target_b)

            all_alphas.append(pred_alpha.detach().cpu())
            all_betas.append(beta.detach().cpu())
            all_vols.append(vol.detach().cpu())
            all_exp_rets.append(exp_ret.detach().cpu())
            all_uncertainties.append(uncertainty.detach().cpu())
            all_targets.append(target_b.detach().cpu())
            all_confidences.append(confidence.detach().cpu())
            all_target_betas.append(t_beta.detach().cpu())
            all_target_vols.append(t_vol.detach().cpu())

    n = len(dataset)
    alphas_list = torch.cat(all_alphas, dim=0).view(-1).tolist()
    betas_list = torch.cat(all_betas, dim=0).view(-1).tolist()
    vols_list = torch.cat(all_vols, dim=0).view(-1).tolist()
    exp_rets_list = torch.cat(all_exp_rets, dim=0).view(-1).tolist()
    unc_list = torch.cat(all_uncertainties, dim=0).view(-1).tolist()
    targets_list = torch.cat(all_targets, dim=0).view(-1).tolist()
    conf_list = torch.cat(all_confidences, dim=0).view(-1).tolist()
    t_betas_list = torch.cat(all_target_betas, dim=0).view(-1).tolist()
    t_vols_list = torch.cat(all_target_vols, dim=0).view(-1).tolist()

    overall: dict[str, Any] = _summarize_group(
        alphas_list,
        betas_list,
        unc_list,
        conf_list,
        targets_list,
        horizon_days=horizon_days,
        vols=vols_list,
        exp_returns=exp_rets_list,
        target_betas=t_betas_list,
        target_vols=t_vols_list,
    )
    overall["loss"] = total_loss / n

    # Mean per-date cross-sectional Spearman IC across dates with >= 5 tickers
    date_buckets: dict[date, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))
    for idx, sample in enumerate(dataset.samples):
        d = sample_as_of_date(sample)
        date_buckets[d][0].append(alphas_list[idx])
        date_buckets[d][1].append(targets_list[idx])
    cs_ics = [
        val_metrics.spearman(da, dt)
        for da, dt in date_buckets.values()
        if len(da) >= 5
    ]
    overall["cross_sectional_ic"] = (sum(cs_ics) / len(cs_ics)) if cs_ics else overall["information_coefficient"]

    overall["non_overlapping_portfolio"] = compute_non_overlapping_portfolio_metrics(
        dataset.samples,
        alphas_list,
        conf_list,
        horizon_days=horizon_days,
        quantile=portfolio_quantile,
        tx_cost_bps=tx_cost_bps,
    )

    if not detailed:
        return overall

    market_buckets: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {"a": [], "b": [], "v": [], "er": [], "u": [], "c": [], "t": [], "tb": [], "tv": []}
    )
    ticker_buckets: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {"a": [], "b": [], "v": [], "er": [], "u": [], "c": [], "t": [], "tb": [], "tv": []}
    )
    ticker_meta: dict[str, dict[str, str]] = {}

    for idx, sample in enumerate(dataset.samples):
        m = sample.market or str(sample.metadata.get("market") or "Unknown")
        tkr = sample.ticker
        ticker_meta[tkr] = {
            "market": m,
            "benchmark": sample.benchmark_ticker,
            "currency": sample.asset_currency,
        }
        for bucket in (market_buckets[m], ticker_buckets[tkr]):
            bucket["a"].append(alphas_list[idx])
            bucket["b"].append(betas_list[idx])
            bucket["v"].append(vols_list[idx])
            bucket["er"].append(exp_rets_list[idx])
            bucket["u"].append(unc_list[idx])
            bucket["c"].append(conf_list[idx])
            bucket["t"].append(targets_list[idx])
            bucket["tb"].append(t_betas_list[idx])
            bucket["tv"].append(t_vols_list[idx])

    per_market: dict[str, Any] = {}
    for m, bkt in sorted(market_buckets.items()):
        stats = _summarize_group(
            bkt["a"],
            bkt["b"],
            bkt["u"],
            bkt["c"],
            bkt["t"],
            horizon_days=horizon_days,
            vols=bkt["v"],
            exp_returns=bkt["er"],
            target_betas=bkt["tb"],
            target_vols=bkt["tv"],
        )
        stats["ticker_count"] = sum(1 for tm in ticker_meta.values() if tm["market"] == m)
        per_market[m] = stats

    per_ticker: dict[str, Any] = {}
    for tkr, bkt in sorted(ticker_buckets.items()):
        stats = _summarize_group(
            bkt["a"],
            bkt["b"],
            bkt["u"],
            bkt["c"],
            bkt["t"],
            horizon_days=horizon_days,
            vols=bkt["v"],
            exp_returns=bkt["er"],
            target_betas=bkt["tb"],
            target_vols=bkt["tv"],
        )
        per_ticker[tkr] = {**ticker_meta[tkr], **stats}

    overall["per_market"] = per_market
    overall["per_ticker"] = per_ticker
    return overall


def train_two_tower_model(
    ts_model: CAPMTimeSeriesModel,
    fusion_net: NeuralFusionNet,
    train_dataset: FinancialTwoTowerDataset,
    epochs: int = 5,
    batch_size: int = 16,
    lr: float = 1e-3,
    device: torch.device | str = "cpu",
    val_dataset: FinancialTwoTowerDataset | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    criterion: SharpeRatioLoss | None = None,
    *,
    batch_mode: str = "date_grouped",
    neutralize_targets: bool = True,
    market_balance: bool = True,
    scheduler: Any | None = None,
    early_stopping_patience: int = 0,
    horizon_days: int = 21,
    seed: int = 42,
) -> list[dict[str, float]]:
    """Complete training loop for Two-Tower pipeline."""
    ts_model.to(device)
    fusion_net.to(device)

    train_targets = (
        compute_neutralized_targets(train_dataset.samples)
        if neutralize_targets and len(train_dataset.samples) > 0
        else None
    )
    train_weights = (
        compute_market_balanced_weights(train_dataset.samples)
        if market_balance and len(train_dataset.samples) > 0
        else None
    )
    wrapped_ds = _IndexedTrainDataset(
        train_dataset, targets=train_targets, weights=train_weights
    )

    if batch_mode == "date_grouped" and len(train_dataset.samples) > 0:
        sampler = DateBatchSampler(
            train_dataset.samples, batch_size=batch_size, shuffle=True, seed=seed
        )
        loader: DataLoader = DataLoader(wrapped_ds, batch_sampler=sampler)
    else:
        loader = DataLoader(wrapped_ds, batch_size=batch_size, shuffle=True)

    opt = optimizer or torch.optim.AdamW(
        list(ts_model.parameters()) + list(fusion_net.parameters()),
        lr=lr,
        weight_decay=1e-2,
    )
    crit = criterion or CompositeAlphaLoss()

    history: list[dict[str, float]] = []
    best_val_loss = float("inf")
    stale_epochs = 0

    for epoch in range(epochs):
        epoch_losses: list[float] = []
        epoch_alphas: list[float] = []
        epoch_betas: list[float] = []
        epoch_uncertainties: list[float] = []
        epoch_vols: list[float] = []

        for batch in loader:
            metrics = train_two_tower_step(
                ts_model,
                fusion_net,
                batch,
                opt,
                crit,
                device=device,
                horizon_days=horizon_days,
            )
            epoch_losses.append(metrics["loss"])
            epoch_alphas.append(metrics["mean_alpha"])
            epoch_betas.append(metrics["mean_beta"])
            epoch_uncertainties.append(metrics["mean_uncertainty"])
            epoch_vols.append(metrics["mean_volatility"])

        avg_loss = sum(epoch_losses) / max(len(epoch_losses), 1)
        avg_alpha = sum(epoch_alphas) / max(len(epoch_alphas), 1)
        avg_beta = sum(epoch_betas) / max(len(epoch_betas), 1)
        avg_unc = sum(epoch_uncertainties) / max(len(epoch_uncertainties), 1)
        avg_vol = sum(epoch_vols) / max(len(epoch_vols), 1)

        epoch_metrics: dict[str, float] = {
            "epoch": epoch + 1,
            "loss": avg_loss,
            "mean_alpha": avg_alpha,
            "mean_beta": avg_beta,
            "mean_uncertainty": avg_unc,
            "mean_volatility": avg_vol,
        }

        if val_dataset is not None and len(val_dataset) > 0:
            val_eval = evaluate_two_tower_model(
                ts_model,
                fusion_net,
                val_dataset,
                batch_size=batch_size,
                device=device,
                criterion=crit,
                horizon_days=horizon_days,
            )
            v_loss = float(val_eval.get("loss", 0.0))
            epoch_metrics["val_loss"] = v_loss
            epoch_metrics["val_sharpe"] = float(val_eval.get("strategy_sharpe", 0.0))
            epoch_metrics["val_hit_rate"] = float(val_eval.get("hit_rate", 0.5))
            epoch_metrics["val_ic"] = float(val_eval.get("information_coefficient", 0.0))

            if v_loss < best_val_loss:
                best_val_loss = v_loss
                stale_epochs = 0
            else:
                stale_epochs += 1

        if scheduler is not None:
            scheduler.step()

        history.append(epoch_metrics)

        if early_stopping_patience > 0 and stale_epochs >= early_stopping_patience:
            break

    return history


def save_checkpoint(
    path: str | Path,
    ts_model: CAPMTimeSeriesModel,
    fusion_net: NeuralFusionNet,
    optimizer: torch.optim.Optimizer | None = None,
    metadata: dict | None = None,
) -> Path:
    """Save two-tower models and training metadata to disk."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "ts_model_state": ts_model.state_dict(),
        "fusion_net_state": fusion_net.state_dict(),
        "metadata": metadata or {},
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    torch.save(payload, p)
    return p


def load_checkpoint(
    path: str | Path,
    ts_model: CAPMTimeSeriesModel | None = None,
    fusion_net: NeuralFusionNet | None = None,
    device: torch.device | str = "cpu",
) -> tuple[CAPMTimeSeriesModel, NeuralFusionNet, dict]:
    """Load two-tower models from a saved checkpoint."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {p}")
    checkpoint = torch.load(p, map_location=device, weights_only=False)
    meta = checkpoint.get("metadata", {})
    dims = meta.get("feature_dimensions", {})

    if ts_model is not None:
        model_ts = ts_model
    else:
        in_feat = dims.get("in_features")
        d_model = dims.get("d_model")
        seq_len = dims.get("seq_len", 60)
        ts_state = checkpoint.get("ts_model_state", {})
        if "input_proj.weight" in ts_state:
            w_proj = ts_state["input_proj.weight"]
            d_model = d_model or w_proj.shape[0]
            in_feat = in_feat or w_proj.shape[1]
        model_ts = CAPMTimeSeriesModel(
            in_features=in_feat or 4,
            d_model=d_model or 64,
            seq_len=seq_len or 60,
        )

    model_ts.load_state_dict(checkpoint["ts_model_state"])
    model_ts.to(device)
    model_ts.eval()

    if fusion_net is not None:
        net_fusion = fusion_net
    else:
        rag_dim = dims.get("rag_dim")
        dl_dim = dims.get("dl_dim", dims.get("d_model"))
        hidden_dim = dims.get("hidden_dim")
        fusion_state = checkpoint.get("fusion_net_state", {})
        if "w_rag.weight" in fusion_state:
            w_rag = fusion_state["w_rag.weight"]
            hidden_dim = hidden_dim or w_rag.shape[0]
            rag_dim = rag_dim or w_rag.shape[1]
        if "w_dl.weight" in fusion_state:
            w_dl = fusion_state["w_dl.weight"]
            dl_dim = dl_dim or w_dl.shape[1]
        net_fusion = NeuralFusionNet(
            rag_dim=rag_dim or 128,
            dl_dim=dl_dim or 64,
            hidden_dim=hidden_dim or 128,
        )

    net_fusion.load_state_dict(checkpoint["fusion_net_state"])
    net_fusion.is_trained = True
    net_fusion.to(device)
    net_fusion.eval()

    return model_ts, net_fusion, meta
