"""Deep Learning modules for Two-Tower Alpha generation and Neural Fusion."""

from alpha.models.dataset import (
    DateBatchSampler,
    FinancialTwoTowerDataset,
    FinancialTwoTowerSample,
    compute_market_balanced_weights,
    compute_neutralized_targets,
    stride_samples_by_date,
)
from alpha.models.fusion_net import NeuralFusionNet
from alpha.models.time_series import CAPMTimeSeriesModel
from alpha.models.train import (
    CompositeAlphaLoss,
    SharpeRatioLoss,
    compute_non_overlapping_portfolio_metrics,
    compute_trailing_capm_targets,
    train_two_tower_model,
    train_two_tower_step,
)

__all__ = [
    "CAPMTimeSeriesModel",
    "CompositeAlphaLoss",
    "DateBatchSampler",
    "FinancialTwoTowerDataset",
    "FinancialTwoTowerSample",
    "NeuralFusionNet",
    "SharpeRatioLoss",
    "compute_market_balanced_weights",
    "compute_neutralized_targets",
    "compute_non_overlapping_portfolio_metrics",
    "compute_trailing_capm_targets",
    "stride_samples_by_date",
    "train_two_tower_model",
    "train_two_tower_step",
]
