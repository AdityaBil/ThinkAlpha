"""Alpha modeling package.

Light NumPy-only runtime modules (`capm`, `runtime_inference`) must stay importable
without PyTorch so CPU-only production hosts (e.g. Render Starter 512 MB RAM) can boot.
PyTorch training/deep-learning exports are resolved lazily via PEP 562 `__getattr__`.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "DateBatchSampler": ("alpha.models.dataset", "DateBatchSampler"),
    "FinancialTwoTowerDataset": ("alpha.models.dataset", "FinancialTwoTowerDataset"),
    "FinancialTwoTowerSample": ("alpha.models.dataset", "FinancialTwoTowerSample"),
    "compute_market_balanced_weights": ("alpha.models.dataset", "compute_market_balanced_weights"),
    "compute_neutralized_targets": ("alpha.models.dataset", "compute_neutralized_targets"),
    "stride_samples_by_date": ("alpha.models.dataset", "stride_samples_by_date"),
    "NeuralFusionNet": ("alpha.models.fusion_net", "NeuralFusionNet"),
    "CAPMTimeSeriesModel": ("alpha.models.time_series", "CAPMTimeSeriesModel"),
    "CompositeAlphaLoss": ("alpha.models.train", "CompositeAlphaLoss"),
    "SharpeRatioLoss": ("alpha.models.train", "SharpeRatioLoss"),
    "compute_non_overlapping_portfolio_metrics": (
        "alpha.models.train",
        "compute_non_overlapping_portfolio_metrics",
    ),
    "compute_trailing_capm_targets": ("alpha.models.train", "compute_trailing_capm_targets"),
    "train_two_tower_model": ("alpha.models.train", "train_two_tower_model"),
    "train_two_tower_step": ("alpha.models.train", "train_two_tower_step"),
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(import_module(mod_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(list(globals().keys()) + list(_LAZY_EXPORTS.keys()))
