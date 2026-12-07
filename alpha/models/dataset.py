"""PyTorch Dataset for Two-Tower Architecture with strict Point-In-Time validation.

Invariants strictly enforced:
1. Target return dates strictly post-date the as_of timestamp of all inputs (no lookahead bias).
2. All time-series feature lookback dates are strictly <= as_of date.
3. All qualitative RAG features have timestamps <= as_of.
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Literal

import torch
from torch.utils.data import Dataset, Sampler

from alpha.schemas import RAGFeatures


@dataclass
class FinancialTwoTowerSample:
    """A single aligned sample representing a decision moment (as_of)."""

    ticker: str
    as_of: datetime
    # Historical dates corresponding to rows in time_series
    time_series_dates: list[date]
    # Historical price/return matrix of shape (seq_len, num_features)
    # Features: [asset_return, benchmark_return, risk_free_rate, volatility_proxy]
    time_series: Sequence[Sequence[float]] | torch.Tensor
    # Tower A qualitative feature representation
    rag_features: RAGFeatures | Sequence[float] | torch.Tensor
    # Target excess return over forward holding horizon
    future_return_target: float
    # Horizon boundaries for validation
    target_start_date: date
    target_end_date: date
    market: str = "US"
    asset_currency: str = "USD"
    benchmark_ticker: str = "SPY"
    benchmark_currency: str = "USD"
    fx_conversion: dict[str, Any] = field(default_factory=dict)
    source_doc_ids: list[str] = field(default_factory=list)
    feature_provenance: Literal["real", "synthetic", "fallback", "missing"] = "real"
    point_in_time_validation: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def assert_point_in_time(self, *, require_real_rag: bool = False) -> None:
        """Verify computationally that target return strictly post-dates all inputs."""
        as_of_date = self.as_of.date() if isinstance(self.as_of, datetime) else self.as_of

        # 1. Target window must not pre-date as_of
        if self.target_start_date < as_of_date:
            raise AssertionError(
                f"Lookahead bias detected for {self.ticker}: target_start_date {self.target_start_date} "
                f"pre-dates feature as_of {as_of_date}."
            )

        # 2. Time-series historical window check
        latest_ts_date: date | None = None
        if self.time_series_dates:
            latest_ts_date = max(self.time_series_dates)
            if latest_ts_date > as_of_date:
                raise AssertionError(
                    f"Lookahead bias in time series for {self.ticker}: latest date {latest_ts_date} "
                    f"post-dates feature as_of {as_of_date}."
                )
            if self.target_start_date <= latest_ts_date:
                raise AssertionError(
                    f"Lookahead bias in target window for {self.ticker}: target_start_date {self.target_start_date} "
                    f"overlaps with input time series latest date {latest_ts_date}."
                )

        if self.target_start_date <= as_of_date:
            raise AssertionError(
                f"Lookahead bias detected for {self.ticker}: target_start_date {self.target_start_date} "
                f"must strictly follow feature as_of {as_of_date}."
            )

        # 3. Qualitative RAG features check
        rag_as_of_val: date | None = None
        if isinstance(self.rag_features, RAGFeatures):
            rag_as_of_val = (
                self.rag_features.as_of.date()
                if isinstance(self.rag_features.as_of, datetime)
                else self.rag_features.as_of
            )
            if rag_as_of_val > as_of_date:
                raise AssertionError(
                    f"Lookahead bias in RAG features for {self.ticker}: RAG as_of {rag_as_of_val} "
                    f"post-dates sample as_of {as_of_date}."
                )
            if require_real_rag and self.rag_features.provenance != "real":
                raise AssertionError(
                    f"Non-real RAG feature provenance ({self.rag_features.provenance}) rejected in real mode for {self.ticker}."
                )

        self.point_in_time_validation = {
            "passed": True,
            "as_of_date": as_of_date.isoformat(),
            "latest_ts_date": latest_ts_date.isoformat() if latest_ts_date else None,
            "target_start_date": self.target_start_date.isoformat(),
            "target_end_date": self.target_end_date.isoformat(),
            "rag_as_of": rag_as_of_val.isoformat() if rag_as_of_val else None,
        }


class FinancialTwoTowerDataset(Dataset):
    """PyTorch Dataset yielding (time_series_tensor, rag_feature_tensor, future_return_target)."""

    def __init__(
        self,
        samples: Sequence[FinancialTwoTowerSample],
        rag_dim: int = 128,
        enforce_point_in_time: bool = True,
        require_real_rag: bool = False,
    ) -> None:
        self.rag_dim = rag_dim
        self.samples = list(samples)

        if enforce_point_in_time:
            for s in self.samples:
                s.assert_point_in_time(require_real_rag=require_real_rag)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sample = self.samples[idx]

        # Convert time series to Tensor (seq_len, num_features)
        if isinstance(sample.time_series, torch.Tensor):
            ts_tensor = sample.time_series.clone().detach().to(dtype=torch.float32)
        else:
            ts_tensor = torch.tensor(sample.time_series, dtype=torch.float32)

        # Convert RAG features to Tensor (rag_dim,)
        if isinstance(sample.rag_features, RAGFeatures):
            rag_vec = sample.rag_features.to_vector(target_dim=self.rag_dim)
            rag_tensor = torch.tensor(rag_vec, dtype=torch.float32)
        elif isinstance(sample.rag_features, torch.Tensor):
            rag_tensor = sample.rag_features.clone().detach().to(dtype=torch.float32)
            if rag_tensor.shape[0] < self.rag_dim:
                padding = torch.zeros(self.rag_dim - rag_tensor.shape[0], dtype=torch.float32)
                rag_tensor = torch.cat([rag_tensor, padding], dim=0)
            elif rag_tensor.shape[0] > self.rag_dim:
                rag_tensor = rag_tensor[: self.rag_dim]
        else:
            rag_vec = list(sample.rag_features)
            if len(rag_vec) < self.rag_dim:
                rag_vec = rag_vec + [0.0] * (self.rag_dim - len(rag_vec))
            else:
                rag_vec = rag_vec[: self.rag_dim]
            rag_tensor = torch.tensor(rag_vec, dtype=torch.float32)

        # Convert target return to Tensor (1,)
        target_tensor = torch.tensor([float(sample.future_return_target)], dtype=torch.float32)

        return ts_tensor, rag_tensor, target_tensor


def sample_as_of_date(sample: FinancialTwoTowerSample) -> date:
    """Extract normalized decision date from a FinancialTwoTowerSample."""
    return sample.as_of.date() if isinstance(sample.as_of, datetime) else sample.as_of


def stride_samples_by_date(
    samples: Sequence[FinancialTwoTowerSample],
    sample_stride: int = 1,
) -> list[FinancialTwoTowerSample]:
    """Subsample chronologically across global unique decision dates to cut window overlap."""
    if sample_stride <= 1 or not samples:
        return list(samples)
    unique_dates = sorted({sample_as_of_date(s) for s in samples})
    keep_dates = set(unique_dates[::sample_stride])
    return [s for s in samples if sample_as_of_date(s) in keep_dates]


def compute_market_balanced_weights(
    samples: Sequence[FinancialTwoTowerSample],
    mode: str = "sqrt_inv",
    min_weight: float = 0.25,
    max_weight: float = 4.0,
) -> list[float]:
    """Compute normalized per-sample weights to balance dominant vs smaller markets."""
    if not samples:
        return []
    if mode == "none":
        return [1.0] * len(samples)

    markets = [s.market or str(s.metadata.get("market") or "Unknown") for s in samples]
    counts = Counter(markets)
    if len(counts) <= 1:
        return [1.0] * len(samples)

    raw_by_mkt: dict[str, float] = {}
    for m, cnt in counts.items():
        if mode == "inv":
            raw_by_mkt[m] = 1.0 / max(cnt, 1)
        else:  # sqrt_inv
            raw_by_mkt[m] = 1.0 / math.sqrt(max(cnt, 1))

    raw = [raw_by_mkt[m] for m in markets]
    mean_raw = sum(raw) / len(raw)
    normed = [max(min_weight, min(max_weight, w / mean_raw)) for w in raw]
    mean_normed = sum(normed) / len(normed)
    return [w / mean_normed for w in normed]


def compute_neutralized_targets(
    samples: Sequence[FinancialTwoTowerSample],
    min_market_group_size: int = 5,
    min_date_group_size: int = 4,
) -> list[float]:
    """Demean forward excess returns cross-sectionally per (date, market) or date.

    Markets with fewer than `min_market_group_size` tickers on a given date (e.g.
    single-ticker Singapore/HK) fall back to global date-level centering so their
    benchmark-excess signal is preserved rather than zeroed out.
    """
    if not samples:
        return []

    by_date_mkt: dict[tuple[date, str], list[float]] = defaultdict(list)
    by_date: dict[date, list[float]] = defaultdict(list)
    for s in samples:
        d = sample_as_of_date(s)
        m = s.market or str(s.metadata.get("market") or "Unknown")
        val = float(s.future_return_target)
        by_date_mkt[(d, m)].append(val)
        by_date[d].append(val)

    mkt_means = {
        k: sum(vals) / len(vals)
        for k, vals in by_date_mkt.items()
        if len(vals) >= min_market_group_size
    }
    date_means = {
        d: sum(vals) / len(vals)
        for d, vals in by_date.items()
        if len(vals) >= min_date_group_size
    }

    out: list[float] = []
    for s in samples:
        d = sample_as_of_date(s)
        m = s.market or str(s.metadata.get("market") or "Unknown")
        val = float(s.future_return_target)
        if (d, m) in mkt_means:
            out.append(val - mkt_means[(d, m)])
        elif d in date_means:
            out.append(val - date_means[d])
        else:
            out.append(val)
    return out


class DateBatchSampler(Sampler[list[int]]):
    """Batch sampler grouping multiple tickers sharing the same decision date."""

    def __init__(
        self,
        samples: Sequence[FinancialTwoTowerSample],
        batch_size: int = 32,
        shuffle: bool = True,
        min_cross_section: int = 2,
        seed: int = 42,
    ) -> None:
        self.samples = list(samples)
        self.batch_size = max(2, int(batch_size))
        self.shuffle = shuffle
        self.min_cross_section = max(2, int(min_cross_section))
        self.seed = seed
        self._epoch = 0

        groups: dict[date, list[int]] = defaultdict(list)
        for idx, s in enumerate(self.samples):
            groups[sample_as_of_date(s)].append(idx)
        self._sorted_dates = sorted(groups.keys())
        self._groups = groups

    def _split_group(self, idxs: list[int]) -> list[list[int]]:
        if len(idxs) <= self.batch_size:
            return [idxs]
        chunks = [idxs[i : i + self.batch_size] for i in range(0, len(idxs), self.batch_size)]
        # Avoid 1-sample tail batches so cross-sectional losses stay well-defined
        if len(chunks) >= 2 and len(chunks[-1]) == 1:
            combined = chunks[-2] + chunks[-1]
            mid = len(combined) // 2
            chunks[-2] = combined[:mid]
            chunks[-1] = combined[mid:]
        return chunks

    def _build_batches(self, epoch: int) -> list[list[int]]:
        if not self.samples:
            return []
        rng = random.Random(self.seed + epoch)
        max_group = max((len(v) for v in self._groups.values()), default=0)

        # Single-ticker or sparse-date fallback: pool across dates into mini-batches
        if max_group < self.min_cross_section:
            all_idxs = list(range(len(self.samples)))
            if self.shuffle:
                rng.shuffle(all_idxs)
            return self._split_group(all_idxs)

        regular_dates = [d for d in self._sorted_dates if len(self._groups[d]) >= self.min_cross_section]
        stray_idxs = [
            idx
            for d in self._sorted_dates
            if len(self._groups[d]) < self.min_cross_section
            for idx in self._groups[d]
        ]
        if self.shuffle:
            rng.shuffle(regular_dates)
            rng.shuffle(stray_idxs)

        batches: list[list[int]] = []
        for d in regular_dates:
            idxs = list(self._groups[d])
            if self.shuffle:
                rng.shuffle(idxs)
            batches.extend(self._split_group(idxs))

        if len(stray_idxs) >= 2:
            batches.extend(self._split_group(stray_idxs))
        elif len(stray_idxs) == 1:
            if batches:
                batches[-1].append(stray_idxs[0])
            else:
                batches.append(stray_idxs)

        return batches

    def __iter__(self) -> Iterator[list[int]]:
        batches = self._build_batches(self._epoch)
        self._epoch += 1
        return iter(batches)

    def __len__(self) -> int:
        return len(self._build_batches(self._epoch))
