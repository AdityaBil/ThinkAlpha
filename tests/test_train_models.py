"""Tests for ThinkAlpha model training workflow, point-in-time constraints,

chronological splitting, checkpointing, and pipeline inference.
"""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from alpha.config import Settings
from alpha.models.dataset import FinancialTwoTowerSample
from alpha.models.fusion_net import NeuralFusionNet
from alpha.models.time_series import CAPMTimeSeriesModel
from alpha.models.train import load_checkpoint, save_checkpoint
from alpha.pipeline import AlphaPipeline
from alpha.schemas import DocType, DocumentMeta, FusionSignal, RAGFeatures, RawDocument, SourceType
from alpha.utils import to_utc
from scripts.train_models import (
    RealDataUnavailableError,
    generate_synthetic_demo_dataset,
    load_real_dataset,
    main,
    split_chronologically,
    train_and_evaluate_workflow,
)


def _make_sample(
    as_of: datetime,
    history_days: int = 5,
    target_start_offset: int = 1,
    target_horizon: int = 21,
    ticker: str = "AAPL",
) -> FinancialTwoTowerSample:
    """Helper to generate a structurally valid FinancialTwoTowerSample."""
    as_of_date = as_of.date() if isinstance(as_of, datetime) else as_of
    ts_dates = [as_of_date - timedelta(days=history_days - i) for i in range(history_days)]
    ts_matrix = [[0.01, 0.005, 0.0001, 0.015] for _ in range(history_days)]
    target_start = as_of_date + timedelta(days=target_start_offset)
    target_end = target_start + timedelta(days=target_horizon)

    rag = RAGFeatures(
        ticker=ticker,
        as_of=as_of,
        sentiment_score=0.45,
        sentiment_confidence=0.8,
        risk_score=0.25,
        catalyst_score=0.3,
        trend_score=0.4,
    )

    return FinancialTwoTowerSample(
        ticker=ticker,
        as_of=as_of,
        time_series_dates=ts_dates,
        time_series=ts_matrix,
        rag_features=rag,
        future_return_target=0.035,
        target_start_date=target_start,
        target_end_date=target_end,
    )


def test_dataset_timestamp_and_lookahead_validation():
    """Verify point-in-time assertions catch any temporal leak."""
    t0 = datetime(2024, 6, 1, 16, 0, tzinfo=timezone.utc)

    # 1. Valid sample passes
    valid = _make_sample(as_of=t0, target_start_offset=1)
    valid.assert_point_in_time()

    # 2. Target window starts in the past (before as_of date) -> violation
    bad_target_start = _make_sample(as_of=t0)
    bad_target_start.target_start_date = date(2024, 5, 30)
    with pytest.raises(AssertionError, match="Lookahead bias detected"):
        bad_target_start.assert_point_in_time()

    # 3. Time series history contains future date past as_of -> violation
    bad_history = _make_sample(as_of=t0)
    bad_history.time_series_dates[-1] = date(2024, 6, 5)
    with pytest.raises(AssertionError, match="Lookahead bias in time series"):
        bad_history.assert_point_in_time()

    # 4. Target window overlaps with or precedes time-series latest date -> violation
    overlap_target = _make_sample(as_of=t0)
    overlap_target.time_series_dates[-1] = date(2024, 6, 1)
    overlap_target.target_start_date = date(2024, 6, 1)
    with pytest.raises(AssertionError, match="overlaps with input time series"):
        overlap_target.assert_point_in_time()

    # 5. RAG qualitative features post-date sample as_of -> violation
    future_rag = RAGFeatures(
        ticker="AAPL",
        as_of=datetime(2024, 6, 10, 16, 0, tzinfo=timezone.utc),
        sentiment_score=0.5,
    )
    bad_rag = _make_sample(as_of=t0)
    bad_rag.rag_features = future_rag
    with pytest.raises(AssertionError, match="Lookahead bias in RAG features"):
        bad_rag.assert_point_in_time()


def test_chronological_splitting():
    """Verify chronological split guarantees non-overlapping temporal partitions."""
    samples = []
    base_date = date(2024, 1, 10)
    for i in range(30):
        d = base_date + timedelta(days=i * 2)
        as_of = datetime(d.year, d.month, d.day, 16, 0, tzinfo=timezone.utc)
        samples.append(_make_sample(as_of=as_of, history_days=5, target_start_offset=1, target_horizon=10))

    # Test ratio-based split
    split = split_chronologically(samples, val_ratio=0.2, test_ratio=0.2, purge_embargo=False)
    assert len(split.train_samples) > 0
    assert len(split.val_samples) > 0
    assert len(split.test_samples) > 0

    max_train = max(s.as_of for s in split.train_samples)
    min_val = min(s.as_of for s in split.val_samples)
    max_val = max(s.as_of for s in split.val_samples)
    min_test = min(s.as_of for s in split.test_samples)

    assert max_train < min_val
    assert max_val < min_test

    # Test date-period based split
    split_days = split_chronologically(
        samples, val_period_days=10, test_period_days=10, purge_embargo=False
    )
    assert len(split_days.train_samples) > 0
    assert len(split_days.val_samples) > 0
    assert len(split_days.test_samples) > 0
    assert max(s.as_of for s in split_days.train_samples) < min(s.as_of for s in split_days.val_samples)

    # Empty sample exception
    with pytest.raises(ValueError, match="Cannot split empty"):
        split_chronologically([])


def test_short_training_run(tmp_path: Path):
    """Verify a short joint training run executes, tracks metrics, and produces finite losses."""
    samples = generate_synthetic_demo_dataset(
        tickers=["AAPL", "MSFT"],
        benchmark_ticker="SPY",
        n_days=120,
        seq_len=20,
        horizon_days=10,
        seed=101,
    )
    assert len(samples) >= 30

    chk_path = tmp_path / "models" / "short_test.pt"

    ts_model, fusion_net, metadata = train_and_evaluate_workflow(
        samples=samples,
        checkpoint_path=chk_path,
        data_mode="synthetic_demo",
        epochs=2,
        batch_size=8,
        lr=1e-3,
        val_ratio=0.2,
        test_ratio=0.2,
        seq_len=20,
        in_features=4,
        d_model=32,
        rag_dim=64,
        hidden_dim=32,
        device="cpu",
    )

    assert chk_path.is_file()
    assert chk_path.with_suffix(".json").is_file()

    # Check metrics
    metrics = metadata["metrics"]
    history = metrics["epoch_history"]
    assert len(history) == 2
    for h in history:
        assert "train_loss" in h
        assert "mean_alpha" in h
        assert "mean_beta" in h
        assert "val_loss" in h
        assert "val_sharpe" in h
        assert math.isfinite(h["train_loss"])
        assert math.isfinite(h["val_loss"])

    assert "test" in metrics
    assert "loss" in metrics["test"]
    assert "strategy_sharpe" in metrics["test"]
    assert "hit_rate" in metrics["test"]


def test_checkpoint_save_and_load(tmp_path: Path):
    """Verify saving checkpoint writes valid metadata and load_checkpoint restores state."""
    ts_model = CAPMTimeSeriesModel(in_features=4, d_model=32, seq_len=20)
    fusion_net = NeuralFusionNet(rag_dim=64, dl_dim=32, hidden_dim=32)

    meta = {
        "data_mode": "synthetic_demo",
        "dataset_period": {"start": "2024-01-01", "end": "2024-12-31"},
        "ticker_universe": ["AAPL", "NVDA"],
        "feature_dimensions": {"in_features": 4, "d_model": 32, "rag_dim": 64},
        "hyperparameters": {"epochs": 3, "lr": 0.001},
        "metrics": {"test_loss": 0.42},
    }

    chk_path = tmp_path / "models" / "test_chk.pt"
    save_checkpoint(chk_path, ts_model, fusion_net, metadata=meta)
    assert chk_path.is_file()

    loaded_ts, loaded_fusion, loaded_meta = load_checkpoint(chk_path)
    assert loaded_fusion.is_trained is True
    assert loaded_meta["ticker_universe"] == ["AAPL", "NVDA"]
    assert loaded_meta["metrics"]["test_loss"] == 0.42

    for p1, p2 in zip(fusion_net.parameters(), loaded_fusion.parameters(), strict=False):
        assert torch.allclose(p1, p2)


def test_inference_using_saved_checkpoint(tmp_path: Path):
    """Verify ThinkAlpha pipeline loads the trained checkpoint and runs inference."""
    # 1. Train and save checkpoint
    samples = generate_synthetic_demo_dataset(
        tickers=["AAPL"], benchmark_ticker="SPY", n_days=100, seq_len=20, horizon_days=10
    )
    chk_path = tmp_path / "models" / "checkpoint_for_pipe.pt"
    train_and_evaluate_workflow(
        samples=samples,
        checkpoint_path=chk_path,
        data_mode="synthetic_demo",
        epochs=1,
        batch_size=8,
        seq_len=20,
        in_features=4,
        d_model=64,
        rag_dim=128,
        hidden_dim=128,
    )

    # 2. Setup mock price directory for pipeline AAPL & SPY
    price_dir = tmp_path / "prices"
    price_dir.mkdir(parents=True, exist_ok=True)
    dates = [f"2024-05-{i:02d}" for i in range(1, 26)]
    lines_aapl = ["date,open,high,low,close,volume\n"] + [f"{d},180,185,179,{180 + i * 0.5},1000\n" for i, d in enumerate(dates)]
    lines_spy = ["date,open,high,low,close,volume\n"] + [f"{d},500,505,499,{500 + i * 0.2},5000\n" for i, d in enumerate(dates)]
    (price_dir / "AAPL.csv").write_text("".join(lines_aapl))
    (price_dir / "SPY.csv").write_text("".join(lines_spy))

    # 3. Configure AlphaPipeline with the saved checkpoint
    settings = Settings(
        price_dir=price_dir,
        data_dir=tmp_path / "data",
        enable_ensemble=True,
        model_checkpoint_path=str(chk_path),
        llm_provider="echo",
        embedding_provider="hashing",
    )
    pipeline = AlphaPipeline.build(settings)

    # Ingest document
    as_of = to_utc("2024-05-24T17:00:00Z")
    doc = RawDocument(
        meta=DocumentMeta(
            doc_id="doc_pipe_test",
            ticker="AAPL",
            source_type=SourceType.SEC_FILING,
            doc_type=DocType.TEN_Q,
            as_of=as_of,
        ),
        text="Services segment momentum continues with strong margins.",
        sections={"body": "Services segment momentum continues with strong margins."},
    )
    pipeline.index([doc], build_graph=False)

    # Run Two-Tower inference
    with patch("alpha.pipeline.log_event") as mock_log:
        fusion_sig, rag_feat, capm_feat = pipeline.two_tower_research(
            question="What is the margin trajectory?", ticker="AAPL", as_of=as_of
        )

        assert isinstance(fusion_sig, FusionSignal)
        assert fusion_sig.ticker == "AAPL"
        assert fusion_sig.metadata.get("is_trained") is True
        assert fusion_sig.metadata.get("model_version") == "checkpoint"
        assert math.isfinite(fusion_sig.predicted_alpha)
        assert 0.0 <= fusion_sig.confidence <= 1.0
        fusion_sig.assert_point_in_time()

        # Untrained warning should NOT have been issued
        untrained_calls = [
            call for call in mock_log.call_args_list
            if call.args and len(call.args) >= 3 and call.args[2] == "two_tower_untrained_weights"
        ]
        assert len(untrained_calls) == 0


def test_failure_when_required_real_data_is_missing(tmp_path: Path):
    """Verify that train_models fails clearly when real data is unavailable instead of silently using synthetic."""
    empty_price_dir = tmp_path / "empty_prices"
    empty_price_dir.mkdir(parents=True, exist_ok=True)

    # 1. load_real_dataset raises RealDataUnavailableError
    with pytest.raises(RealDataUnavailableError, match="Benchmark price file missing|Required price files missing"):
        load_real_dataset(
            tickers=["NON_EXISTENT_TICKER"],
            price_dir=empty_price_dir,
            benchmark_ticker="SPY",
        )

    # 2. main() CLI without --synthetic-demo exits with non-zero error code
    exit_code = main([
        "--price-dir", str(empty_price_dir),
        "--tickers", "NON_EXISTENT_TICKER",
        "--checkpoint-path", str(tmp_path / "never_created.pt"),
    ])
    assert exit_code == 1
    assert not (tmp_path / "never_created.pt").exists()
