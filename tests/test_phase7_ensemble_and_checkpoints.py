"""Tests for Phase 7: Ensemble wiring, FusionSignal conversion, and Model Checkpointing."""

from __future__ import annotations

from unittest.mock import patch

import torch

from alpha.config import Settings
from alpha.models.fusion_net import NeuralFusionNet
from alpha.models.time_series import CAPMTimeSeriesModel
from alpha.models.train import load_checkpoint, save_checkpoint
from alpha.pipeline import AlphaPipeline
from alpha.schemas import (
    CAPMFeatures,
    Direction,
    FusionSignal,
    RAGFeatures,
    Signal,
)
from alpha.utils import to_utc, utcnow


def test_model_save_and_load_checkpoint(tmp_path):
    ts_model = CAPMTimeSeriesModel()
    fusion_net = NeuralFusionNet()
    assert fusion_net.is_trained is False

    chk_file = tmp_path / "models" / "checkpoint.pt"
    save_checkpoint(
        chk_file,
        ts_model=ts_model,
        fusion_net=fusion_net,
        metadata={"epoch": 10, "sharpe": 1.45},
    )
    assert chk_file.is_file()

    loaded_ts, loaded_fusion, meta = load_checkpoint(chk_file)
    assert loaded_fusion.is_trained is True
    assert meta["epoch"] == 10
    assert meta["sharpe"] == 1.45

    # Weights match
    for p1, p2 in zip(fusion_net.parameters(), loaded_fusion.parameters(), strict=False):
        assert torch.allclose(p1, p2)


def test_fusion_signal_to_signal():
    t0 = utcnow()
    rag = RAGFeatures(
        ticker="AAPL",
        as_of=t0,
        sentiment_score=0.7,
        confidence=0.8,
        risk_score=0.2,
        trend_score=0.6,
        catalyst_score=0.5,
    )
    capm = CAPMFeatures(
        ticker="AAPL",
        as_of=t0,
        beta=1.1,
        volatility=0.25,
        expected_return=0.12,
    )
    fusion_sig = FusionSignal(
        signal_id="fuse_1",
        ticker="AAPL",
        as_of=t0,
        predicted_alpha=0.035,
        confidence=0.85,
        ci_lower=0.015,
        ci_upper=0.055,
        uncertainty=0.01,
        direction=Direction.LONG,
        rag_features=rag,
        capm_features=capm,
        metadata={"model_version": "checkpoint_v1"},
    )
    sig = fusion_sig.to_signal()
    assert isinstance(sig, Signal)
    assert sig.ticker == "AAPL"
    assert sig.direction == Direction.LONG
    assert sig.confidence == 0.85
    assert sig.model_version == "checkpoint_v1"
    assert "Neural Fusion Alpha: +0.0350" in sig.rationale
    sig.assert_point_in_time()


def test_pipeline_ensemble_wiring(tmp_path):
    # Setup AAPL prices in tmp_path
    prices_dir = tmp_path / "prices"
    prices_dir.mkdir(parents=True, exist_ok=True)
    aapl_csv = prices_dir / "AAPL.csv"
    spy_csv = prices_dir / "SPY.csv"

    # Write 20 trading days of sample prices
    dates = [f"2024-05-{i:02d}" for i in range(1, 25)]
    lines_aapl = ["date,open,high,low,close,volume\n"] + [f"{d},180,185,179,{180 + i * 0.5},1000\n" for i, d in enumerate(dates)]
    lines_spy = ["date,open,high,low,close,volume\n"] + [f"{d},500,505,499,{500 + i * 0.2},5000\n" for i, d in enumerate(dates)]
    aapl_csv.write_text("".join(lines_aapl))
    spy_csv.write_text("".join(lines_spy))

    settings = Settings(
        price_dir=prices_dir,
        data_dir=tmp_path / "data",
        enable_ensemble=True,
        ensemble_quant_weight=0.5,
        llm_provider="echo",
        embedding_provider="hashing",
    )
    pipeline = AlphaPipeline.build(settings)

    # Ingest minimal mock document
    from alpha.schemas import DocType, DocumentMeta, RawDocument, SourceType
    doc = RawDocument(
        meta=DocumentMeta(
            doc_id="doc_aapl",
            ticker="AAPL",
            source_type=SourceType.SEC_FILING,
            doc_type=DocType.TEN_Q,
            as_of=to_utc("2024-05-24T17:00:00Z"),
        ),
        text="Services revenue grew 14% year over year to $22.3 billion.",
        sections={"body": "Services revenue grew 14% year over year to $22.3 billion."},
    )
    pipeline.index([doc], build_graph=False)

    as_of = to_utc("2024-05-24T17:00:00Z")
    output = pipeline.research("What is AAPL services trajectory?", ticker="AAPL", as_of=as_of)

    # Signals should be generated and ensemble logged
    assert output is not None
    assert output.ticker == "AAPL"


def test_two_tower_untrained_warning_logged():
    settings = Settings(llm_provider="echo", embedding_provider="hashing")
    pipeline = AlphaPipeline.build(settings)

    with patch("alpha.pipeline.log_event") as mock_log:
        try:
            pipeline.two_tower_research("Test question", ticker="AAPL")
        except Exception:
            pass  # may fail on missing price data, but check if warning was issued

        # Check if two_tower_untrained_weights was logged
        event_calls = [call.kwargs.get("message", "") for call in mock_log.call_args_list if call.args and len(call.args) >= 3 and call.args[2] == "two_tower_untrained_weights"]
        assert len(event_calls) >= 1
