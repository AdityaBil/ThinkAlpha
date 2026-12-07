"""Tests for Two-Tower schemas, PyTorch Dataset, and Point-In-Time constraints."""

from datetime import date, datetime

import pytest
import torch

from alpha.models.dataset import FinancialTwoTowerDataset, FinancialTwoTowerSample
from alpha.schemas import CAPMFeatures, Direction, FusionSignal, RAGFeatures
from alpha.utils import to_utc

PAST = to_utc(datetime(2024, 1, 15, 10, 0))
CUTOFF = to_utc(datetime(2024, 6, 1, 16, 0))
FUTURE = to_utc(datetime(2024, 9, 15, 10, 0))


def test_rag_features_serialization_and_vector():
    rag = RAGFeatures(
        ticker="AAPL",
        as_of=CUTOFF,
        sentiment_score=0.45,
        sentiment_confidence=0.85,
        risk_score=0.20,
        catalyst_score=0.60,
        trend_score=0.35,
        feature_vector=[0.1] * 64,
        evidence_ids=["c1", "c2"],
    )
    assert rag.ticker == "AAPL"
    assert rag.as_of == CUTOFF
    assert len(rag.to_vector(target_dim=128)) == 128
    assert rag.to_vector(target_dim=64) == [0.1] * 64

    # Default fallback packing
    rag_empty = RAGFeatures(
        ticker="AAPL",
        as_of=CUTOFF,
        sentiment_score=0.5,
        sentiment_confidence=0.9,
    )
    vec = rag_empty.to_vector(target_dim=5)
    assert vec[0] == 0.5
    assert vec[1] == 0.9


def test_capm_features_serialization_and_vector():
    rf = 0.045
    rm = 0.10
    beta = 1.25
    expected_return = rf + beta * (rm - rf)

    capm = CAPMFeatures(
        ticker="MSFT",
        as_of=CUTOFF,
        beta=beta,
        expected_return=expected_return,
        market_return=rm,
        risk_free_rate=rf,
        volatility=0.18,
        feature_vector=[0.05] * 32,
    )
    assert capm.beta == 1.25
    assert pytest.approx(capm.expected_return, 1e-5) == 0.11375
    assert len(capm.to_vector(target_dim=64)) == 64


def test_fusion_signal_point_in_time_enforcement():
    valid_rag = RAGFeatures(ticker="NVDA", as_of=PAST, sentiment_score=0.5)
    valid_capm = CAPMFeatures(
        ticker="NVDA", as_of=PAST, beta=1.4, expected_return=0.12
    )

    # Valid: nested components have as_of <= signal as_of
    signal = FusionSignal(
        signal_id="sig_1",
        ticker="NVDA",
        as_of=CUTOFF,
        predicted_alpha=0.035,
        confidence=0.72,
        ci_lower=0.015,
        ci_upper=0.055,
        uncertainty=0.010,
        direction=Direction.LONG,
        rag_features=valid_rag,
        capm_features=valid_capm,
    )
    signal.assert_point_in_time()

    # Lookahead leak in RAG component
    future_rag = RAGFeatures(ticker="NVDA", as_of=FUTURE, sentiment_score=0.8)
    leak_rag_signal = FusionSignal(
        signal_id="sig_leak_1",
        ticker="NVDA",
        as_of=CUTOFF,
        predicted_alpha=0.05,
        ci_lower=0.02,
        ci_upper=0.08,
        rag_features=future_rag,
    )
    with pytest.raises(ValueError, match="look-ahead"):
        leak_rag_signal.assert_point_in_time()

    # Lookahead leak in CAPM component
    future_capm = CAPMFeatures(
        ticker="NVDA", as_of=FUTURE, beta=1.2, expected_return=0.10
    )
    leak_capm_signal = FusionSignal(
        signal_id="sig_leak_2",
        ticker="NVDA",
        as_of=CUTOFF,
        predicted_alpha=0.05,
        ci_lower=0.02,
        ci_upper=0.08,
        capm_features=future_capm,
    )
    with pytest.raises(ValueError, match="look-ahead"):
        leak_capm_signal.assert_point_in_time()


def test_dataset_point_in_time_success():
    # 5 days of history prior to CUTOFF (CUTOFF is 2024-06-01)
    history_dates = [
        date(2024, 5, 27),
        date(2024, 5, 28),
        date(2024, 5, 29),
        date(2024, 5, 30),
        date(2024, 5, 31),
    ]
    ts_matrix = [[0.01, 0.005, 0.0001, 0.02] for _ in range(5)]
    rag = RAGFeatures(ticker="AAPL", as_of=CUTOFF, sentiment_score=0.4)

    # Forward horizon starts Monday 2024-06-03 (> CUTOFF date 2024-06-01)
    target_start = date(2024, 6, 3)
    target_end = date(2024, 6, 24)

    sample = FinancialTwoTowerSample(
        ticker="AAPL",
        as_of=CUTOFF,
        time_series_dates=history_dates,
        time_series=ts_matrix,
        rag_features=rag,
        future_return_target=0.042,
        target_start_date=target_start,
        target_end_date=target_end,
    )

    dataset = FinancialTwoTowerDataset([sample], rag_dim=64)
    assert len(dataset) == 1

    ts_tensor, rag_tensor, target_tensor = dataset[0]
    assert isinstance(ts_tensor, torch.Tensor)
    assert ts_tensor.shape == (5, 4)
    assert ts_tensor.dtype == torch.float32

    assert isinstance(rag_tensor, torch.Tensor)
    assert rag_tensor.shape == (64,)
    assert rag_tensor.dtype == torch.float32

    assert isinstance(target_tensor, torch.Tensor)
    assert target_tensor.shape == (1,)
    assert pytest.approx(target_tensor.item(), 1e-4) == 0.042


def test_dataset_rejects_target_lookahead():
    # Target starts before as_of -> violation
    sample = FinancialTwoTowerSample(
        ticker="AAPL",
        as_of=CUTOFF,
        time_series_dates=[date(2024, 5, 20), date(2024, 5, 21)],
        time_series=[[0.01], [0.02]],
        rag_features=[0.1] * 10,
        future_return_target=0.03,
        target_start_date=date(2024, 5, 31),  # BEFORE cutoff 2024-06-01!
        target_end_date=date(2024, 6, 15),
    )
    with pytest.raises(AssertionError, match="Lookahead bias"):
        FinancialTwoTowerDataset([sample])


def test_dataset_rejects_time_series_leak():
    # Time series contains a future date beyond as_of -> violation
    sample = FinancialTwoTowerSample(
        ticker="AAPL",
        as_of=CUTOFF,
        time_series_dates=[date(2024, 5, 30), date(2024, 6, 2)],  # 2024-06-02 is after CUTOFF!
        time_series=[[0.01], [0.02]],
        rag_features=[0.1] * 10,
        future_return_target=0.03,
        target_start_date=date(2024, 6, 3),
        target_end_date=date(2024, 6, 15),
    )
    with pytest.raises(AssertionError, match="Lookahead bias in time series"):
        FinancialTwoTowerDataset([sample])


def test_dataset_rejects_rag_leak():
    # RAG feature was generated in the future relative to sample as_of -> violation
    sample = FinancialTwoTowerSample(
        ticker="AAPL",
        as_of=CUTOFF,
        time_series_dates=[date(2024, 5, 30), date(2024, 5, 31)],
        time_series=[[0.01], [0.02]],
        rag_features=RAGFeatures(ticker="AAPL", as_of=FUTURE, sentiment_score=0.9),
        future_return_target=0.03,
        target_start_date=date(2024, 6, 3),
        target_end_date=date(2024, 6, 15),
    )
    with pytest.raises(AssertionError, match="Lookahead bias in RAG features"):
        FinancialTwoTowerDataset([sample])


def test_agent_extract_rag_features_demotion():
    from alpha.agent.orchestrator import AgentState
    from alpha.analysis.alpha_gen import AlphaGenerator
    from alpha.schemas import Evidence, FinancialAnalysis, Finding, ReasoningTrail

    ev = Evidence(chunk_id="chk_1", doc_id="doc_1", quote="services gross margin expanded 120 bps", as_of=PAST)
    finding_trend = Finding(
        category="trend", statement="margin expansion", polarity="positive", magnitude=0.7, evidence=[ev]
    )
    finding_risk = Finding(
        category="risk", statement="regulatory pressure in EU", polarity="negative", magnitude=0.4, evidence=[ev]
    )

    analysis = FinancialAnalysis(
        ticker="AAPL",
        as_of=CUTOFF,
        findings=[finding_trend, finding_risk],
        management_tone=0.25,
    )
    trail = ReasoningTrail(question="Analyze AAPL", as_of=CUTOFF)
    state = AgentState(question="Analyze AAPL", ticker="AAPL", as_of=CUTOFF, trail=trail)
    gen = AlphaGenerator()

    # Extract qualitative RAGFeatures
    rag = gen.extract_rag_features(analysis, state, finbert_sentiment=0.60, finbert_confidence=0.85)

    assert isinstance(rag, RAGFeatures)
    assert rag.ticker == "AAPL"
    assert rag.as_of == CUTOFF
    assert rag.sentiment_score == 0.60
    assert rag.sentiment_confidence == 0.85
    assert rag.risk_score == 0.4
    assert rag.trend_score == 0.7
    assert "chk_1" in rag.evidence_ids
    assert len(rag.feature_vector) == 7


def test_time_series_capm_model():
    from alpha.models.time_series import CAPMTimeSeriesModel

    model = CAPMTimeSeriesModel(in_features=4, d_model=32, seq_len=20)
    x = torch.randn(4, 20, 4)

    # Forward pass
    exp_return, beta, vol, latent = model(x, market_expected_return=0.10, risk_free_rate=0.04)

    assert exp_return.shape == (4, 1)
    assert beta.shape == (4, 1)
    assert vol.shape == (4, 1)
    assert latent.shape == (4, 32)
    assert torch.all(vol >= 0.0)

    # Expected CAPM formula check: E(R) = R_f + beta * (R_m - R_f)
    expected_calc = 0.04 + beta * (0.10 - 0.04)
    assert torch.allclose(exp_return, expected_calc, atol=1e-5)

    # predict_capm_features helper
    capm_feat = model.predict_capm_features(
        x[0], ticker="TSLA", as_of=CUTOFF, market_expected_return=0.09, risk_free_rate=0.045
    )
    assert isinstance(capm_feat, CAPMFeatures)
    assert capm_feat.ticker == "TSLA"
    assert capm_feat.as_of == CUTOFF
    assert len(capm_feat.feature_vector) == 32


def test_neural_fusion_network():
    from alpha.analysis.ensemble import fuse_two_towers
    from alpha.models.fusion_net import NeuralFusionNet

    fusion_net = NeuralFusionNet(rag_dim=16, dl_dim=32, hidden_dim=32)

    x_rag = torch.randn(4, 16)
    x_dl = torch.randn(4, 32)

    pred_alpha, uncertainty, confidence = fusion_net(x_rag, x_dl)

    assert pred_alpha.shape == (4, 1)
    assert uncertainty.shape == (4, 1)
    assert confidence.shape == (4, 1)
    assert torch.all(uncertainty > 0)
    assert torch.all((confidence >= 0) & (confidence <= 1))

    # fuse() helper generating typed FusionSignal
    rag = RAGFeatures(ticker="GOOGL", as_of=PAST, feature_vector=[0.1] * 16)
    capm = CAPMFeatures(
        ticker="GOOGL", as_of=CUTOFF, beta=1.1, expected_return=0.09, feature_vector=[0.2] * 32
    )

    fusion_sig = fuse_two_towers(rag, capm, fusion_net=fusion_net)
    assert isinstance(fusion_sig, FusionSignal)
    assert fusion_sig.ticker == "GOOGL"
    assert fusion_sig.as_of == CUTOFF
    assert fusion_sig.ci_lower < fusion_sig.ci_upper
    assert fusion_sig.uncertainty > 0
    # Must enforce point in time
    fusion_sig.assert_point_in_time()


def test_sharpe_ratio_loss_differentiable():
    from alpha.models.train import SharpeRatioLoss

    loss_fn = SharpeRatioLoss(objective="portfolio_return")

    pred_alpha = torch.tensor([[0.05], [0.03], [-0.04], [0.02]], requires_grad=True)
    future_returns = torch.tensor([[0.06], [0.04], [-0.05], [0.01]])

    loss = loss_fn(pred_alpha, future_returns)
    assert loss.dim() == 0  # scalar
    assert loss.item() < 0  # Sharpe is positive, so -Sharpe is negative

    loss.backward()
    assert pred_alpha.grad is not None
    assert torch.any(pred_alpha.grad != 0.0)


def test_sharpe_ratio_loss_single_observation_is_finite():
    from alpha.models.train import SharpeRatioLoss

    pred_alpha = torch.tensor([[0.05]], requires_grad=True)
    future_return = torch.tensor([[0.03]])

    loss = SharpeRatioLoss()(pred_alpha, future_return)

    assert torch.isfinite(loss)
    loss.backward()
    assert pred_alpha.grad is not None


def test_two_tower_training_pipeline():
    from alpha.models.fusion_net import NeuralFusionNet
    from alpha.models.time_series import CAPMTimeSeriesModel
    from alpha.models.train import train_two_tower_model

    ts_model = CAPMTimeSeriesModel(in_features=4, d_model=16, seq_len=10)
    fusion_net = NeuralFusionNet(rag_dim=8, dl_dim=16, hidden_dim=16)

    # Construct synthetic dataset with valid timestamps
    samples = []
    for i in range(10):
        as_of = to_utc(datetime(2024, 3, i + 1, 16, 0))
        history_dates = [date(2024, 2, d + 1) for d in range(10)]
        s = FinancialTwoTowerSample(
            ticker=f"TICK_{i}",
            as_of=as_of,
            time_series_dates=history_dates,
            time_series=[[0.01, 0.005, 0.0001, 0.02] for _ in range(10)],
            rag_features=[0.05] * 8,
            future_return_target=0.02 * (1 if i % 2 == 0 else -1),
            target_start_date=date(2024, 3, 15),
            target_end_date=date(2024, 4, 5),
        )
        samples.append(s)

    dataset = FinancialTwoTowerDataset(samples, rag_dim=8)
    history = train_two_tower_model(
        ts_model, fusion_net, dataset, epochs=2, batch_size=4, lr=1e-3
    )

    assert len(history) == 2
    assert "loss" in history[0]
    assert "mean_alpha" in history[0]
