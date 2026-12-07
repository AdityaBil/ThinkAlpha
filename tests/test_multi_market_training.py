"""Tests for multi-market universe, FX conversion, international ingestion, RAG features, and training."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from alpha.analysis.alpha_gen import AlphaGenerator
from alpha.config import Settings
from alpha.ingestion.international import (
    LocalDocumentImporter,
    PublicDisclosureNewsAdapter,
    fetch_documents_for_asset,
)
from alpha.ingestion.sec import SECFilingParser
from alpha.models.dataset import (
    DateBatchSampler,
    FinancialTwoTowerDataset,
    FinancialTwoTowerSample,
    compute_market_balanced_weights,
    compute_neutralized_targets,
    sample_as_of_date,
    stride_samples_by_date,
)
from alpha.models.fusion_net import NeuralFusionNet
from alpha.models.time_series import CAPMTimeSeriesModel
from alpha.models.train import (
    CompositeAlphaLoss,
    compute_non_overlapping_portfolio_metrics,
    evaluate_two_tower_model,
    load_checkpoint,
    train_two_tower_model,
    train_two_tower_step,
)
from alpha.pipeline import AlphaPipeline
from alpha.schemas import (
    Chunk,
    ChunkMeta,
    DocType,
    FusionSignal,
    RAGFeatures,
    ScoredChunk,
    SourceType,
)
from alpha.utils import to_utc
from alpha.validation.prices import (
    convert_series_to_base_currency,
    download_universe_prices,
    resolve_symbol_csv,
)
from alpha.validation.universe import UniverseAsset, UniverseManifest, load_universe
from scripts.build_rag_features import build_rag_features_for_universe
from scripts.train_models import (
    RealDataUnavailableError,
    build_samples_from_price_series,
    load_real_universe_dataset,
    split_chronologically,
    train_and_evaluate_workflow,
)
from scripts.validate_universe import validate_universe_manifest


def _write_csv(path: Path, rows: list[tuple[date, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["date,adj_close\n"] + [f"{d.isoformat()},{px}\n" for d, px in rows]
    path.write_text("".join(lines), encoding="utf-8")


def _trading_days(start: date, count: int) -> list[date]:
    out: list[date] = []
    cur = start
    while len(out) < count:
        if cur.weekday() < 5:
            out.append(cur)
        cur += timedelta(days=1)
    return out


def test_universe_manifest_deduplication_and_mappings():
    manifest = load_universe(Path("data/universe.json"))
    assert len(manifest.assets) == 117
    assert len({a.ticker for a in manifest.assets}) == 117
    assert manifest.by_ticker("M&M.NS") is not None
    assert manifest.by_ticker("M&M.NS").fallback_symbol == "M&M.BO"
    assert manifest.benchmark_for("RELIANCE.NS") == "^NSEI"
    assert manifest.benchmark_for("AAPL") == "SPY"
    assert manifest.benchmark_for("MC.PA") == "^STOXX50E"
    assert manifest.benchmark_for("AZN.L") == "^FTSE"
    assert manifest.benchmark_for("7203.T") == "^N225"
    assert manifest.benchmark_for("RY.TO") == "^GSPTSE"
    assert manifest.benchmark_for("CBA.AX") == "^AXJO"
    assert manifest.benchmark_for("D05.SI") == "EFA"
    assert manifest.benchmark_for("1299.HK") == "EFA"

    cur_map = manifest.currency_mapping()
    assert cur_map["M&M.NS"] == "INR"
    assert cur_map["AZN.L"] == "GBP"
    assert cur_map["NOVO-B.CO"] == "DKK"
    assert manifest.fx_pair_for_currency("EUR") == "EURUSD=X"
    assert manifest.fx_pair_for_currency("JPY") == "JPYUSD=X"

    # Reject duplicate tickers
    dup = manifest.model_copy(update={"assets": [manifest.assets[0], manifest.assets[0]]})
    with pytest.raises(ValueError, match="Duplicate tickers"):
        UniverseManifest.model_validate(dup.model_dump())


def test_ticker_validation_and_fallback_handling(tmp_path: Path):
    mini = UniverseManifest(
        snapshot_date="2026-12-06",
        benchmarks={"nifty_50": "^NSEI"},
        benchmark_currencies={"^NSEI": "INR"},
        fx_pairs=["EURUSD=X"],
        fx_pair_map={"INR": None, "EUR": "EURUSD=X"},
        assets=[
            UniverseAsset(
                ticker="M&M.NS",
                name="Mahindra & Mahindra",
                exchange="NSE",
                country="India",
                market="India",
                currency="INR",
                primary_symbol="M&M.NS",
                fallback_symbol="M&M.BO",
                benchmark="^NSEI",
                source_index="nifty_50",
                universe_snapshot_date="2026-12-06",
            ),
            UniverseAsset(
                ticker="BAD.XX",
                name="Missing Corp",
                exchange="X",
                country="Nowhere",
                market="Europe",
                currency="EUR",
                primary_symbol="BAD.XX",
                fallback_symbol=None,
                benchmark="^NSEI",
                source_index="test",
                universe_snapshot_date="2026-12-06",
            ),
        ],
    )
    upath = tmp_path / "universe.json"
    upath.write_text(mini.model_dump_json(), encoding="utf-8")

    def fake_probe(sym: str, period: str = "1mo"):
        if sym == "M&M.NS":
            return {"symbol": sym, "available": False, "rows": 0, "quote_currency": None, "error": "404"}
        if sym == "M&M.BO":
            return {"symbol": sym, "available": True, "rows": 20, "quote_currency": "INR", "error": None}
        if sym in ("^NSEI", "EURUSD=X"):
            return {"symbol": sym, "available": True, "rows": 20, "quote_currency": "INR", "error": None}
        return {"symbol": sym, "available": False, "rows": 0, "quote_currency": None, "error": "404"}

    with patch("scripts.validate_universe._probe_symbol", side_effect=fake_probe):
        report = validate_universe_manifest(upath, out_path=tmp_path / "val.json")

    assert report["counts"]["valid_assets"] == 1
    assert report["counts"]["invalid_assets"] == 1
    assert report["by_market"]["India"]["fallback"] == 1
    assert report["invalid_assets"][0]["ticker"] == "BAD.XX"


def test_download_universe_fallback_csv_resolution(tmp_path: Path):
    import pandas as pd

    mini = UniverseManifest(
        snapshot_date="2026-12-06",
        benchmarks={"nifty_50": "^NSEI"},
        benchmark_currencies={"^NSEI": "INR"},
        fx_pairs=[],
        fx_pair_map={"INR": None},
        assets=[
            UniverseAsset(
                ticker="TEST.NS",
                name="Test India",
                exchange="NSE",
                country="India",
                market="India",
                currency="INR",
                primary_symbol="TEST.NS",
                fallback_symbol="TEST.BO",
                benchmark="^NSEI",
                source_index="nifty_50",
                universe_snapshot_date="2026-12-06",
            )
        ],
    )

    dates = pd.date_range("2024-01-01", periods=70, freq="B")
    good_df = pd.DataFrame({"Close": [100.0 + i for i in range(70)]}, index=dates)
    empty_df = pd.DataFrame()

    class FakeTicker:
        def __init__(self, sym: str):
            self.sym = sym
            self.fast_info = type("FI", (), {"currency": "INR"})()

        def history(self, **_kwargs):
            if self.sym in ("TEST.BO", "^NSEI"):
                return good_df
            return empty_df

    with (
        patch("yfinance.download", return_value=pd.DataFrame()),
        patch("yfinance.Ticker", side_effect=FakeTicker),
    ):
        report = download_universe_prices(mini, out_dir=tmp_path / "prices", min_bars=60)

    assert report["counts"]["fallback_used"] == 1
    assert report["counts"]["available_assets"] == 1
    resolved = resolve_symbol_csv(tmp_path / "prices", "TEST.NS")
    assert resolved.name == "TEST.BO.csv"
    assert resolved.is_file()


def test_fx_conversion_is_point_in_time():
    asset = [(date(2024, 1, 2), 100.0), (date(2024, 1, 5), 110.0), (date(2024, 1, 10), 120.0)]
    # FX only quoted on Jan 1 (1.10) and Jan 8 (1.20). Jan 5 MUST use Jan 1 (1.10), not future Jan 8!
    fx = [(date(2024, 1, 1), 1.10), (date(2024, 1, 8), 1.20)]

    converted, stats = convert_series_to_base_currency(asset, fx)
    assert stats["aligned_bars"] == 3
    assert converted[0] == (date(2024, 1, 2), pytest.approx(110.0))
    assert converted[1] == (date(2024, 1, 5), pytest.approx(121.0))
    assert converted[2] == (date(2024, 1, 10), pytest.approx(144.0))


def test_rag_feature_builder_refuses_future_documents_and_missing_fails(tmp_path: Path):
    as_of = datetime(2024, 6, 1, 16, 0, tzinfo=timezone.utc)
    future_chunk = Chunk(
        meta=ChunkMeta(
            chunk_id="c_future",
            doc_id="d_future",
            ticker="MC.PA",
            source_type=SourceType.NEWS,
            doc_type=DocType.NEWS_ARTICLE,
            as_of=datetime(2024, 6, 5, 16, 0, tzinfo=timezone.utc),
        ),
        text="Future leaked filing",
    )
    with pytest.raises(ValueError, match="Look-ahead violation"):
        AlphaGenerator.build_features_from_retrieved_chunks(
            ticker="MC.PA",
            as_of=as_of,
            scored_chunks=[ScoredChunk(chunk=future_chunk, score=0.9)],
            finbert_scores={"c_future": {"positive": 0.8, "negative": 0.1, "neutral": 0.1}},
        )

    # build_samples_from_price_series with require_real_rag=True skips missing/non-real dates
    days = _trading_days(date(2024, 1, 2), 80)
    px = [(d, 100.0 + i * 0.2) for i, d in enumerate(days)]
    diag = {"skipped_missing_rag": 0, "rejected_non_real": 0}
    samples = build_samples_from_price_series(
        ticker="MC.PA",
        asset_series=px,
        benchmark_series=px,
        rag_features_by_date={},
        seq_len=20,
        require_real_rag=True,
        diagnostics=diag,
    )
    assert samples == []
    assert diag["skipped_missing_rag"] > 0


def test_missing_benchmark_and_missing_rag_raise_in_real_universe_mode(tmp_path: Path):
    mini = UniverseManifest(
        snapshot_date="2026-12-06",
        benchmarks={"euro_stoxx_50": "^STOXX50E"},
        benchmark_currencies={"^STOXX50E": "EUR"},
        fx_pairs=["EURUSD=X"],
        fx_pair_map={"EUR": "EURUSD=X"},
        assets=[
            UniverseAsset(
                ticker="MC.PA",
                name="LVMH",
                exchange="Euronext Paris",
                country="France",
                market="Europe",
                currency="EUR",
                primary_symbol="MC.PA",
                benchmark="^STOXX50E",
                source_index="intl",
                universe_snapshot_date="2026-12-06",
            )
        ],
    )
    upath = tmp_path / "universe.json"
    upath.write_text(mini.model_dump_json(), encoding="utf-8")
    pdir = tmp_path / "prices"
    days = _trading_days(date(2024, 1, 2), 90)
    _write_csv(pdir / "MC.PA.csv", [(d, 700.0 + i) for i, d in enumerate(days)])
    _write_csv(pdir / "EURUSD=X.csv", [(d, 1.08) for d in days])

    rag_path = tmp_path / "rag.jsonl"
    rag_lines = [
        RAGFeatures(
            ticker="MC.PA",
            as_of=datetime(d.year, d.month, d.day, 16, 0, tzinfo=timezone.utc),
            sentiment_score=0.2,
            evidence_ids=["chk_1"],
            provenance="real",
        ).model_dump_json()
        for d in days[20:]
    ]
    rag_path.write_text("\n".join(rag_lines), encoding="utf-8")

    # Missing benchmark ^STOXX50E must trigger error under strict_universe
    with pytest.raises(RealDataUnavailableError, match="missing_benchmarks|Insufficient"):
        load_real_universe_dataset(
            manifest=mini,
            universe_path=upath,
            price_dir=pdir,
            rag_data_path=rag_path,
            seq_len=20,
            strict_universe=True,
        )


def test_chronological_split_and_embargo_purging():
    samples = []
    start = date(2024, 1, 2)
    for i in range(40):
        d = start + timedelta(days=i * 2)
        as_of = datetime(d.year, d.month, d.day, 16, 0, tzinfo=timezone.utc)
        ts_dates = [d - timedelta(days=k) for k in range(5, 0, -1)]
        samples.append(
            FinancialTwoTowerSample(
                ticker="AAPL" if i % 2 == 0 else "RELIANCE.NS",
                as_of=as_of,
                time_series_dates=ts_dates,
                time_series=[[0.01, 0.005, 0.0001, 0.01]] * 5,
                rag_features=RAGFeatures(
                    ticker="AAPL" if i % 2 == 0 else "RELIANCE.NS",
                    as_of=as_of,
                    evidence_ids=["c1"],
                    provenance="real",
                ),
                future_return_target=0.02,
                target_start_date=d + timedelta(days=1),
                target_end_date=d + timedelta(days=12),
            )
        )

    split = split_chronologically(samples, val_ratio=0.2, test_ratio=0.2, purge_embargo=True)
    assert split.purged_count > 0
    min_val_d = min(s.as_of.date() for s in split.val_samples)
    min_test_d = min(s.as_of.date() for s in split.test_samples)
    assert all(s.target_end_date < min_val_d for s in split.train_samples)
    assert all(s.target_end_date < min_test_d for s in split.val_samples)


def test_multi_market_dataset_training_checkpoint_and_inference(tmp_path: Path):
    mini = UniverseManifest(
        snapshot_date="2026-12-06",
        benchmarks={"nifty_50": "^NSEI", "euro_stoxx_50": "^STOXX50E", "us": "SPY"},
        benchmark_currencies={"^NSEI": "INR", "^STOXX50E": "EUR", "SPY": "USD"},
        fx_pairs=["EURUSD=X"],
        fx_pair_map={"INR": None, "EUR": "EURUSD=X", "USD": None},
        assets=[
            UniverseAsset(
                ticker="M&M.NS",
                name="Mahindra & Mahindra",
                exchange="NSE",
                country="India",
                market="India",
                currency="INR",
                primary_symbol="M&M.NS",
                fallback_symbol="M&M.BO",
                benchmark="^NSEI",
                source_index="nifty_50",
                universe_snapshot_date="2026-12-06",
            ),
            UniverseAsset(
                ticker="MC.PA",
                name="LVMH",
                exchange="Euronext Paris",
                country="France",
                market="Europe",
                currency="EUR",
                primary_symbol="MC.PA",
                benchmark="^STOXX50E",
                source_index="intl",
                universe_snapshot_date="2026-12-06",
            ),
        ],
    )
    upath = tmp_path / "universe.json"
    upath.write_text(mini.model_dump_json(), encoding="utf-8")

    pdir = tmp_path / "prices"
    days = _trading_days(date(2024, 1, 2), 95)
    _write_csv(pdir / "M&M.NS.csv", [(d, 1500.0 + i * 3.0) for i, d in enumerate(days)])
    _write_csv(pdir / "^NSEI.csv", [(d, 22000.0 + i * 20.0) for i, d in enumerate(days)])
    _write_csv(pdir / "MC.PA.csv", [(d, 700.0 + i * 1.5) for i, d in enumerate(days)])
    _write_csv(pdir / "^STOXX50E.csv", [(d, 4800.0 + i * 5.0) for i, d in enumerate(days)])
    _write_csv(pdir / "EURUSD=X.csv", [(d, 1.08 + (i % 5) * 0.002) for i, d in enumerate(days)])

    # Build authentic local docs via LocalDocumentImporter + build_rag_features_for_universe with local mocks
    docs_dir = tmp_path / "documents"
    for tkr in ("M&M.NS", "MC.PA"):
        tdir = docs_dir / tkr
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "doc1.json").write_text(
            json.dumps({
                "as_of": "2024-01-15T10:00:00Z",
                "title": f"{tkr} Q3 growth",
                "text": "Revenue and operating margin expanded strongly across core segments.",
                "source": "local_test",
            }),
            encoding="utf-8",
        )

    importer = LocalDocumentImporter(docs_dir)
    docs_by_ticker = {a.ticker: importer.load_for_asset(a) for a in mini.assets}

    class FakeEmbedder:
        dim = 128
        model_name = "mock-minilm"

        def embed(self, texts: list[str], *, is_query: bool = False):
            return [[0.05] * 128 for _ in texts]

    class FakeFinBERT:
        model_name = "ProsusAI/finbert"

        def score_texts(self, texts: list[str], **_kwargs):
            return [{"positive": 0.7, "negative": 0.1, "neutral": 0.2} for _ in texts]

    rag_path = tmp_path / "rag_features.jsonl"
    build_rag_features_for_universe(
        mini,
        docs_by_ticker=docs_by_ticker,
        price_dir=pdir,
        out_path=rag_path,
        embedder=FakeEmbedder(),
        finbert=FakeFinBERT(),
        seq_len=20,
    )

    samples, ds_info = load_real_universe_dataset(
        manifest=mini,
        universe_path=upath,
        price_dir=pdir,
        rag_data_path=rag_path,
        seq_len=20,
        horizon_days=10,
        strict_universe=True,
    )
    assert len(samples) > 40
    assert ds_info["provenance_counts"]["synthetic"] == 0
    assert ds_info["coverage"]["tickers_trained"] == 2
    mm_sample = next(s for s in samples if s.ticker == "M&M.NS")
    mc_sample = next(s for s in samples if s.ticker == "MC.PA")
    assert mm_sample.benchmark_ticker == "^NSEI"
    assert mm_sample.fx_conversion["method"] == "matched_local_currency"
    assert mc_sample.benchmark_ticker == "^STOXX50E"
    assert mc_sample.fx_conversion["method"] == "point_in_time_fx_to_usd"

    chk_path = tmp_path / "models" / "two_tower_real.pt"
    ts_m, fn_m, meta = train_and_evaluate_workflow(
        samples=samples,
        checkpoint_path=chk_path,
        data_mode="real",
        epochs=2,
        batch_size=8,
        seq_len=20,
        horizon_days=10,
        extra_metadata=ds_info,
    )
    assert chk_path.is_file()
    assert chk_path.with_suffix(".json").is_file()
    assert "per_market" in meta["metrics"]["test"]
    assert "India" in meta["metrics"]["test"]["per_market"]
    assert "Europe" in meta["metrics"]["test"]["per_market"]
    assert "per_ticker" in meta["metrics"]["test"]
    assert "M&M.NS" in meta["metrics"]["test"]["per_ticker"]

    # Save/load verification and multi-market pipeline inference using checkpoint
    loaded_ts, loaded_fn, loaded_meta = load_checkpoint(chk_path)
    assert loaded_meta["universe_manifest_sha256"] == ds_info["universe_manifest_sha256"]
    ds_eval = evaluate_two_tower_model(
        loaded_ts, loaded_fn, FinancialTwoTowerDataset(samples[:10]), detailed=True
    )
    assert ds_eval["sample_count"] == 10

    settings = Settings(
        price_dir=pdir,
        data_dir=tmp_path,
        universe_path=upath,
        model_checkpoint_path=str(chk_path),
        llm_provider="echo",
        embedding_provider="hashing",
    )
    pipe = AlphaPipeline.build(settings)
    pipe.index(docs_by_ticker["MC.PA"], build_graph=False)
    sig, _rag, capm = pipe.two_tower_research(
        "Assess LVMH margin outlook", ticker="MC.PA", as_of=to_utc(datetime(2024, 5, 1, 16, 0))
    )
    assert isinstance(sig, FusionSignal)
    assert capm.metadata["benchmark_ticker"] == "^STOXX50E"
    assert sig.metadata["is_trained"] is True
    sig.assert_point_in_time()
    assert isinstance(torch.tensor([1.0]), torch.Tensor)


def test_tower_b_beta_and_volatility_supervision_non_collapsed():
    import random

    torch.manual_seed(7)
    rng = random.Random(7)
    days = _trading_days(date(2024, 1, 2), 90)
    samples: list[FinancialTwoTowerSample] = []

    asset_specs = [
        ("LOWBETA", 0.4, 0.004),
        ("MIDBETA", 1.0, 0.012),
        ("HIGHBETA", 1.8, 0.025),
    ]
    # Build deterministic daily returns per decision date
    bench_rets = [rng.gauss(0.0003, 0.012) for _ in range(len(days))]
    asset_rets_map: dict[str, list[float]] = {}
    for tkr, true_beta, idio_sd in asset_specs:
        asset_rets_map[tkr] = [
            true_beta * rm + rng.gauss(0.0, idio_sd) for rm in bench_rets
        ]

    seq_len = 25
    for idx in range(seq_len, len(days) - 12):
        d = days[idx]
        as_of = datetime(d.year, d.month, d.day, 16, 0, tzinfo=timezone.utc)
        h_dates = days[idx - seq_len + 1 : idx + 1]
        for tkr, true_beta, idio_sd in asset_specs:
            ts_rows = [
                [
                    asset_rets_map[tkr][k],
                    bench_rets[k],
                    0.04 / 252.0,
                    abs(asset_rets_map[tkr][k]),
                ]
                for k in range(idx - seq_len + 1, idx + 1)
            ]
            # Predictive RAG score aligned with forward residual return
            sign_hint = 1.0 if (idx + hash(tkr)) % 2 == 0 else -1.0
            fwd_ret = 0.03 * sign_hint + rng.gauss(0.0, idio_sd * 0.5)
            rag = RAGFeatures(
                ticker=tkr,
                as_of=as_of,
                sentiment_score=0.5 * sign_hint,
                feature_vector=[0.5 * sign_hint] * 16,
                evidence_ids=["e1"],
                provenance="real",
            )
            samples.append(
                FinancialTwoTowerSample(
                    ticker=tkr,
                    as_of=as_of,
                    time_series_dates=h_dates,
                    time_series=ts_rows,
                    rag_features=rag,
                    future_return_target=fwd_ret,
                    target_start_date=days[idx + 1],
                    target_end_date=days[idx + 10],
                    market="US",
                )
            )

    ds = FinancialTwoTowerDataset(samples, rag_dim=16)
    ts_m = CAPMTimeSeriesModel(in_features=4, d_model=32, seq_len=seq_len, dropout=0.1)
    fn_m = NeuralFusionNet(rag_dim=16, dl_dim=32, hidden_dim=32, dropout=0.1)
    crit = CompositeAlphaLoss()
    opt = torch.optim.AdamW(list(ts_m.parameters()) + list(fn_m.parameters()), lr=2e-3, weight_decay=1e-3)

    # Single step must propagate non-zero gradients into beta_head and vol_head
    first_batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=12, shuffle=False)))
    step_metrics = train_two_tower_step(ts_m, fn_m, first_batch, opt, crit)
    assert step_metrics["beta_loss"] >= 0.0
    assert any(p.grad is not None and torch.any(p.grad != 0) for p in ts_m.beta_head.parameters())
    assert any(p.grad is not None and torch.any(p.grad != 0) for p in ts_m.vol_head.parameters())

    train_two_tower_model(
        ts_m,
        fn_m,
        ds,
        epochs=10,
        batch_size=16,
        lr=2e-3,
        optimizer=opt,
        criterion=crit,
        batch_mode="date_grouped",
        neutralize_targets=False,
        market_balance=False,
    )
    ev = evaluate_two_tower_model(ts_m, fn_m, ds, batch_size=16, criterion=crit, detailed=True)
    assert ev["std_beta"] > 0.15
    assert ev["beta_target_correlation"] > 0.70
    assert ev["std_volatility"] > 0.02
    assert ev["volatility_target_correlation"] > 0.70
    assert ev["per_ticker"]["HIGHBETA"]["mean_beta"] > ev["per_ticker"]["LOWBETA"]["mean_beta"]


def test_composite_loss_calibrates_uncertainty_and_zero_centers_alpha():
    import random

    torch.manual_seed(11)
    rng = random.Random(11)
    days = _trading_days(date(2024, 1, 2), 40)
    samples: list[FinancialTwoTowerSample] = []

    for idx in range(12, len(days) - 6):
        d = days[idx]
        as_of = datetime(d.year, d.month, d.day, 16, 0, tzinfo=timezone.utc)
        h_dates = days[idx - 10 : idx]
        for t_idx in range(6):
            tkr = f"T{t_idx}"
            signal_raw = 1.0 if t_idx % 2 == 0 else -1.0
            # Positive market-wide drift (+0.08) plus cross-sectional signal
            target = 0.08 + 0.03 * signal_raw + rng.gauss(0.0, 0.01)
            rag_vec = [signal_raw * 0.8] * 8 + [0.0] * 8
            samples.append(
                FinancialTwoTowerSample(
                    ticker=tkr,
                    as_of=as_of,
                    time_series_dates=h_dates,
                    time_series=[[0.01 * signal_raw, 0.005, 0.0001, 0.01] for _ in range(10)],
                    rag_features=RAGFeatures(
                        ticker=tkr,
                        as_of=as_of,
                        sentiment_score=signal_raw * 0.8,
                        feature_vector=rag_vec,
                        evidence_ids=["c1"],
                        provenance="real",
                    ),
                    future_return_target=target,
                    target_start_date=days[idx + 1],
                    target_end_date=days[idx + 5],
                    market="US",
                )
            )

    ds = FinancialTwoTowerDataset(samples, rag_dim=16)
    ts_m = CAPMTimeSeriesModel(in_features=4, d_model=16, seq_len=10, dropout=0.1)
    fn_m = NeuralFusionNet(rag_dim=16, dl_dim=16, hidden_dim=16, dropout=0.1)
    crit = CompositeAlphaLoss()

    train_two_tower_model(
        ts_m,
        fn_m,
        ds,
        epochs=12,
        batch_size=12,
        lr=2e-3,
        criterion=crit,
        batch_mode="date_grouped",
        neutralize_targets=True,
        market_balance=False,
    )
    ev = evaluate_two_tower_model(ts_m, fn_m, ds, batch_size=12, criterion=crit)
    # Alpha must stay zero-centered rather than drifting to +0.09+
    assert abs(ev["mean_alpha"]) < 0.04
    # Uncertainty must calibrate near actual error scale rather than drifting upward > 1.0
    assert 0.005 < ev["mean_uncertainty"] < 0.35
    assert 0.0 < ev["mean_confidence"] < 1.0


def test_date_batch_sampler_sample_stride_and_non_overlapping_portfolio():
    days = _trading_days(date(2024, 1, 2), 90)
    samples: list[FinancialTwoTowerSample] = []
    tickers = ["A", "B", "C", "D", "E", "F"]

    for idx in range(12, len(days) - 12):
        d = days[idx]
        as_of = datetime(d.year, d.month, d.day, 16, 0, tzinfo=timezone.utc)
        h_dates = days[idx - 10 : idx]
        for t_idx, tkr in enumerate(tickers):
            samples.append(
                FinancialTwoTowerSample(
                    ticker=tkr,
                    as_of=as_of,
                    time_series_dates=h_dates,
                    time_series=[[0.005, 0.003, 0.0001, 0.005] for _ in range(10)],
                    rag_features=RAGFeatures(
                        ticker=tkr, as_of=as_of, evidence_ids=["c1"], provenance="real"
                    ),
                    future_return_target=0.03 - 0.01 * t_idx,
                    target_start_date=days[idx + 1],
                    target_end_date=days[idx + 10],
                    market="US",
                )
            )

    split = split_chronologically(samples, val_ratio=0.2, test_ratio=0.2, purge_embargo=True)
    strided_train = stride_samples_by_date(split.train_samples, sample_stride=5)
    assert 0 < len(strided_train) < len(split.train_samples)
    assert max(s.as_of for s in strided_train) < min(s.as_of for s in split.val_samples)

    sampler = DateBatchSampler(strided_train, batch_size=4, shuffle=True, seed=42)
    batches = list(sampler)
    assert len(batches) > 0
    for b in batches:
        assert len(b) >= 2
        batch_dates = {sample_as_of_date(strided_train[i]) for i in b}
        assert len(batch_dates) == 1

    # Non-overlapping portfolio evaluation with alternating winner rankings
    test_samples = split.test_samples
    # Assign alphas inversely proportional to ticker index (A highest, F lowest)
    alphas = [0.05 - 0.02 * tickers.index(s.ticker) for s in test_samples]
    nop_zero_cost = compute_non_overlapping_portfolio_metrics(
        test_samples, alphas, horizon_days=10, quantile=0.33, tx_cost_bps=0.0
    )
    nop_with_cost = compute_non_overlapping_portfolio_metrics(
        test_samples, alphas, horizon_days=10, quantile=0.33, tx_cost_bps=25.0
    )
    assert nop_zero_cost["rebalance_count"] >= 1
    assert nop_with_cost["net_mean_period_return"] <= nop_zero_cost["gross_mean_period_return"]
    assert nop_with_cost["total_cost_drag"] > 0.0
    periods = nop_with_cost["periods"]
    for i in range(1, len(periods)):
        prev_exit = date.fromisoformat(periods[i - 1]["exit_date"])
        curr_reb = date.fromisoformat(periods[i]["rebalance_date"])
        assert curr_reb > prev_exit


def test_market_balanced_sampling_weights_and_target_neutralization():
    as_of = datetime(2024, 5, 1, 16, 0, tzinfo=timezone.utc)
    samples: list[FinancialTwoTowerSample] = []

    for i in range(50):
        samples.append(
            FinancialTwoTowerSample(
                ticker=f"IN_{i}",
                as_of=as_of,
                time_series_dates=[date(2024, 4, 29), date(2024, 4, 30)],
                time_series=[[0.01, 0.005, 0.0001, 0.01]] * 2,
                rag_features=[0.1] * 8,
                future_return_target=0.05 + 0.001 * i,
                target_start_date=date(2024, 5, 2),
                target_end_date=date(2024, 5, 22),
                market="India",
            )
        )
    for i in range(10):
        samples.append(
            FinancialTwoTowerSample(
                ticker=f"EU_{i}",
                as_of=as_of,
                time_series_dates=[date(2024, 4, 29), date(2024, 4, 30)],
                time_series=[[0.01, 0.005, 0.0001, 0.01]] * 2,
                rag_features=[0.1] * 8,
                future_return_target=-0.02 + 0.002 * i,
                target_start_date=date(2024, 5, 2),
                target_end_date=date(2024, 5, 22),
                market="Europe",
            )
        )
    samples.append(
        FinancialTwoTowerSample(
            ticker="D05.SI",
            as_of=as_of,
            time_series_dates=[date(2024, 4, 29), date(2024, 4, 30)],
            time_series=[[0.01, 0.005, 0.0001, 0.01]] * 2,
            rag_features=[0.1] * 8,
            future_return_target=0.08,
            target_start_date=date(2024, 5, 2),
            target_end_date=date(2024, 5, 22),
            market="Singapore",
        )
    )

    weights = compute_market_balanced_weights(samples, mode="sqrt_inv")
    assert len(weights) == len(samples)
    assert sum(weights) / len(weights) == pytest.approx(1.0, abs=1e-6)
    assert weights[-1] > weights[50] > weights[0]

    neutralized = compute_neutralized_targets(samples)
    india_mean = sum(neutralized[:50]) / 50.0
    eu_mean = sum(neutralized[50:60]) / 10.0
    assert india_mean == pytest.approx(0.0, abs=1e-9)
    assert eu_mean == pytest.approx(0.0, abs=1e-9)
    # Single-ticker Singapore is NOT collapsed to 0.0
    assert abs(neutralized[-1]) > 0.01


def test_sec_parser_preserves_universe_ticker_and_rss_visits_all_windows():
    doc = SECFilingParser().parse(
        "<html><body><p>Item 7. MD&A</p><p>Toyota revenue increased.</p></body></html>",
        form="6-K",
        cik="0001094517",
        ticker="7203.T",
        tickers=["TM"],
        filing_date="2026-11-04",
        accession="0001094517-26-000001",
        url="https://www.sec.gov/Archives/edgar/data/1094517/test.htm",
    )
    assert doc.meta.ticker == "7203.T"

    asset = UniverseAsset(
        ticker="7203.T",
        name="Toyota Motor Corporation",
        exchange="TSE",
        country="Japan",
        market="Japan",
        currency="JPY",
        primary_symbol="7203.T",
        benchmark="^N225",
        source_index="international_60",
        universe_snapshot_date="2026-12-06",
    )
    adapter = PublicDisclosureNewsAdapter()

    class _Resp:
        def __init__(self, xml_text: str) -> None:
            self.status_code = 200
            self.text = xml_text

    seen_urls: list[str] = []

    def fake_get(url: str):
        seen_urls.append(url)
        if "feeds.finance.yahoo.com" in url:
            return _Resp("<rss><channel></channel></rss>")
        # Return 5 items per window to verify later windows (2026) are still visited
        import re
        m = re.search(r"after%3A(\d{4}-\d{2}-\d{2})", url)
        w_d = m.group(1) if m else "2024-02-01"
        dt_str = datetime.fromisoformat(f"{w_d}T10:00:00+00:00").strftime("%a, %d %b %Y %H:%M:%S GMT")
        items = "".join(
            f"<item><title>Toyota update {w_d} #{k}</title><pubDate>{dt_str}</pubDate>"
            f"<link>https://example.com/{w_d}/{k}</link></item>"
            for k in range(5)
        )
        return _Resp(f"<rss><channel>{items}</channel></rss>")

    try:
        with patch.object(adapter._client, "get", side_effect=fake_get):
            docs, srcs = fetch_documents_for_asset(
                asset,
                start_date=date(2024, 1, 1),
                end_date=date(2026, 12, 1),
                rss_adapter=adapter,
                max_docs_per_asset=24,
            )
    finally:
        adapter.close()

    assert "public_financial_rss" in srcs
    assert len(docs) == 24
    # Must span into H2 2026 rather than stopping early in 2025
    assert max(d.meta.as_of.date() for d in docs) >= date(2026, 7, 1)
