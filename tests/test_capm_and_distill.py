"""Regression tests for CAPM runtime inference, FastEmbed wiring, and Qwen extraction fallback."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from alpha.config import Settings
from alpha.knowledge.extraction import RelationExtractor, build_extraction_llm
from alpha.llm import LLMResponse, check_provider_status, get_embedder
from alpha.models.capm import (
    capm_expected_return,
    estimate_vasicek_beta,
    jensen_alpha,
    newey_west_alpha_test,
)
from alpha.models.runtime_inference import RuntimeCAPMAlphaModel
from alpha.schemas import Chunk, ChunkMeta, DocType, SourceType


def test_capm_math_and_vasicek_shrinkage() -> None:
    rng = np.random.default_rng(7)
    r_m = rng.normal(0.0004, 0.012, size=80)
    r_f = 0.04 / 252.0
    # True beta = 1.6 with idiosyncratic noise
    r_i = r_f + 1.6 * (r_m - r_f) + rng.normal(0.0, 0.008, size=80)

    est = estimate_vasicek_beta(r_i, r_m, r_f, prior_beta=1.0, prior_var=0.25)
    assert est.ols_beta > 1.2
    # Empirical-Bayes Vasicek & Blume betas must shrink noisy high beta toward 1.0
    assert 1.0 <= est.vasicek_beta <= est.ols_beta
    assert abs(est.blume_beta - ((2.0 / 3.0) * est.ols_beta + (1.0 / 3.0))) < 1e-6
    assert 0.0 < est.shrinkage_weight <= 1.0

    er = capm_expected_return(1.2, 0.09, 0.04)
    assert abs(er - (0.04 + 1.2 * 0.05)) < 1e-9
    ja = jensen_alpha(0.06, 0.03, 0.01, 1.5)
    assert abs(ja - ((0.06 - 0.01) - 1.5 * (0.03 - 0.01))) < 1e-9

    nw = newey_west_alpha_test(r_i - r_f, r_m - r_f)
    assert 1.2 < nw["beta"] < 2.0
    assert nw["r_squared"] > 0.5


def test_runtime_capm_model_loads_and_predicts_zero_torch() -> None:
    root = Path(__file__).resolve().parent.parent
    card_p = root / "data" / "models" / "alpha_model_card.json"
    weights_p = root / "data" / "models" / "alpha_model_weights.npz"
    model = RuntimeCAPMAlphaModel.load(card_p, weights_p)
    assert model is not None

    # Synthetic 140-bar series purely for API smoke check
    rng = np.random.default_rng(11)
    start = date(2025, 1, 2)
    dates = [start + timedelta(days=i) for i in range(180) if (start + timedelta(days=i)).weekday() < 5]
    b_px, a_px = 100.0, 100.0
    b_series, a_series = [], []
    for d in dates:
        rm = float(rng.normal(0.0003, 0.01))
        ri = 1.15 * rm + float(rng.normal(0.0, 0.012))
        b_px *= 1.0 + rm
        a_px *= 1.0 + ri
        b_series.append((d, b_px))
        a_series.append((d, a_px))

    as_of = datetime(dates[-1].year, dates[-1].month, dates[-1].day, 16, 0, tzinfo=timezone.utc)
    sig, capm, est = model.predict(
        ticker="AAPL",
        as_of=as_of,
        asset_series=a_series,
        bench_series=b_series,
    )
    assert sig.ticker == "AAPL"
    assert sig.ci_lower < sig.predicted_alpha < sig.ci_upper
    assert 0.0 <= sig.confidence <= 1.0
    assert sig.metadata["runtime"] == "numpy_zero_torch"
    assert sig.metadata["has_sec_fundamentals"] is True
    assert "vasicek_beta_252d" in sig.metadata
    assert "ols_beta_252d" in sig.metadata
    assert capm.beta == round(est.vasicek_beta, 4)

    sig_unseen, _, _ = model.predict(
        ticker="UNSEEN.NS",
        as_of=as_of,
        asset_series=a_series,
        bench_series=b_series,
    )
    assert sig_unseen.metadata["has_sec_fundamentals"] is False
    assert sig_unseen.ci_lower < sig_unseen.predicted_alpha < sig_unseen.ci_upper


def test_fastembed_provider_status_and_factory() -> None:
    s = Settings(llm_provider="echo", embedding_provider="fastembed", fastembed_model="BAAI/bge-small-en-v1.5")
    status = check_provider_status(s)
    assert status["embeddings"]["provider"] == "fastembed"
    assert status["embeddings"]["available"] is True
    assert status["embeddings"]["model"] == "BAAI/bge-small-en-v1.5"
    emb = get_embedder(s)
    assert emb.dim == 384


def test_extraction_provider_falls_back_cleanly() -> None:
    class _BoomLLM:
        def complete(self, *args, **kwargs):
            raise RuntimeError("endpoint asleep")

    class _FallbackLLM:
        def complete(self, *args, **kwargs):
            return LLMResponse(
                text='[{"source":{"name":"Apple","label":"Company"},"relation":"customer_of","target":{"name":"TSMC","label":"Company"},"confidence":0.9}]'
            )

    extractor = RelationExtractor(llm=_BoomLLM(), fallback_llm=_FallbackLLM())
    chunk = Chunk(
        meta=ChunkMeta(
            chunk_id="c1",
            doc_id="d1",
            ticker="AAPL",
            source_type=SourceType.SEC_FILING,
            doc_type=DocType.TEN_K,
            as_of=datetime(2024, 8, 1, tzinfo=timezone.utc),
            position=0,
        ),
        text="Apple relies on TSMC as a key semiconductor supplier and manufacturing partner.",
    )
    res = extractor.extract(chunk, company="Apple")
    assert len(res.edges) == 1
    assert res.edges[0].relation == "customer_of"

    # Also verify default wiring returns (default_llm, None)
    fb = _FallbackLLM()
    p, f = build_extraction_llm(Settings(extraction_provider="default"), fb)
    assert p is fb and f is None


def test_model_card_endpoint_exposed() -> None:
    from alpha.api.main import app

    client = TestClient(app)
    resp = client.get("/model/card")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "available"
    assert "beta_forecast_benchmark" in body
    assert "alpha_benchmark_oos" in body
    assert body["runtime_loaded"] is True


def test_extraction_distill_validator() -> None:
    import sys

    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root / "scripts"))
    from build_extraction_dataset import validate_triplets

    good = validate_triplets(
        [
            {"source": {"name": "Apple", "label": "Company"}, "relation": "supplier_to", "target": {"name": "Foxconn", "label": "Company"}, "confidence": 1.4},
            {"source": {"name": "Apple", "label": "UnknownLabel"}, "relation": "supplier_to", "target": {"name": "X", "label": "Company"}},
            {"source": {"name": "Apple", "label": "Company"}, "relation": "made_up_rel", "target": {"name": "X", "label": "Company"}},
        ]
    )
    assert len(good) == 1
    assert good[0]["confidence"] == 1.0

    # Generic entity names and self-loops must be filtered out
    noisy = validate_triplets(
        [
            {"source": {"name": "Tesla, Inc.", "label": "Company"}, "relation": "acquired", "target": {"name": "AI hardware company", "label": "Company"}},
            {"source": {"name": "Apple", "label": "Company"}, "relation": "customer_of", "target": {"name": "a supplier", "label": "Company"}},
            {"source": {"name": "MSFT", "label": "Company"}, "relation": "mentions", "target": {"name": "msft", "label": "Company"}},
        ]
    )
    assert noisy == []


def test_distill_v2_stratified_split_and_fuzzy_eval() -> None:
    import sys

    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root / "scripts"))
    from build_extraction_dataset import oversample_rare_relations, split_by_ticker
    from train_qwen_extraction_qlora import (
        fuzzy_triplet_counts,
        mask_prompt_labels,
        normalize_entity,
        relation_counts,
    )

    examples = []
    for i in range(20):
        tkr = f"T{i:02d}"
        examples.append({"ticker": tkr, "triplets": []})
        for j in range(4):
            rel = "supplier_to" if (i == 0 and j == 0) else "reports_metric"
            examples.append(
                {
                    "ticker": tkr,
                    "triplets": [
                        {
                            "source": {"name": tkr, "label": "Company"},
                            "relation": rel,
                            "target": {"name": f"Metric {j}", "label": "Metric"},
                            "confidence": 0.9,
                        }
                    ],
                }
            )
    tr, va, te = split_by_ticker(examples)
    assert not ({r["ticker"] for r in tr} & {r["ticker"] for r in va})
    assert not ({r["ticker"] for r in tr} & {r["ticker"] for r in te})
    assert not ({r["ticker"] for r in va} & {r["ticker"] for r in te})
    # Global empty rate is 20%; every split stays balanced
    for part in (tr, va, te):
        emp = sum(1 for r in part if not r["triplets"]) / len(part)
        assert 0.1 <= emp <= 0.3

    boosted = oversample_rare_relations(tr, rare_threshold=5, max_multiplier=3)
    assert len(boosted) >= len(tr)

    assert normalize_entity("Apple, Inc.") == "apple"
    pred = {("apple inc.", "customer_of", "tsmc ltd")}
    gold = {("apple", "customer_of", "tsmc")}
    assert fuzzy_triplet_counts(pred, gold) == (1, 0, 0)
    assert relation_counts(pred, gold) == (1, 0, 0)

    masked = mask_prompt_labels([10, 20, 30, 40, 50], prompt_len=3)
    assert masked == [-100, -100, -100, 40, 50]
