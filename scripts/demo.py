"""End-to-end smoke run with synthetic documents, no API keys, no network.

Proves the wiring: ingest -> chunk -> index -> hybrid retrieve -> graph
traverse -> backtest. The reasoning steps use the Echo LLM, so the *content*
is empty; what this exercises is that every stage boundary type-checks and
that the point-in-time filter actually holds.

    python scripts/demo.py
"""

from __future__ import annotations

import csv
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpha.config import get_settings
from alpha.ingestion.sec import SECFilingParser
from alpha.knowledge.graph import NetworkXGraph
from alpha.knowledge.vector_store import InMemoryVectorStore
from alpha.llm import HashingEmbedder
from alpha.preprocessing.pipeline import Preprocessor
from alpha.retrieval.bm25 import BM25Index
from alpha.retrieval.hybrid import HybridRetriever
from alpha.retrieval.rerank import apply_priors
from alpha.schemas import (
    Direction,
    Evidence,
    GraphEdge,
    GraphNode,
    NodeLabel,
    RetrievalQuery,
    Signal,
    SignalType,
)
from alpha.utils import to_utc
from alpha.validation.backtest import Backtester
from alpha.validation.prices import CSVPriceProvider

FILING_HTML = """<html><body>
<p>Item 1A. Risk Factors</p>
<p>Our services gross margin depends on the mix of subscription revenue, which
carries materially higher margin than hardware. A shift in mix toward hardware
would compress consolidated gross margin. We also face concentration risk: a
single contract manufacturer produced approximately 62% of unit volume in the
period, and disruption at that supplier would materially affect our ability to
meet demand. Foreign exchange movements reduced reported revenue by $1.2 billion
compared to the prior year period.</p>
<p>Item 7. Management's Discussion and Analysis</p>
<p>Services revenue grew 14% year over year to $22.3 billion, and services gross
margin expanded 180 basis points to 71.0%. Management attributes the expansion to
subscription mix and to scale in the advertising business. Operating expenses grew
9%, below revenue growth of 11%. We expect continued margin expansion, though at a
slower rate, as the subscription base matures. Inventory turns improved to 41 from
38 in the prior year, and days sales outstanding fell to 26 days.</p>
<p>Item 8. Financial Statements</p>
<p>Total net sales were $94.8 billion compared to $90.1 billion. Gross margin was
44.5% compared to 43.3%. Net income was $23.6 billion.</p>
</body></html>"""


def build_docs():
    parser = SECFilingParser()
    docs = []
    for i, when in enumerate(["2024-02-01", "2024-05-02", "2024-08-01"]):
        docs.append(
            parser.parse(
                FILING_HTML,
                form="10-Q" if i else "10-K",
                cik="320193",
                ticker="DEMO",
                company_name="Demo Industries Inc.",
                filing_date=when,
                acceptance=f"{when}T16:45:00",
                period=when,
                accession=f"0000320193-24-00000{i}",
                url=f"https://example.com/filing-{i}.htm",
            )
        )
    return docs


def write_prices(price_dir: Path) -> None:
    price_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(7)
    for ticker, drift in (("DEMO", 0.0007), ("SPY", 0.0004)):
        px = 100.0
        rows: list[tuple[str, str | float]] = [("date", "adj_close")]
        day = datetime(2024, 1, 2)
        for _ in range(400):
            if day.weekday() < 5:
                px *= 1 + drift + rng.gauss(0, 0.011)
                rows.append((day.date().isoformat(), round(px, 4)))
            day += timedelta(days=1)
        with (price_dir / f"{ticker}.csv").open("w", newline="") as fh:
            csv.writer(fh).writerows(rows)


def main() -> None:
    settings = get_settings()
    write_prices(Path(settings.price_dir))

    docs = build_docs()
    chunks = Preprocessor(settings).run(docs)
    print(f"ingested {len(docs)} documents -> {len(chunks)} chunks after dedup")
    print(f"  sections found: {sorted({c.meta.section or '' for c in chunks})}\n")

    store = InMemoryVectorStore(HashingEmbedder(dim=512))
    bm25 = BM25Index()
    graph = NetworkXGraph()

    # a couple of hand-built graph facts, standing in for LLM extraction
    demo = GraphNode(node_id="n_demo", label=NodeLabel.COMPANY, name="DEMO")
    supplier = GraphNode(node_id="n_sup", label=NodeLabel.COMPANY, name="Contract Manufacturer Co")
    graph.upsert_nodes([demo, supplier])
    graph.upsert_edges([
        GraphEdge(source_id="n_sup", target_id="n_demo", relation="supplier_to",
                  as_of=datetime(2024, 2, 1), confidence=0.9)
    ])

    retriever = HybridRetriever(store, bm25, graph, settings)
    retriever.index(chunks)

    # --- point-in-time check: query as of March, August filing must be invisible
    early = RetrievalQuery(
        text="services gross margin expansion subscription mix",
        tickers=["DEMO"], as_of=datetime(2024, 3, 1), top_k=5,
    )
    res_early = apply_priors(retriever.retrieve(early))
    late = early.model_copy(update={"as_of": datetime(2024, 9, 1)})
    res_late = apply_priors(retriever.retrieve(late))

    print(f"retrieval as-of 2024-03-01: {len(res_early.chunks)} chunks")
    print(f"retrieval as-of 2024-09-01: {len(res_late.chunks)} chunks")
    early_as_of = early.as_of
    assert early_as_of is not None
    leaked = [c for c in res_early.chunks if to_utc(c.chunk.meta.as_of) > to_utc(early_as_of)]
    print(f"  look-ahead leaks: {len(leaked)}  <- must be 0\n")

    top = res_late.chunks[0]
    print(f"top hit  [{top.chunk.meta.section}] score={top.score:.5f}")
    print(f"  fusion components: {top.components}")
    print(f"  graph edges pulled in: {len(res_late.graph_context)}\n")

    # --- backtest a hand-made signal
    evidence = Evidence(
        chunk_id=top.chunk.meta.chunk_id, doc_id=top.chunk.meta.doc_id,
        quote=top.chunk.text[:200], as_of=top.chunk.meta.as_of,
    )
    signals = [
        Signal(
            signal_id=f"demo-{i}", ticker="DEMO", signal_type=SignalType.FUNDAMENTAL_TREND,
            direction=Direction.LONG, confidence=0.4 + 0.1 * i,
            rationale="Services margin expansion with opex growing below revenue.",
            evidence=[evidence], horizon_days=21,
            generated_at=datetime(2024, 2 + i, 5),
        )
        for i in range(6)
    ]
    for s in signals:
        s.assert_point_in_time()

    report = Backtester(CSVPriceProvider(settings), settings).run(signals)
    print(f"backtest: n={report.n_signals}  hit_rate={report.hit_rate:.2%}  "
          f"mean_excess={report.mean_return:+.4f}")
    print(f"  IC={report.information_coefficient:+.3f}  Sharpe={report.sharpe:+.2f}")
    print(f"  by confidence bucket: {report.confidence_buckets}\n")

    # --- Two-Tower Architecture with Neural Fusion ---
    print("=== Two-Tower Architecture & Neural Fusion ===")
    import torch

    from alpha.models.fusion_net import NeuralFusionNet
    from alpha.models.time_series import CAPMTimeSeriesModel
    from alpha.models.train import SharpeRatioLoss
    from alpha.schemas import RAGFeatures

    # The fusion network is intentionally untrained in this smoke test. Seed
    # PyTorch so its wiring output is reproducible instead of changing every run.
    torch.manual_seed(7)

    # Tower A: Structured Qualitative Feature Representation
    rag_features = RAGFeatures(
        ticker="DEMO",
        as_of=datetime(2024, 8, 1, 16, 0),
        sentiment_score=0.65,
        sentiment_confidence=0.88,
        risk_score=0.25,
        catalyst_score=0.50,
        trend_score=0.70,
        feature_vector=[0.05] * 128,
        evidence_ids=[top.chunk.meta.chunk_id],
    )
    print(f"[Tower A] Extracted qualitative RAGFeatures for {rag_features.ticker}:")
    print(f"  sentiment={rag_features.sentiment_score:+.2f}  risk={rag_features.risk_score:.2f}  "
          f"trend={rag_features.trend_score:+.2f}  evidence_chunks={len(rag_features.evidence_ids)}")

    # Tower B: Deep Learning Time-Series Model (Dynamic CAPM)
    ts_model = CAPMTimeSeriesModel(in_features=4, d_model=64, seq_len=30)
    # Synthetic price tensor: 30 days of returns [R_i, R_m, R_f, vol]
    px_tensor = torch.randn(1, 30, 4) * 0.015
    px_tensor[0, :, 2] = 0.04 / 252.0  # R_f
    capm_features = ts_model.predict_capm_features(
        px_tensor, ticker="DEMO", as_of=datetime(2024, 8, 1, 16, 0), market_expected_return=0.10, risk_free_rate=0.04
    )
    print(f"[Tower B] Computed dynamic CAPM: dynamic_beta={capm_features.beta:.3f}  "
          f"expected_return={capm_features.expected_return:.4f}")

    # Neural Fusion Layer: [X_RAG, X_DL] -> FusionSignal
    fusion_net = NeuralFusionNet(rag_dim=128, dl_dim=64, hidden_dim=64)
    fusion_sig = fusion_net.fuse(rag_features, capm_features, horizon_days=21)
    fusion_sig.assert_point_in_time()

    print("[Neural Fusion] Generated FusionSignal:")
    print(f"  direction={fusion_sig.direction.value.upper()}  predicted_alpha={fusion_sig.predicted_alpha:+.4f}  "
          f"confidence={fusion_sig.confidence:.2%}")
    print(f"  95% Epistemic CI: [{fusion_sig.ci_lower:+.4f}, {fusion_sig.ci_upper:+.4f}] "
          f"(uncertainty sigma={fusion_sig.uncertainty:.4f})\n")

    # Differentiable Quant Loss (Sharpe Ratio Approximation)
    loss_fn = SharpeRatioLoss(objective="portfolio_return")
    # Sharpe is undefined for one observation. Use a small illustrative batch
    # so the printed loss is finite and cannot be mistaken for performance.
    dummy_pred = torch.tensor(
        [[fusion_sig.predicted_alpha + delta] for delta in (-0.03, -0.015, 0.0, 0.015, 0.03)],
        requires_grad=True,
    )
    dummy_target = torch.tensor([[0.035], [0.018], [0.010], [-0.006], [0.022]])
    loss = loss_fn(dummy_pred, dummy_target)
    loss.backward()
    assert dummy_pred.grad is not None
    print(f"Sharpe Ratio Loss (batch={dummy_pred.shape[0]}): {loss.item():.4f} "
          f"(mean gradient: {dummy_pred.grad.mean().item():.6f})")

    print("\n(prices are synthetic random walks -- these numbers mean nothing, "
          "they only prove the maths runs)")


if __name__ == "__main__":
    main()
