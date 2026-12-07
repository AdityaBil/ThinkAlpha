# Alpha Extraction Pipeline

Implementation of the spec: unstructured financial data → knowledge layer →
hybrid retrieval → agentic reasoning → validated signals.

```
Sources → Ingestion → Preprocessing → Knowledge (vectors + graph)
        → Hybrid RAG → Agent → Analysis → Alpha → Backtest → Output
```

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env

# offline smoke test: no API keys, no network, synthetic documents and prices
python scripts/demo.py

pytest -q
```

Real run against SEC EDGAR (needs `ALPHA_ANTHROPIC_API_KEY` and a real
`ALPHA_SEC_USER_AGENT`):

```bash
python scripts/fetch_prices.py AAPL SPY
python scripts/run_research.py --cik 320193 --ticker AAPL \
    --question "Is services margin expansion sustainable?"

uvicorn alpha.api.main:app --reload   # then POST /ingest/sec, POST /research
docker compose up -d                  # postgres+pgvector, neo4j, and app
```

See [DEPLOY.md](DEPLOY.md) for a step-by-step deployment guide (Render Blueprint, Docker Compose, or VPS).

## Module map

| Spec | Module | What it does |
|---|---|---|
| 3.1 | `alpha/ingestion/` | Per-source parsers (SEC, transcripts, PDF, news) → `RawDocument` |
| 3.2 | `alpha/preprocessing/` | Section-aware chunking, figure/date extraction, dedup |
| 3.3 | `alpha/knowledge/`, `alpha/llm.py` | Embeddings (`SentenceTransformerEmbedder` / `HashingEmbedder`) + vector store; graph |
| 3.4 | `alpha/retrieval/` | BM25, vector, graph expansion, RRF fusion, reranking |
| 3.5 | `alpha/agent/` | Decompose → retrieve → reason → tool → synthesise, with trail |
| 3.6 | `alpha/analysis/financial.py`, `finbert.py` | Trends, risks, catalysts, LLM + FinBERT sentiment |
| 3.7 | `alpha/analysis/alpha_gen.py`, `ensemble.py` | Findings → signals with tempered confidence & alpha ensembling |
| 3.8 | `alpha/validation/` | Backtest, hit rate / IC / Sharpe, isotonic confidence calibration |
| 3.9 | `alpha/analysis/report.py`, `alpha/api/` | Report, trail, confidence, signal feed |

Everything crossing a stage boundary is a Pydantic model in `alpha/schemas.py`.
Nothing else is allowed across.

## The design decision everything else hangs off

Every document, chunk, graph edge, and signal carries `as_of` — when the
information became **public**, not when the period it describes ended. Every
retrieval takes a cutoff and filters on it. Every tool that touches data honours
it. `Signal.assert_point_in_time()` refuses to emit a signal whose evidence
post-dates it, and the backtester enters on the *next* bar after the signal, not
the same one.

This is not defensive over-engineering. A 10-K for FY2023 filed in February 2024
was not knowable in December 2023, and a pipeline that treats the period-end date
as the timestamp produces a backtest that looks excellent and cannot be traded.
The three tests in `tests/test_point_in_time.py` are the ones to keep green.

## Swappable backends

Config-driven, so you can start with zero infrastructure:

| Component | Dev default | Production / Advanced |
|---|---|---|
| LLM | `EchoLLM` (stub) | Anthropic / OpenAI |
| Embeddings | `HashingEmbedder` (offline, not semantic) | `SentenceTransformerEmbedder` (local DL) / Voyage / OpenAI |
| Sentiment | LLM prompt extraction | Dual-source: LLM + `FinBERTSentimentAnalyzer` |
| Alpha generation | Pure qualitative LLM | Qualitative + Quantitative (Transformer) `blend_signals` |
| Calibration | Raw confidence | `IsotonicConfidenceCalibrator` (PAVA / IsotonicRegression) |
| Vector store | in-memory | Postgres + pgvector (HNSW) |
| Graph | NetworkX | Neo4j |
| Prices | CSV snapshot | yfinance → snapshot to CSV |

`HashingEmbedder` exists to exercise the code paths, not to retrieve well. Set a
real embedding provider before drawing any conclusion about retrieval quality.

## Retrieval notes

Fusion uses reciprocal rank fusion rather than weighted score addition: BM25
scores and cosine similarities are not on a comparable scale, and per-query
normalisation is unstable on small result sets. Weights apply to ranks
(`w_vector`, `w_bm25`, `w_graph` in config).

Lexical search carries more weight here than in general RAG. Exact tokens —
"goodwill impairment", "DSO", a specific segment name — are precisely what dense
embeddings smooth away.

The knowledge graph earns its place only when you traverse it. Its job is the
query no single chunk can answer: *which companies are two hops from a supplier
that just guided down?*  If you never ask that, drop Neo4j and save the
complexity.

## What is deliberately not solved

- **Entity resolution** is name normalisation (`knowledge/extraction.py:resolve`).
  Fine within one issuer, not enough for cross-document joins. Back it with a
  ticker/CIK registry before you trust multi-company graph queries.
- **Backtest realism**: no transaction costs, slippage, borrow costs, position
  sizing, or capacity. The Sharpe figure compares signal families against each
  other; it is not a strategy result.
- **Multiple-comparisons risk**: an LLM can generate thousands of hypotheses, and
  some will backtest well by chance. `ConfidenceCalibrator` checks whether stated
  confidence is monotonic in realised hit rate. If it is flat, the confidence
  score carries no information and should be reported as a constant rather than
  dressed up. Expect it to be flat at first.
- **Survivorship bias** in whatever price universe you snapshot.

## Build order

Per spec section 5, one source end to end first:

1. `scripts/demo.py` green → wiring is sound
2. SEC 10-K/10-Q for 3–5 tickers, real embeddings, no graph (`--no-graph`)
3. Backtest with the confidence calibrator; check bucket monotonicity
4. Add the graph only once you have a multi-hop question that needs it
5. Add transcripts, then news

Steps 1–3 are the whole project. Steps 4–5 are the part that looks impressive
in a demo and adds the least measurable signal.

---

Research tooling, not investment advice. Signals produced here are hypotheses
with attached evidence, and the validation layer exists to tell you how often
they are wrong.
