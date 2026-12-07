"""Build authentic point-in-time historical RAGFeatures for the multi-market universe.

    python scripts/build_rag_features.py --universe data/universe.json
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpha.analysis.alpha_gen import AlphaGenerator
from alpha.analysis.finbert import FinBERTSentimentAnalyzer
from alpha.config import Settings, get_settings
from alpha.ingestion.international import (
    ASXAnnouncementAdapter,
    HKEXAnnouncementAdapter,
    InvestegateRNSAdapter,
    LocalDocumentImporter,
    NSECorporateAdapter,
    PublicDisclosureNewsAdapter,
    SECFilingAdapter,
    TMXDisclosureAdapter,
    _stratified_downsample,
    _uncovered_windows,
    fetch_documents_for_asset,
)
from alpha.knowledge.embeddings import SentenceTransformerEmbedder
from alpha.knowledge.vector_store import InMemoryVectorStore
from alpha.preprocessing.pipeline import Preprocessor
from alpha.retrieval.bm25 import BM25Index
from alpha.retrieval.hybrid import HybridRetriever
from alpha.retrieval.rerank import apply_priors
from alpha.schemas import Chunk, RAGFeatures, RawDocument, RetrievalQuery
from alpha.utils import get_logger, to_utc, utcnow
from alpha.validation.prices import load_price_csv, resolve_symbol_csv
from alpha.validation.universe import UniverseAsset, UniverseManifest, load_universe

logger = get_logger("build_rag_features")


def _safe_doc_cache_name(ticker: str) -> str:
    return f"{ticker.replace('/', '_')}.jsonl"


def _save_raw_docs(path: Path, docs: list[RawDocument]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for d in docs:
            fh.write(d.model_dump_json() + "\n")


def _load_raw_docs(path: Path) -> list[RawDocument]:
    if not path.is_file():
        return []
    docs: list[RawDocument] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            docs.append(RawDocument.model_validate_json(line))
    return docs


def fetch_or_load_raw_documents(
    manifest: UniverseManifest,
    *,
    raw_docs_dir: Path,
    documents_dir: Path,
    start_date: date,
    end_date: date,
    settings: Settings,
    max_docs_per_asset: int = 60,
    refresh: bool = False,
    max_workers: int = 6,
) -> tuple[dict[str, list[RawDocument]], dict[str, list[str]]]:
    """Fetch authentic raw documents across public adapters + local imports, caching to JSONL."""
    raw_docs_dir.mkdir(parents=True, exist_ok=True)
    local_importer = LocalDocumentImporter(documents_dir) if documents_dir.is_dir() else None

    docs_by_ticker: dict[str, list[RawDocument]] = {}
    sources_by_ticker: dict[str, list[str]] = {}
    to_fetch: list[tuple[UniverseAsset, list[RawDocument], list[tuple[date, date]]]] = []

    for asset in manifest.assets:
        cache_file = raw_docs_dir / _safe_doc_cache_name(asset.ticker)
        if not refresh and cache_file.is_file():
            cached = _load_raw_docs(cache_file)
            if cached:
                # Fix any historical SEC ADR ticker mismatch in cached docs
                fixed_cached: list[RawDocument] = []
                modified = False
                for d in cached:
                    if d.meta.ticker != asset.ticker:
                        d = d.model_copy(
                            update={"meta": d.meta.model_copy(update={"ticker": asset.ticker})}
                        )
                        modified = True
                    fixed_cached.append(d)
                if modified:
                    _save_raw_docs(cache_file, fixed_cached)

                missing_windows = _uncovered_windows(
                    fixed_cached, start_date, end_date, window_days=120
                )
                recent_missing = [
                    w for w in missing_windows if w[1] >= end_date - timedelta(days=240)
                ]
                needs_supplement = bool(
                    recent_missing
                    or (len(missing_windows) >= 2 and len(fixed_cached) < max_docs_per_asset)
                )
                if not needs_supplement:
                    docs_by_ticker[asset.ticker] = fixed_cached
                    sources_by_ticker[asset.ticker] = sorted(
                        {d.meta.source or d.meta.source_type.value for d in fixed_cached}
                    )
                    continue
                to_fetch.append((asset, fixed_cached, missing_windows))
                continue
        to_fetch.append((asset, [], []))

    if to_fetch:
        sec_adapter = SECFilingAdapter(settings)
        nse_adapter = NSECorporateAdapter()
        uk_adapter = InvestegateRNSAdapter()
        asx_adapter = ASXAnnouncementAdapter()
        hkex_adapter = HKEXAnnouncementAdapter()
        tmx_adapter = TMXDisclosureAdapter()
        rss_adapter = PublicDisclosureNewsAdapter()

        def _fetch_one(
            item: tuple[UniverseAsset, list[RawDocument], list[tuple[date, date]]],
        ) -> tuple[str, list[RawDocument], list[str]]:
            asset, cached_docs, missing_wins = item
            if cached_docs and missing_wins:
                supplemental: list[RawDocument] = []
                # Re-query paginated exchange adapters when history is concentrated in recent tail
                if tmx_adapter.supports(asset):
                    supplemental.extend(
                        tmx_adapter.fetch_documents(
                            asset,
                            start_date=start_date,
                            end_date=end_date,
                            max_docs=min(35, max_docs_per_asset),
                        )
                    )
                if uk_adapter.supports(asset):
                    supplemental.extend(
                        uk_adapter.fetch_documents(
                            asset,
                            start_date=start_date,
                            end_date=end_date,
                            max_docs=min(30, max_docs_per_asset),
                        )
                    )
                if asx_adapter.supports(asset):
                    supplemental.extend(
                        asx_adapter.fetch_documents(
                            asset,
                            start_date=start_date,
                            end_date=end_date,
                            max_docs=min(30, max_docs_per_asset),
                        )
                    )
                # Fill uncovered 120-day windows via RSS
                still_missing = _uncovered_windows(
                    cached_docs + supplemental, start_date, end_date, window_days=120
                )
                if still_missing:
                    supplemental.extend(
                        rss_adapter.fetch_documents(
                            asset,
                            start_date=start_date,
                            end_date=end_date,
                            max_docs=max(16, len(still_missing) * 4),
                            windows=still_missing,
                        )
                    )
                merged_map: dict[str, RawDocument] = {}
                for d in cached_docs + supplemental:
                    if d.meta.doc_id not in merged_map:
                        merged_map[d.meta.doc_id] = d
                docs = _stratified_downsample(list(merged_map.values()), max_docs_per_asset)
                srcs = sorted({d.meta.source or d.meta.source_type.value for d in docs})
            else:
                docs, srcs = fetch_documents_for_asset(
                    asset,
                    start_date=start_date,
                    end_date=end_date,
                    settings=settings,
                    sec_adapter=sec_adapter,
                    nse_adapter=nse_adapter,
                    uk_adapter=uk_adapter,
                    asx_adapter=asx_adapter,
                    hkex_adapter=hkex_adapter,
                    tmx_adapter=tmx_adapter,
                    rss_adapter=rss_adapter,
                    local_importer=local_importer,
                    max_docs_per_asset=max_docs_per_asset,
                )
            _save_raw_docs(raw_docs_dir / _safe_doc_cache_name(asset.ticker), docs)
            return asset.ticker, docs, srcs

        try:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = [pool.submit(_fetch_one, item) for item in to_fetch]
                for fut in as_completed(futures):
                    tkr, docs, srcs = fut.result()
                    docs_by_ticker[tkr] = docs
                    sources_by_ticker[tkr] = srcs
        finally:
            nse_adapter.close()
            uk_adapter.close()
            asx_adapter.close()
            hkex_adapter.close()
            tmx_adapter.close()
            rss_adapter.close()

    return docs_by_ticker, sources_by_ticker


def _decision_dates_for_asset(
    asset: UniverseAsset,
    price_dir: Path,
    seq_len: int,
    start_date: date | None,
    end_date: date | None,
) -> list[date]:
    csv_path = resolve_symbol_csv(price_dir, asset.primary_symbol)
    if not csv_path.is_file() and asset.fallback_symbol:
        csv_path = resolve_symbol_csv(price_dir, asset.fallback_symbol)
    if not csv_path.is_file():
        return []
    series = load_price_csv(csv_path)
    dates = [d for d, _ in series]
    if start_date:
        dates = [d for d in dates if d >= start_date]
    if end_date:
        dates = [d for d in dates if d <= end_date]
    if len(dates) <= seq_len + 1:
        return []
    # Match training decision dates: seq_len .. len(dates) - 2
    return dates[seq_len:-1]


def build_rag_features_for_universe(
    manifest: UniverseManifest,
    *,
    docs_by_ticker: dict[str, list[RawDocument]],
    price_dir: Path,
    out_path: Path,
    summary_path: Path | None = None,
    settings: Settings | None = None,
    embedder: Any | None = None,
    finbert: FinBERTSentimentAnalyzer | None = None,
    seq_len: int = 60,
    max_staleness_days: int = 365,
    start_date: date | None = None,
    end_date: date | None = None,
    top_k: int = 8,
) -> dict[str, Any]:
    """Preprocess, embed, FinBERT-score, and retrieve strictly point-in-time RAGFeatures."""
    s = settings or get_settings()
    prep = Preprocessor(s)

    if embedder is None:
        embedder = SentenceTransformerEmbedder(s)
    if finbert is None:
        finbert = FinBERTSentimentAnalyzer(s)

    # 1. Preprocess all raw documents into chunks
    chunks_by_ticker: dict[str, list[Chunk]] = {}
    all_chunks: list[Chunk] = []
    for asset in manifest.assets:
        raw_docs = docs_by_ticker.get(asset.ticker, [])
        if not raw_docs:
            chunks_by_ticker[asset.ticker] = []
            continue
        chunks = prep.run(raw_docs)
        chunks_by_ticker[asset.ticker] = chunks
        all_chunks.extend(chunks)

    if not all_chunks:
        raise RuntimeError(
            "Zero document chunks extracted across the entire universe. "
            "Cannot build authentic RAG features without historical documents."
        )

    # 2. Compute embeddings and FinBERT scores once per chunk (strictly no heuristic fallback)
    logger.info("Encoding %d chunks with embedding provider...", len(all_chunks))
    texts = [c.text[:2000] for c in all_chunks]
    vecs = embedder.embed(texts)
    for c, v in zip(all_chunks, vecs):
        c.embedding = v

    logger.info("Scoring %d chunks with FinBERT (%s)...", len(all_chunks), finbert.model_name)
    fb_list = finbert.score_texts(texts, batch_size=32, strict=True)
    finbert_scores: dict[str, dict[str, float]] = {
        c.meta.chunk_id: score for c, score in zip(all_chunks, fb_list)
    }

    # 3. For each ticker and trading decision date, run hybrid retrieval strictly <= decision_as_of
    out_path.parent.mkdir(parents=True, exist_ok=True)
    counts = {"real": 0, "synthetic": 0, "fallback": 0, "missing": 0}
    per_ticker_summary: dict[str, dict[str, Any]] = {}
    per_market_summary: dict[str, dict[str, int]] = {}

    emb_model_name = getattr(embedder, "model_name", s.sentence_transformer_model)

    with out_path.open("w", encoding="utf-8") as fh:
        for asset in manifest.assets:
            mkt_stats = per_market_summary.setdefault(
                asset.market, {"tickers_total": 0, "tickers_with_features": 0, "real_dates": 0, "missing_dates": 0}
            )
            mkt_stats["tickers_total"] += 1

            t_chunks = chunks_by_ticker.get(asset.ticker, [])
            decision_dates = _decision_dates_for_asset(asset, price_dir, seq_len, start_date, end_date)

            if not t_chunks or not decision_dates:
                counts["missing"] += len(decision_dates)
                mkt_stats["missing_dates"] += len(decision_dates)
                per_ticker_summary[asset.ticker] = {
                    "market": asset.market,
                    "raw_docs": len(docs_by_ticker.get(asset.ticker, [])),
                    "chunks": len(t_chunks),
                    "decision_dates": len(decision_dates),
                    "real_features": 0,
                    "missing_features": len(decision_dates),
                    "sources": [],
                }
                continue

            vstore = InMemoryVectorStore(embedder=embedder)
            bm25 = BM25Index()
            retriever = HybridRetriever(vector_store=vstore, bm25=bm25, graph=None, settings=s)
            retriever.index(t_chunks)

            query_text = (
                f"{asset.name or asset.ticker} revenue earnings gross margin guidance "
                f"risk outlook balance sheet growth"
            )
            # Embed the constant query vector once per ticker to avoid redundant encode calls
            query_vec = embedder.embed([query_text], is_query=True)[0]
            orig_embed = embedder.embed

            def _cached_embed(batch: list[str], *, is_query: bool = False, _qv=query_vec, _qt=query_text, _orig=orig_embed):
                if is_query and len(batch) == 1 and batch[0] == _qt:
                    return [_qv]
                return _orig(batch, is_query=is_query)

            embedder.embed = _cached_embed  # type: ignore[method-assign]
            try:
                t_real = 0
                t_missing = 0
                t_sources: set[str] = set()

                for d in decision_dates:
                    as_of_dt = datetime(d.year, d.month, d.day, 16, 0, tzinfo=timezone.utc)
                    rq = RetrievalQuery(
                        text=query_text,
                        tickers=[asset.ticker],
                        as_of=as_of_dt,
                        top_k=min(100, max(top_k * 8, 80)),
                        graph_hops=0,
                    )
                    res = apply_priors(retriever.retrieve(rq), now=as_of_dt)

                    # Enforce strict point-in-time cutoff AND max staleness horizon
                    valid_hits = []
                    for sc in res.chunks:
                        c_as_of = to_utc(sc.chunk.meta.as_of)
                        if c_as_of > as_of_dt:
                            raise AssertionError(
                                f"Lookahead violation in retrieval for {asset.ticker}: "
                                f"{c_as_of} > {as_of_dt}"
                            )
                        if (as_of_dt - c_as_of).days <= max_staleness_days:
                            valid_hits.append(sc)
                            if len(valid_hits) >= top_k:
                                break

                    if not valid_hits:
                        t_missing += 1
                        counts["missing"] += 1
                        continue

                    rf: RAGFeatures = AlphaGenerator.build_features_from_retrieved_chunks(
                        ticker=asset.ticker,
                        as_of=as_of_dt,
                        scored_chunks=valid_hits,
                        finbert_scores=finbert_scores,
                        target_dim=128,
                        finbert_model=finbert.model_name,
                        embedding_model=emb_model_name,
                    )
                    rf.source_metadata["country"] = asset.country
                    rf.source_metadata["exchange"] = asset.exchange
                    rf.source_metadata["market"] = asset.market
                    t_sources.update(rf.source_metadata.get("sources", []))

                    fh.write(rf.model_dump_json() + "\n")
                    t_real += 1
                    counts["real"] += 1
            finally:
                embedder.embed = orig_embed  # type: ignore[method-assign]

            if t_real > 0:
                mkt_stats["tickers_with_features"] += 1
            mkt_stats["real_dates"] += t_real
            mkt_stats["missing_dates"] += t_missing

            per_ticker_summary[asset.ticker] = {
                "market": asset.market,
                "raw_docs": len(docs_by_ticker.get(asset.ticker, [])),
                "chunks": len(t_chunks),
                "decision_dates": len(decision_dates),
                "real_features": t_real,
                "missing_features": t_missing,
                "coverage_ratio": round(t_real / max(len(decision_dates), 1), 4),
                "sources": sorted(t_sources),
            }

    summary = {
        "generated_at": utcnow().isoformat(),
        "out_path": str(out_path),
        "counts": counts,
        "tickers_total": len(manifest.assets),
        "tickers_with_real_features": sum(
            1 for v in per_ticker_summary.values() if v["real_features"] > 0
        ),
        "tickers_without_features": [
            k for k, v in per_ticker_summary.items() if v["real_features"] == 0
        ],
        "by_market": per_market_summary,
        "by_ticker": per_ticker_summary,
    }
    if summary_path is not None:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build point-in-time historical RAG features.")
    parser.add_argument("--universe", type=Path, default=Path("data/universe.json"))
    parser.add_argument("--price-dir", type=Path, default=None)
    parser.add_argument("--raw-docs-dir", type=Path, default=Path("data/raw_docs"))
    parser.add_argument("--documents-dir", type=Path, default=Path("data/documents"))
    parser.add_argument("--out", type=Path, default=Path("data/rag_features.jsonl"))
    parser.add_argument("--summary-out", type=Path, default=Path("data/rag_features_summary.json"))
    parser.add_argument("--start-date", type=str, default="2024-01-01")
    parser.add_argument("--end-date", type=str, default=None)
    parser.add_argument("--seq-len", type=int, default=60)
    parser.add_argument("--max-docs-per-asset", type=int, default=60)
    parser.add_argument("--max-staleness-days", type=int, default=365)
    parser.add_argument("--refresh-docs", action="store_true")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args(argv)

    s = get_settings()
    manifest = load_universe(args.universe)
    price_dir = args.price_dir or Path(s.price_dir)
    start_d = date.fromisoformat(args.start_date)
    end_d = date.fromisoformat(args.end_date) if args.end_date else utcnow().date()

    docs_by_ticker, _sources = fetch_or_load_raw_documents(
        manifest,
        raw_docs_dir=args.raw_docs_dir,
        documents_dir=args.documents_dir,
        start_date=start_d,
        end_date=end_d,
        settings=s,
        max_docs_per_asset=args.max_docs_per_asset,
        refresh=args.refresh_docs,
    )

    summary = build_rag_features_for_universe(
        manifest,
        docs_by_ticker=docs_by_ticker,
        price_dir=price_dir,
        out_path=args.out,
        summary_path=args.summary_out,
        settings=s,
        seq_len=args.seq_len,
        max_staleness_days=args.max_staleness_days,
    )
    c = summary["counts"]
    print(
        f"RAG features written to {args.out}: "
        f"real={c['real']}, missing={c['missing']}, synthetic={c['synthetic']}, fallback={c['fallback']}"
    )
    print(
        f"Ticker coverage: {summary['tickers_with_real_features']}/{summary['tickers_total']}"
    )
    for mkt, ms in sorted(summary["by_market"].items()):
        print(
            f"  - {mkt:<11}: {ms['tickers_with_features']}/{ms['tickers_total']} tickers, "
            f"real_dates={ms['real_dates']}, missing_dates={ms['missing_dates']}"
        )
    if summary["tickers_without_features"]:
        print("Tickers with 0 real RAG features:", summary["tickers_without_features"])
        if args.strict:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
