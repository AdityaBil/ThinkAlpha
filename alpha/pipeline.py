"""Top-level wiring. One object that composes every stage.

    pipeline = AlphaPipeline.build()
    pipeline.ingest_sec(cik="320193", ticker="AAPL", limit=4)
    output = pipeline.research("Is services margin expansion sustainable?", "AAPL")
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from alpha.agent.orchestrator import ResearchAgent
from alpha.agent.tools import ToolBox, build_tools
from alpha.analysis.alpha_gen import AlphaGenerator
from alpha.analysis.financial import FinancialAnalyser
from alpha.analysis.report import ReportWriter
from alpha.config import Settings, get_settings
from alpha.ingestion.sec import SECClient, SECFilingParser
from alpha.knowledge.builder import IndexStats, KnowledgeBuilder
from alpha.knowledge.extraction import RelationExtractor, build_extraction_llm
from alpha.knowledge.graph import KnowledgeGraph, get_graph
from alpha.knowledge.vector_store import VectorStore, get_vector_store
from alpha.llm import LLM, get_llm
from alpha.models.runtime_inference import RuntimeCAPMAlphaModel
from alpha.preprocessing.pipeline import Preprocessor
from alpha.retrieval.bm25 import BM25Index
from alpha.retrieval.hybrid import HybridRetriever
from alpha.schemas import (
    BacktestReport,
    CAPMFeatures,
    Direction,
    Evidence,
    FusionSignal,
    RAGFeatures,
    RawDocument,
    ResearchOutput,
    Signal,
    SignalType,
)
from alpha.utils import get_logger, log_event, stable_id, to_utc, utcnow
from alpha.validation.backtest import Backtester, ConfidenceCalibrator, filter_signals
from alpha.validation.prices import CSVPriceProvider, PriceProvider

logger = get_logger("pipeline")


@dataclass
class AlphaPipeline:
    settings: Settings
    llm: LLM
    vector_store: VectorStore
    graph: KnowledgeGraph
    retriever: HybridRetriever
    preprocessor: Preprocessor
    knowledge: KnowledgeBuilder
    prices: PriceProvider
    calibrator: ConfidenceCalibrator
    time_series_model: Any | None = None
    fusion_net: Any | None = None
    runtime_capm_model: RuntimeCAPMAlphaModel | None = None
    corpus_store: Any | None = None

    @classmethod
    def build(cls, settings: Settings | None = None) -> AlphaPipeline:
        s = settings or get_settings()
        llm = get_llm(s)
        ext_llm, ext_fallback = build_extraction_llm(s, llm)
        vector_store = get_vector_store(s)
        graph = get_graph(s)
        retriever = HybridRetriever(
            vector_store=vector_store, bm25=BM25Index(), graph=graph, settings=s
        )
        card_p = Path(getattr(s, "capm_model_card_path", "data/models/alpha_model_card.json"))
        weights_p = Path(getattr(s, "capm_model_weights_path", "data/models/alpha_model_weights.npz"))
        runtime_model = RuntimeCAPMAlphaModel.load(card_p, weights_p)
        return cls(
            settings=s,
            llm=llm,
            vector_store=vector_store,
            graph=graph,
            retriever=retriever,
            preprocessor=Preprocessor(s),
            knowledge=KnowledgeBuilder(
                vector_store, graph, extractor=RelationExtractor(llm=ext_llm, fallback_llm=ext_fallback)
            ),
            prices=CSVPriceProvider(s),
            calibrator=ConfidenceCalibrator(),
            time_series_model=None,
            fusion_net=None,
            runtime_capm_model=runtime_model,
        )

    # -- ingestion ---------------------------------------------------------

    def hydrate_bm25(self) -> int:
        """Populate the in-memory BM25 index from persistent vector storage."""
        if hasattr(self.vector_store, "all_chunks"):
            chunks = self.vector_store.all_chunks()
            if chunks:
                return self.retriever.bm25.add(chunks)
        return 0

    def hydrate_local_corpus(self) -> tuple[int, int, int]:
        """Restore persisted local chunks (with embeddings) and graph triples on startup."""
        if self.corpus_store is None:
            return 0, 0, 0
        chunks = self.corpus_store.load_chunks()
        if chunks:
            if hasattr(self.vector_store, "load_chunks"):
                self.vector_store.load_chunks(chunks)
            else:
                self.vector_store.upsert(chunks)
            self.retriever.bm25.add(chunks)
        nodes, edges = self.corpus_store.load_graph()
        n_nodes = self.graph.upsert_nodes(nodes) if nodes else 0
        n_edges = self.graph.upsert_edges(edges) if edges else 0
        return len(chunks), n_nodes, n_edges

    def _emit_progress(
        self,
        progress_cb: Callable[..., None] | None,
        stage: str,
        current: int = 0,
        total: int = 0,
        message: str = "",
    ) -> None:
        if progress_cb is not None:
            progress_cb(stage=stage, current=current, total=total, message=message)

    def index(
        self,
        docs: list[RawDocument],
        build_graph: bool = True,
        *,
        progress_cb: Callable[..., None] | None = None,
    ) -> IndexStats:
        self._emit_progress(
            progress_cb,
            stage="chunking",
            current=0,
            total=len(docs),
            message=f"Parsing and chunking {len(docs)} document{'s' if len(docs) != 1 else ''}…",
        )
        chunks = self.preprocessor.run(docs)
        company = next((d.meta.company_name for d in docs if d.meta.company_name), None)

        def _on_embed(done: int, total: int) -> None:
            self._emit_progress(
                progress_cb,
                stage="embedding",
                current=done,
                total=total,
                message=f"Generating embeddings ({done}/{total} chunks)…",
            )

        def _on_graph(done: int, total: int) -> None:
            self._emit_progress(
                progress_cb,
                stage="graph",
                current=done,
                total=total,
                message=f"Extracting relationships ({done}/{total} sections)…",
            )

        self._emit_progress(
            progress_cb,
            stage="embedding",
            current=0,
            total=len(chunks),
            message=f"Generating embeddings for {len(chunks)} chunks…",
        )
        stats = self.knowledge.build(
            chunks,
            company=company,
            build_graph=build_graph,
            embed_progress_cb=_on_embed,
            graph_progress_cb=_on_graph if build_graph else None,
        )
        self.retriever.bm25.add(chunks)
        if self.corpus_store is not None:
            try:
                self.corpus_store.save_chunks(chunks)
                if build_graph and hasattr(self.graph, "all_nodes") and hasattr(self.graph, "all_edges"):
                    self.corpus_store.save_graph(self.graph.all_nodes(), self.graph.all_edges())
            except Exception as exc:
                log_event(logger, logging.WARNING, "local_corpus_persist_failed", error=str(exc))
                stats.warnings.append(f"Indexed in memory, but failed to persist to disk: {exc}")
        return stats

    def ingest_sec(
        self,
        cik: str,
        ticker: str | None = None,
        forms: tuple[str, ...] = ("10-K", "10-Q"),
        limit: int = 4,
        build_graph: bool = True,
        *,
        skip_existing: bool = False,
        progress_cb: Callable[..., None] | None = None,
    ) -> IndexStats:
        parser = SECFilingParser()
        docs: list[RawDocument] = []
        skipped_docs = 0
        existing_acc: set[str] = set()
        if skip_existing and hasattr(self.vector_store, "indexed_accessions"):
            existing_acc = self.vector_store.indexed_accessions(ticker=ticker)

        self._emit_progress(
            progress_cb,
            stage="listing",
            current=0,
            total=limit,
            message=f"Fetching SEC filing list for {ticker or cik}…",
        )
        with SECClient(self.settings) as client:
            descriptors = client.list_filings(cik, forms=forms, limit=limit)
            total_desc = len(descriptors)
            for idx, descriptor in enumerate(descriptors, start=1):
                acc = descriptor.get("accession")
                label = f"{descriptor.get('form', 'filing')} ({descriptor.get('filing_date', '')})"
                if skip_existing and acc and acc in existing_acc:
                    skipped_docs += 1
                    self._emit_progress(
                        progress_cb,
                        stage="downloading",
                        current=idx,
                        total=total_desc,
                        message=f"Skipping already-indexed {label} ({idx}/{total_desc})…",
                    )
                    continue
                self._emit_progress(
                    progress_cb,
                    stage="downloading",
                    current=idx - 1,
                    total=total_desc,
                    message=f"Downloading {label} ({idx}/{total_desc}) from SEC EDGAR…",
                )
                html = client.fetch(descriptor["url"])
                if ticker:
                    descriptor["ticker"] = ticker
                docs.append(parser.parse(html, **descriptor))
                self._emit_progress(
                    progress_cb,
                    stage="downloading",
                    current=idx,
                    total=total_desc,
                    message=f"Downloaded {label} ({idx}/{total_desc})",
                )

        if not docs:
            return IndexStats(skipped_docs=skipped_docs)

        stats = self.index(docs, build_graph=build_graph, progress_cb=progress_cb)
        stats.skipped_docs = skipped_docs
        return stats

    # -- research ----------------------------------------------------------

    def research(
        self,
        question: str,
        ticker: str | None = None,
        as_of: datetime | None = None,
        *,
        progress_cb: Callable[..., None] | None = None,
    ) -> ResearchOutput:
        as_of = to_utc(as_of) if as_of else utcnow()
        toolbox = ToolBox(
            build_tools(
                retriever=self.retriever, graph=self.graph, prices=self.prices, as_of=as_of
            )
        )
        agent = ResearchAgent(self.retriever, toolbox, self.llm, self.settings)
        state = agent.run(question, ticker, as_of, progress_cb=progress_cb)

        self._emit_progress(
            progress_cb,
            stage="analysing",
            current=0,
            total=1,
            message=f"Extracting structured findings from {len(state.evidence)} evidence chunks…",
        )
        analysis = FinancialAnalyser(self.llm).analyse(state)

        # Ensembling quantitative signal generation if configured
        quant_signals: list[Signal] = []
        if self.settings.enable_ensemble and ticker:
            # 1. Prefer zero-PyTorch runtime Vasicek/Blume CAPM + Jensen's alpha model (Render-safe!)
            if self.runtime_capm_model is not None:
                try:
                    bench_tkr = self.settings.benchmark_ticker
                    asset_bars = self.prices.history(ticker, end=as_of, lookback_days=220)
                    bench_bars = self.prices.history(bench_tkr, end=as_of, lookback_days=220)
                    if len(asset_bars) >= 25 and len(bench_bars) >= 25:
                        rag_f = AlphaGenerator(self.llm, self.settings).extract_rag_features(analysis, state)
                        fusion_sig, _, _ = self.runtime_capm_model.predict(
                            ticker=ticker,
                            as_of=as_of,
                            asset_series=asset_bars,
                            bench_series=bench_bars,
                            rag_features=rag_f,
                            benchmark_ticker=bench_tkr,
                            horizon_days=self.settings.default_horizon_days,
                        )
                        quant_signals.append(fusion_sig.to_signal())
                        log_event(
                            logger,
                            logging.INFO,
                            "ensemble_runtime_capm_signal_generated",
                            ticker=ticker,
                            model=self.runtime_capm_model.model_version,
                        )
                except Exception as exc:
                    log_event(logger, logging.WARNING, "runtime_capm_predict_failed", ticker=ticker, error=str(exc))

            # 2. Fall back to PyTorch Two-Tower if installed/loaded
            if not quant_signals:
                try:
                    fusion_sig, _, _ = self.two_tower_research(question, ticker, as_of)
                    quant_signals.append(fusion_sig.to_signal())
                    log_event(logger, logging.INFO, "ensemble_two_tower_signal_generated", ticker=ticker)
                except Exception as exc:
                    # 3. Fall back to price/benchmark momentum quantitative signal
                    history_bars = self.prices.history(ticker, end=as_of, lookback_days=90)
                    spy_bars = self.prices.history(self.settings.benchmark_ticker, end=as_of, lookback_days=90)
                    if len(history_bars) >= 10 and len(spy_bars) >= 10:
                        px_start, px_end = history_bars[0][1], history_bars[-1][1]
                        ret = (px_end - px_start) / px_start
                        spy_ret = (spy_bars[-1][1] - spy_bars[0][1]) / spy_bars[0][1]
                        excess_ret = ret - spy_ret
                        conf = min(1.0, max(0.2, abs(excess_ret) * 3.0))
                        direction = (
                            Direction.LONG
                            if excess_ret > 0.02
                            else (Direction.SHORT if excess_ret < -0.02 else Direction.NEUTRAL)
                        )
                        ev = Evidence(
                            chunk_id=f"quant_momentum_{ticker}_{as_of.strftime('%Y%m%d')}",
                            doc_id=f"market_data_{ticker}",
                            quote=f"Quantitative price momentum: 90d return={ret:+.2%}, benchmark return={spy_ret:+.2%}, excess return={excess_ret:+.2%}.",
                            as_of=as_of,
                            source_url=f"market_data://prices/{ticker}",
                        )
                        quant_signals.append(
                            Signal(
                                signal_id=stable_id(ticker, as_of.isoformat(), "quant_momentum"),
                                ticker=ticker,
                                signal_type=SignalType.FUNDAMENTAL_TREND,
                                direction=direction,
                                confidence=round(conf, 4),
                                rationale=f"Quantitative Price/Benchmark Momentum: 90d excess return {excess_ret:+.2%}",
                                evidence=[ev],
                                horizon_days=self.settings.default_horizon_days,
                                generated_at=as_of,
                                model_version="quant-momentum-v1",
                            )
                        )
                        log_event(logger, logging.INFO, "ensemble_momentum_signal_generated", ticker=ticker)
                    else:
                        log_event(
                            logger,
                            logging.INFO,
                            "ensemble_quant_skipped",
                            ticker=ticker,
                            reason=f"Insufficient history or model error: {exc}",
                        )

        self._emit_progress(
            progress_cb,
            stage="signals",
            current=0,
            total=1,
            message=f"Generating signals from {len(analysis.findings)} findings…",
        )
        signals = AlphaGenerator(self.llm, self.settings).generate(
            analysis, state, quant_signals=quant_signals if quant_signals else None
        )
        signals = [self.calibrator.apply(s) for s in signals]

        self._emit_progress(
            progress_cb,
            stage="writing",
            current=0,
            total=1,
            message="Writing research memorandum…",
        )
        return ReportWriter(self.llm).write(state, analysis, signals)

    def two_tower_research(
        self, question: str, ticker: str, as_of: datetime | None = None
    ) -> tuple[FusionSignal, RAGFeatures, CAPMFeatures]:
        """Execute Two-Tower research with Neural Fusion."""
        try:
            import torch

            from alpha.models.fusion_net import NeuralFusionNet
            from alpha.models.time_series import CAPMTimeSeriesModel
        except ImportError as exc:
            raise RuntimeError(
                "two_tower_research requires deep learning dependencies (torch, etc.). "
                "Install them with: pip install 'alpha-pipeline[dl]'"
            ) from exc

        as_of = to_utc(as_of) if as_of else utcnow()

        # Load checkpoint if configured and models not manually injected
        ts_model = self.time_series_model
        fusion_net = self.fusion_net
        if (ts_model is None or fusion_net is None) and self.settings.model_checkpoint_path:
            chk_path = Path(self.settings.model_checkpoint_path)
            if chk_path.is_file():
                from alpha.models.train import load_checkpoint

                ts_model, fusion_net, _ = load_checkpoint(chk_path, ts_model, fusion_net)

        ts_model = ts_model or CAPMTimeSeriesModel()
        fusion_net = fusion_net or NeuralFusionNet()

        if not getattr(fusion_net, "is_trained", False):
            log_event(
                logger,
                logging.WARNING,
                "two_tower_untrained_weights",
                ticker=ticker,
                message="Running Two-Tower research with untrained random weights. Train or specify checkpoint_path for production.",
            )

        toolbox = ToolBox(
            build_tools(
                retriever=self.retriever, graph=self.graph, prices=self.prices, as_of=as_of
            )
        )
        agent = ResearchAgent(self.retriever, toolbox, self.llm, self.settings)
        state = agent.run(question, ticker, as_of)

        analysis = FinancialAnalyser(self.llm).analyse(state)
        # Tower A: Extract qualitative features
        chunk_embs = [c.embedding for c in state.evidence.values() if c.embedding]
        rag_features = AlphaGenerator(self.llm, self.settings).extract_rag_features(
            analysis,
            state,
            chunk_embeddings=chunk_embs if chunk_embs else None,
        )

        # Tower B: Quantitative time-series model (dynamic CAPM with per-ticker benchmark & FX)
        benchmark_ticker = self.settings.benchmark_ticker
        asset_currency = "USD"
        bench_currency = "USD"
        fx_pair: str | None = None
        manifest = None
        if self.settings.universe_path.is_file():
            try:
                from alpha.validation.universe import load_universe

                manifest = load_universe(self.settings.universe_path)
                asset = manifest.by_ticker(ticker)
                if asset is not None:
                    benchmark_ticker = asset.benchmark
                    asset_currency = asset.currency
                    bench_currency = manifest.benchmark_currencies.get(benchmark_ticker, "USD")
                    if asset_currency != bench_currency or asset_currency != self.settings.base_currency:
                        fx_pair = manifest.fx_pair_for_currency(asset_currency)
            except Exception:
                manifest = None

        history_bars = self.prices.history(ticker, end=as_of, lookback_days=90)
        bench_bars = self.prices.history(benchmark_ticker, end=as_of, lookback_days=90)

        if fx_pair and asset_currency != bench_currency:
            from alpha.validation.prices import convert_series_to_base_currency

            fx_bars = self.prices.history(fx_pair, end=as_of, lookback_days=90)
            if fx_bars:
                history_bars, _ = convert_series_to_base_currency(history_bars, fx_bars)
                bench_fx = manifest.fx_pair_for_currency(bench_currency) if manifest is not None else None
                if bench_fx:
                    bfx_bars = self.prices.history(bench_fx, end=as_of, lookback_days=90)
                    if bfx_bars:
                        bench_bars, _ = convert_series_to_base_currency(bench_bars, bfx_bars)

        if len(history_bars) < 10 or len(bench_bars) < 10:
            raise ValueError(
                f"Insufficient price history for {ticker} (need at least 10 bars, "
                f"got {len(history_bars)} bars for {ticker} and {len(bench_bars)} for benchmark {benchmark_ticker})"
            )

        common_dates = sorted(set(d for d, _ in history_bars) & set(d for d, _ in bench_bars))
        if len(common_dates) < 10:
            raise ValueError(
                f"Insufficient overlapping trading bars between {ticker} and benchmark {benchmark_ticker}: {len(common_dates)}"
            )

        px_map = dict(history_bars)
        bm_map = dict(bench_bars)
        returns = []
        for i in range(1, len(common_dates)):
            d_prev, d_curr = common_dates[i - 1], common_dates[i]
            r_i = (px_map[d_curr] - px_map[d_prev]) / px_map[d_prev]
            r_m = (bm_map[d_curr] - bm_map[d_prev]) / bm_map[d_prev]
            returns.append([r_i, r_m, 0.04 / 252.0, abs(r_i)])
        ts_tensor = torch.tensor(returns, dtype=torch.float32)

        capm_features = ts_model.predict_capm_features(
            ts_tensor,
            ticker=ticker,
            as_of=as_of,
            benchmark_ticker=benchmark_ticker,
            currency=asset_currency,
        )

        # Neural Fusion
        fusion_signal = fusion_net.fuse(rag_features, capm_features)
        return fusion_signal, rag_features, capm_features

    # -- validation --------------------------------------------------------

    def backtest(self, signals: list[Signal]) -> BacktestReport:
        return Backtester(self.prices, self.settings).run(signals)

    def validate_and_filter(
        self, signals: list[Signal]
    ) -> tuple[list[Signal], BacktestReport]:
        if len(signals) < 10:
            report = self.backtest(signals)
            self.calibrator.fit(signals, report)
            kept = [self.calibrator.apply(s) for s in filter_signals(signals, report)]
            return kept, report

        # Temporal walk-forward split (fit calibrator on earlier signals <= t, score on > t)
        sorted_signals = sorted(signals, key=lambda s: s.generated_at)
        split_idx = int(len(sorted_signals) * 0.6)
        train_signals = sorted_signals[:split_idx]
        test_signals = sorted_signals[split_idx:]

        train_report = self.backtest(train_signals)
        self.calibrator.fit(train_signals, train_report)

        oos_report = self.backtest(test_signals)
        kept_test = [self.calibrator.apply(s) for s in filter_signals(test_signals, train_report)]
        return kept_test, oos_report

