"""Alpha generation: findings -> signals (spec 3.7).

Two guards that matter more than the prompt:

1. `assert_point_in_time` rejects any signal whose evidence post-dates it.
   Without this check a bug anywhere upstream silently produces a beautiful
   backtest that cannot be traded.
2. Confidence is capped by evidence quality, not taken at the model's word.
   LLMs are systematically overconfident on financial text, and the
   calibration step in validation/ later remaps these numbers against
   realised hit rates.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from alpha.agent.orchestrator import AgentState
from alpha.agent.prompts import SIGNAL, SYSTEM
from alpha.analysis.financial import build_evidence
from alpha.config import Settings, get_settings
from alpha.llm import LLM, get_llm
from alpha.schemas import (
    Chunk,
    Direction,
    FinancialAnalysis,
    RAGFeatures,
    ScoredChunk,
    Signal,
    SignalType,
)
from alpha.utils import stable_id, to_utc

MAX_RAW_CONFIDENCE = 0.75


class AlphaGenerator:
    """Tower A Feature Extractor + Qualitative Alpha Signal Generator."""

    def __init__(self, llm: LLM | None = None, settings: Settings | None = None) -> None:
        self.llm = llm or get_llm()
        self.settings = settings or get_settings()

    def extract_rag_features(
        self,
        analysis: FinancialAnalysis,
        state: AgentState,
        finbert_sentiment: float | None = None,
        finbert_confidence: float = 0.8,
        chunk_embeddings: Sequence[Sequence[float]] | None = None,
        target_dim: int = 128,
    ) -> RAGFeatures:
        """Tower A Qualitative Feature Extractor.

        Synthesizes retrieved chunks and FinBERT sentiment into the strictly-typed
        RAGFeatures schema, demoting the agent from discretionary trading decisions.
        """
        # Aggregate finding metrics across categories
        # Convention:
        # - risk_score = absolute risk intensity in [0.0, 1.0]
        # - trend_score, catalyst_score = directional impact in [-1.0, 1.0] (polarity * absolute magnitude)
        risk_magnitudes = [
            abs(f.magnitude) for f in analysis.findings if f.category == "risk"
        ]
        trend_magnitudes = [
            abs(f.magnitude) if f.polarity == "positive" else -abs(f.magnitude)
            for f in analysis.findings
            if f.category == "trend"
        ]
        catalyst_magnitudes = [
            abs(f.magnitude) if f.polarity == "positive" else -abs(f.magnitude)
            for f in analysis.findings
            if f.category == "catalyst"
        ]

        risk_score = (
            max(0.0, min(1.0, sum(risk_magnitudes) / max(len(risk_magnitudes), 1)))
            if risk_magnitudes
            else 0.0
        )
        trend_score = (
            max(-1.0, min(1.0, sum(trend_magnitudes) / max(len(trend_magnitudes), 1)))
            if trend_magnitudes
            else 0.0
        )
        catalyst_score = (
            max(-1.0, min(1.0, sum(catalyst_magnitudes) / max(len(catalyst_magnitudes), 1)))
            if catalyst_magnitudes
            else 0.0
        )

        # Sentiment resolution: FinBERT sentiment if provided, else management tone
        if finbert_sentiment is not None:
            sentiment_score = finbert_sentiment
            sentiment_conf = finbert_confidence
        elif analysis.management_tone != 0.0:
            sentiment_score = analysis.management_tone
            sentiment_conf = 0.65
        else:
            sentiment_score = 0.0
            sentiment_conf = 0.50

        # Collect and validate evidence IDs (guarantee point-in-time)
        cited_cids: list[str] = []
        for f in analysis.findings:
            for ev in f.evidence:
                if ev.as_of <= analysis.as_of and ev.chunk_id not in cited_cids:
                    cited_cids.append(ev.chunk_id)

        dense_vec: list[float] = [
            sentiment_score,
            sentiment_conf,
            risk_score,
            catalyst_score,
            trend_score,
            float(len(analysis.findings)),
            float(len(cited_cids)),
        ]
        if chunk_embeddings:
            mean_emb = _average_embeddings(chunk_embeddings)
            emb_slots = max(0, target_dim - len(dense_vec))
            dense_vec.extend(mean_emb[:emb_slots])

        return RAGFeatures(
            ticker=analysis.ticker,
            as_of=analysis.as_of,
            sentiment_score=round(sentiment_score, 4),
            sentiment_confidence=round(sentiment_conf, 4),
            risk_score=round(risk_score, 4),
            catalyst_score=round(catalyst_score, 4),
            trend_score=round(trend_score, 4),
            feature_vector=dense_vec,
            evidence_ids=cited_cids,
            provenance="real",
            source_metadata={"num_findings": len(analysis.findings)},
            metadata={"num_findings": len(analysis.findings)},
        )

    @staticmethod
    def build_features_from_retrieved_chunks(
        *,
        ticker: str,
        as_of: datetime,
        scored_chunks: Sequence[ScoredChunk],
        finbert_scores: dict[str, dict[str, float]],
        target_dim: int = 128,
        finbert_model: str = "ProsusAI/finbert",
        embedding_model: str = "all-MiniLM-L6-v2",
    ) -> RAGFeatures:
        """Build strictly point-in-time RAGFeatures from retrieved chunks and FinBERT scores."""
        as_of_utc = to_utc(as_of)
        if not scored_chunks:
            raise ValueError(
                f"Cannot build real RAGFeatures for {ticker} @ {as_of_utc.isoformat()}: zero retrieved chunks."
            )

        for sc in scored_chunks:
            if to_utc(sc.chunk.meta.as_of) > as_of_utc:
                raise ValueError(
                    f"Look-ahead violation in RAG feature generation for {ticker}: "
                    f"chunk {sc.chunk.meta.chunk_id} @ {sc.chunk.meta.as_of} > {as_of_utc}"
                )

        weights: list[float] = []
        sent_vals: list[float] = []
        conf_vals: list[float] = []
        risk_vals: list[float] = []
        catalyst_vals: list[float] = []
        trend_vals: list[float] = []
        embs: list[Sequence[float]] = []

        doc_ids: list[str] = []
        evidence_ids: list[str] = []
        sources: list[str] = []
        doc_types: list[str] = []
        dates: list[datetime] = []

        for rank, sc in enumerate(scored_chunks):
            chunk = sc.chunk
            cid = chunk.meta.chunk_id
            evidence_ids.append(cid)
            if chunk.meta.doc_id not in doc_ids:
                doc_ids.append(chunk.meta.doc_id)
            src = str(chunk.meta.extra.get("source") or chunk.meta.source_type.value)
            if src not in sources:
                sources.append(src)
            dt = chunk.meta.doc_type.value
            if dt not in doc_types:
                doc_types.append(dt)
            dates.append(to_utc(chunk.meta.as_of))

            if cid not in finbert_scores:
                raise KeyError(f"Missing FinBERT score for chunk {cid}")
            fb = finbert_scores[cid]
            pos = float(fb.get("positive", 0.0))
            neg = float(fb.get("negative", 0.0))
            neu = float(fb.get("neutral", 0.0))
            net_sent = max(-1.0, min(1.0, pos - neg))
            top_conf = max(pos, neg, neu)

            age_days = max(0.0, (as_of_utc - to_utc(chunk.meta.as_of)).total_seconds() / 86400.0)
            w = (0.5 ** (age_days / 90.0)) / (1.0 + 0.25 * rank)
            weights.append(w)
            sent_vals.append(net_sent)
            conf_vals.append(top_conf)

            sec_low = (chunk.meta.section or "").lower()
            text_low = chunk.text.lower()
            risk_boost = 0.25 if ("1a" in sec_low or "risk" in sec_low or "litigation" in text_low) else 0.0
            risk_vals.append(max(0.0, min(1.0, neg + risk_boost * neg)))

            is_catalyst = any(
                k in text_low
                for k in ("guidance", "outlook", "acquisition", "merger", "contract", "dividend", "launch", "beat")
            )
            catalyst_vals.append(net_sent if is_catalyst else net_sent * 0.35)

            is_trend = any(
                k in text_low
                for k in ("revenue", "margin", "growth", "operating", "earnings", "profit", "sales", "demand")
            )
            trend_vals.append(net_sent if is_trend else net_sent * 0.5)

            if chunk.embedding:
                embs.append(chunk.embedding)

        w_sum = sum(weights) or 1.0
        sentiment_score = max(-1.0, min(1.0, sum(w * v for w, v in zip(weights, sent_vals)) / w_sum))
        sentiment_conf = max(0.0, min(1.0, sum(w * v for w, v in zip(weights, conf_vals)) / w_sum))
        risk_score = max(0.0, min(1.0, sum(w * v for w, v in zip(weights, risk_vals)) / w_sum))
        catalyst_score = max(-1.0, min(1.0, sum(w * v for w, v in zip(weights, catalyst_vals)) / w_sum))
        trend_score = max(-1.0, min(1.0, sum(w * v for w, v in zip(weights, trend_vals)) / w_sum))

        # Momentum delta between newer half of chunks and older half
        newest_as_of = max(dates)
        oldest_as_of = min(dates)
        newest_age_days = round((as_of_utc - newest_as_of).total_seconds() / 86400.0, 2)

        scalars = [
            round(sentiment_score, 6),
            round(sentiment_conf, 6),
            round(risk_score, 6),
            round(catalyst_score, 6),
            round(trend_score, 6),
            round(float(len(evidence_ids)) / 10.0, 6),
            round(math.exp(-newest_age_days / 90.0), 6),
        ]
        feature_vector = list(scalars)
        if embs:
            avg_emb = _average_embeddings(embs, weights=weights[: len(embs)])
            slots = max(0, target_dim - len(feature_vector))
            feature_vector.extend(round(x, 6) for x in avg_emb[:slots])
        if len(feature_vector) < target_dim:
            feature_vector.extend([0.0] * (target_dim - len(feature_vector)))
        else:
            feature_vector = feature_vector[:target_dim]

        src_meta: dict[str, Any] = {
            "doc_ids": doc_ids,
            "sources": sources,
            "doc_types": doc_types,
            "chunks_used": len(evidence_ids),
            "newest_doc_as_of": newest_as_of.isoformat(),
            "oldest_doc_as_of": oldest_as_of.isoformat(),
            "newest_age_days": newest_age_days,
            "finbert_model": finbert_model,
            "embedding_model": embedding_model,
        }
        return RAGFeatures(
            ticker=ticker,
            as_of=as_of_utc,
            sentiment_score=round(sentiment_score, 4),
            sentiment_confidence=round(sentiment_conf, 4),
            risk_score=round(risk_score, 4),
            catalyst_score=round(catalyst_score, 4),
            trend_score=round(trend_score, 4),
            feature_vector=feature_vector,
            evidence_ids=evidence_ids,
            provenance="real",
            source_metadata=src_meta,
            metadata=src_meta,
        )

    def generate(
        self,
        analysis: FinancialAnalysis,
        state: AgentState,
        quant_signals: list[Signal] | None = None,
    ) -> list[Signal]:
        if not analysis.findings:
            return []

        findings_blob = json.dumps(
            [
                {
                    "category": f.category,
                    "statement": f.statement,
                    "polarity": f.polarity,
                    "magnitude": f.magnitude,
                    "horizon_days": f.horizon_days,
                    "chunk_ids": [e.chunk_id for e in f.evidence],
                }
                for f in analysis.findings
            ],
            indent=2,
        )
        reasoning = " ".join(
            s.thought or "" for s in state.trail.steps if s.kind == "reason"
        )[:3000]

        resp = self.llm.complete(
            SIGNAL.format(
                as_of=analysis.as_of.date(),
                ticker=analysis.ticker,
                findings=findings_blob,
                reasoning=reasoning or "(none)",
            ),
            system=SYSTEM.format(as_of=analysis.as_of.date()),
        )
        state.trail.total_tokens += resp.tokens
        raw = resp.json(default=[])
        if not isinstance(raw, list):
            raw = []

        signals: list[Signal] = []
        if not raw and analysis.findings:
            signals = self._generate_heuristic_signals(analysis, state)
        else:
            for item in raw:
                sig = self._build(item, analysis, state.evidence)
                if sig is None:
                    continue
                try:
                    sig.assert_point_in_time()
                except ValueError:
                    continue  # never emit a look-ahead signal, even silently
                if sig.confidence < self.settings.min_signal_confidence:
                    continue
                signals.append(sig)

        # Ensembling path: blend qualitative signals with quantitative signals if configured
        if self.settings.enable_ensemble and quant_signals:
            from alpha.analysis.ensemble import match_and_blend_signals

            signals = match_and_blend_signals(
                signals,
                quant_signals,
                weight_quant=self.settings.ensemble_quant_weight,
            )
            for s in signals:
                s.assert_point_in_time()
            signals = [
                s for s in signals if s.confidence >= self.settings.min_signal_confidence
            ]

        return signals

    def _build(
        self, item: dict, analysis: FinancialAnalysis, evidence: dict[str, Chunk]
    ) -> Signal | None:
        if not isinstance(item, dict):
            return None
        try:
            signal_type = SignalType(str(item["signal_type"]))
            direction = Direction(str(item["direction"]))
        except (KeyError, ValueError):
            return None

        cited = [cid for cid in item.get("chunk_ids", []) if cid in evidence]
        if not cited:
            return None

        confidence = self._temper(
            raw=item.get("confidence", 0.5),
            n_evidence=len(cited),
            newest=max(evidence[cid].meta.as_of for cid in cited),
            as_of=analysis.as_of,
        )
        rationale = str(item.get("rationale", "")).strip()
        if not rationale:
            return None

        return Signal(
            signal_id=stable_id(analysis.ticker, analysis.as_of, rationale[:120]),
            ticker=analysis.ticker,
            signal_type=signal_type,
            direction=direction,
            confidence=confidence,
            rationale=rationale,
            evidence=[build_evidence(evidence[cid]) for cid in cited[:5]],
            horizon_days=int(item.get("horizon_days") or self.settings.default_horizon_days),
            generated_at=analysis.as_of,
        )

    @staticmethod
    def _temper(raw, n_evidence: int, newest: datetime, as_of: datetime) -> float:
        """Discount stated confidence by evidence breadth and staleness."""
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = 0.5
        value = min(max(value, 0.0), MAX_RAW_CONFIDENCE)

        breadth = min(n_evidence, 4) / 4.0          # 1 source -> 0.25
        age_days = max((as_of - newest).days, 0)
        freshness = 0.5 ** (age_days / 180.0)       # 6-month half life

        return round(value * (0.4 + 0.35 * breadth + 0.25 * freshness), 4)

    def _generate_heuristic_signals(
        self, analysis: FinancialAnalysis, state: AgentState
    ) -> list[Signal]:
        signals: list[Signal] = []
        for f in analysis.findings:
            if not f.evidence:
                continue
            if f.category == "risk" or f.polarity == "negative":
                sig_type = SignalType.RISK_DISCLOSURE
                direction = Direction.SHORT
                conf = 0.52
            elif f.polarity == "positive":
                sig_type = SignalType.FUNDAMENTAL_TREND
                direction = Direction.LONG
                conf = 0.62
            else:
                sig_type = SignalType.CATALYST
                direction = Direction.LONG
                conf = 0.48

            newest = max(e.as_of for e in f.evidence)
            sig = Signal(
                signal_id=stable_id(analysis.ticker, sig_type.value, direction.value, f.statement[:60]),
                ticker=analysis.ticker,
                signal_type=sig_type,
                direction=direction,
                confidence=conf,
                rationale=f.statement,
                horizon_days=f.horizon_days or self.settings.default_horizon_days,
                generated_at=max(newest, state.as_of),
                evidence=f.evidence,
            )
            signals.append(sig)
        return signals


def _average_embeddings(
    vectors: Sequence[Sequence[float]], weights: Sequence[float] | None = None
) -> list[float]:
    if not vectors:
        return []
    dim = len(vectors[0])
    acc = [0.0] * dim
    w_list = list(weights) if weights is not None else [1.0] * len(vectors)
    w_sum = sum(w_list) or 1.0
    for vec, w in zip(vectors, w_list):
        for i in range(min(dim, len(vec))):
            acc[i] += float(vec[i]) * w
    acc = [v / w_sum for v in acc]
    norm = math.sqrt(sum(v * v for v in acc)) or 1.0
    return [v / norm for v in acc]
