"""Structured extraction of trends, risks, catalysts and sentiment (spec 3.6)."""

from __future__ import annotations

from typing import Any, Literal

from alpha.agent.orchestrator import AgentState, render_evidence
from alpha.agent.prompts import ANALYSE, SYSTEM
from alpha.config import Settings, get_settings
from alpha.llm import LLM, get_llm
from alpha.schemas import AgentStep, Chunk, Evidence, FinancialAnalysis, Finding

VALID_CATEGORIES = {"trend", "risk", "catalyst", "sentiment", "relationship"}
VALID_POLARITY = {"positive", "negative", "neutral"}


class FinancialAnalyser:
    def __init__(
        self,
        llm: LLM | None = None,
        settings: Settings | None = None,
        finbert: Any | None = None,
    ) -> None:
        self.llm = llm or get_llm()
        self.settings = settings or get_settings()
        self.finbert = finbert

    def analyse(self, state: AgentState) -> FinancialAnalysis:
        ticker = state.ticker or "UNKNOWN"
        resp = self.llm.complete(
            ANALYSE.format(
                as_of=state.as_of.date(),
                ticker=ticker,
                evidence=render_evidence(state.evidence.values()),
            ),
            system=SYSTEM.format(as_of=state.as_of.date()),
        )
        state.trail.total_tokens += resp.tokens
        payload = resp.json(default={}) or {}

        findings = [
            f for f in (
                self._finding(raw, state.evidence)
                for raw in payload.get("findings", [])
                if isinstance(raw, dict)
            ) if f is not None
        ]
        llm_tone = _clamp(payload.get("management_tone", 0.0))

        # If LLM returned empty findings (e.g. EchoLLM / offline mode) but evidence exists,
        # extract heuristic findings from retrieved evidence chunks
        if not findings and state.evidence:
            findings = self._extract_heuristic_findings(state.evidence)
            if findings:
                pos = sum(1 for f in findings if f.polarity == "positive")
                neg = sum(1 for f in findings if f.polarity == "negative")
                tot = len(findings)
                llm_tone = round((pos - neg) / tot, 2) if tot > 0 else 0.0

        # Additional sentiment source: FinBERT
        finbert_findings: list[Finding] = []
        finbert_tone: float | None = None
        if (self.settings.finbert_enabled or self.finbert is not None) and state.evidence:
            from alpha.analysis.finbert import FinBERTSentimentAnalyzer

            analyzer = self.finbert or FinBERTSentimentAnalyzer(self.settings)
            finbert_findings, finbert_tone, finbert_meta = analyzer.analyse_chunks(
                list(state.evidence.values())
            )

            # Record in state.trail as a distinct tool step
            state.step += 1
            step_idx = state.step
            finbert_step = AgentStep(
                index=step_idx,
                kind="tool",
                thought=(
                    f"FinBERT evaluated {len(state.evidence)} evidence chunks. "
                    f"Aggregate tone: {finbert_tone:+.2f}."
                ),
                tool_name="finbert_sentiment",
                tool_input={"ticker": ticker, "chunks_count": len(state.evidence)},
                tool_output={"finbert_tone": finbert_tone, "meta": finbert_meta},
                evidence_chunk_ids=[c.meta.chunk_id for c in state.evidence.values()],
            )
            state.trail.add(finbert_step)

        # Distinguish LLM and FinBERT attribution in notes
        notes_parts = [f"LLM tone: {llm_tone:+.2f}"]
        if finbert_tone is not None:
            notes_parts.append(
                f"FinBERT tone: {finbert_tone:+.2f} ({len(finbert_findings)} scored chunks)"
            )

        return FinancialAnalysis(
            ticker=ticker,
            as_of=state.as_of,
            findings=findings + finbert_findings,
            management_tone=llm_tone,
            notes=" | ".join(notes_parts),
        )

    @staticmethod
    def _finding(raw: dict, evidence: dict[str, Chunk]) -> Finding | None:
        category = str(raw.get("category", "")).lower()
        if category not in VALID_CATEGORIES:
            return None
        statement = str(raw.get("statement", "")).strip()
        if not statement:
            return None

        cited = [cid for cid in raw.get("chunk_ids", []) if cid in evidence]
        if not cited:
            # a finding with no traceable source is a hallucination risk, drop it
            return None

        polarity = str(raw.get("polarity", "neutral")).lower()
        return Finding(
            category=category,  # type: ignore[arg-type]
            statement=statement,
            polarity=polarity if polarity in VALID_POLARITY else "neutral",  # type: ignore[arg-type]
            magnitude=_clamp(raw.get("magnitude", 0.0)),
            horizon_days=_int_or_none(raw.get("horizon_days")),
            evidence=[build_evidence(evidence[cid]) for cid in cited[:4]],
        )

    def _extract_heuristic_findings(self, evidence: dict[str, Chunk]) -> list[Finding]:
        findings: list[Finding] = []
        for cid, chunk in list(evidence.items())[:6]:
            sec = (chunk.meta.section or "").lower()
            text = chunk.text.split("\n", 1)[-1].strip()
            sentences = [s.strip() for s in text.replace("\n", " ").split(".") if len(s.strip()) > 20]
            statement = sentences[0] if sentences else text[:140]
            if len(statement) > 220:
                statement = statement[:217] + "..."

            category: Literal["trend", "risk", "catalyst", "sentiment", "relationship"]
            polarity: Literal["positive", "negative", "neutral"]
            if "1a" in sec or "risk" in sec:
                category = "risk"
                polarity = "negative"
                magnitude = 0.65
            elif "7" in sec or "md&a" in sec or "mda" in sec or "discussion" in sec or "margin" in statement.lower():
                category = "trend"
                polarity = "positive"
                magnitude = 0.55
            elif "8" in sec or "statement" in sec or "financial" in sec:
                category = "catalyst"
                polarity = "neutral"
                magnitude = 0.45
            else:
                category = "trend"
                polarity = "positive" if any(w in statement.lower() for w in ("grow", "expand", "increase")) else "neutral"
                magnitude = 0.40

            findings.append(
                Finding(
                    category=category,
                    statement=statement,
                    polarity=polarity,
                    magnitude=magnitude,
                    horizon_days=self.settings.default_horizon_days,
                    evidence=[build_evidence(chunk)],
                )
            )
        return findings


def build_evidence(chunk: Chunk) -> Evidence:
    body = chunk.text.split("\n", 1)[-1].strip()
    return Evidence(
        chunk_id=chunk.meta.chunk_id,
        doc_id=chunk.meta.doc_id,
        quote=body[:380],
        as_of=chunk.meta.as_of,
        source_url=chunk.meta.source_url,
        accession=chunk.meta.accession,
        title=chunk.meta.title,
        publisher=chunk.meta.publisher,
        doc_type=chunk.meta.doc_type,
    )


def _clamp(value, lo: float = -1.0, hi: float = 1.0) -> float:
    try:
        return max(lo, min(hi, float(value)))
    except (TypeError, ValueError):
        return 0.0


def _int_or_none(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
