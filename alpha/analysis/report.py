"""Narrative research report assembly (spec 3.9)."""

from __future__ import annotations

import json
import logging

from alpha.agent.orchestrator import AgentState
from alpha.agent.prompts import REPORT, SYSTEM
from alpha.llm import LLM, format_provider_error, get_llm
from alpha.schemas import FinancialAnalysis, ResearchOutput, Signal
from alpha.utils import get_logger, log_event

logger = get_logger("analysis.report")


class ReportWriter:
    def __init__(self, llm: LLM | None = None) -> None:
        self.llm = llm or get_llm()

    def write(
        self, state: AgentState, analysis: FinancialAnalysis, signals: list[Signal]
    ) -> ResearchOutput:
        raw_text = ""
        fallback_note = ""
        try:
            resp = self.llm.complete(
                REPORT.format(
                    question=state.question,
                    ticker=analysis.ticker,
                    as_of=state.as_of.date(),
                    findings=json.dumps(
                        [f.model_dump(mode="json") for f in analysis.findings], indent=2
                    )[:6000],
                    signals=json.dumps(
                        [s.model_dump(mode="json") for s in signals], indent=2
                    )[:4000],
                ),
                system=SYSTEM.format(as_of=state.as_of.date()),
            )
            state.trail.total_tokens += resp.tokens
            raw_text = resp.text.strip()
        except Exception as exc:
            if type(exc).__name__ in ("ProviderUnavailableError", "AuthenticationError", "PermissionDeniedError"):
                raise
            if not analysis.findings:
                raise
            log_event(logger, logging.WARNING, "report_writer_fallback", error=str(exc))
            fallback_note = (
                f"\n\n> *Narrative summary assembled from extracted findings ({format_provider_error(exc)}).*"
            )
        markdown = (
            raw_text
            if raw_text and raw_text not in ("{}", "[]")
            else self._fallback(analysis, signals) + fallback_note
        )

        return ResearchOutput(
            question=state.question,
            ticker=analysis.ticker,
            as_of=state.as_of,
            report_markdown=markdown,
            signals=signals,
            analysis=analysis,
            trail=state.trail,
            confidence=(
                sum(s.confidence for s in signals) / len(signals) if signals else 0.0
            ),
        )

    @staticmethod
    def _fallback(analysis: FinancialAnalysis, signals: list[Signal]) -> str:
        lines = [f"# {analysis.ticker} — research note ({analysis.as_of:%Y-%m-%d})", ""]
        if not analysis.findings:
            lines.append("No supportable findings were extracted from the available evidence.")
            return "\n".join(lines)
        lines.append("## Findings")
        for f in analysis.findings:
            lines.append(f"- **{f.category}** ({f.polarity}, {f.magnitude:+.2f}): {f.statement}")
        lines += ["", "## Signals"]
        lines += (
            [
                f"- {s.direction.value.upper()} {s.ticker} · {s.signal_type.value} · "
                f"conf {s.confidence:.2f} · {s.horizon_days}d — {s.rationale}"
                for s in signals
            ]
            or ["- None. Evidence did not support a directional view."]
        )
        return "\n".join(lines)
