"""The agentic reasoning loop.

Explicit state machine rather than a free-running ReAct loop: decompose ->
retrieve per sub-query -> reason (with tool calls) -> synthesise. Every
transition appends to a ReasoningTrail, which is a deliverable in its own
right (spec 3.9) and the thing you read when a signal turns out to be wrong.

The loop is plain Python. `alpha/agent/langgraph_adapter.py` wires the same
nodes into LangGraph when you want checkpointing and streaming; the logic
lives here so it stays testable without that dependency.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime

from alpha.agent.prompts import DECOMPOSE, REASON, SYSTEM
from alpha.agent.tools import ToolBox
from alpha.config import Settings, get_settings
from alpha.llm import LLM, get_llm
from alpha.retrieval.hybrid import HybridRetriever
from alpha.retrieval.rerank import apply_priors
from alpha.schemas import (
    AgentStep,
    Chunk,
    ReasoningTrail,
    RetrievalQuery,
    ScoredChunk,
)
from alpha.utils import get_logger, log_event

logger = get_logger("agent.orchestrator")


@dataclass
class AgentState:
    question: str
    ticker: str | None
    as_of: datetime
    trail: ReasoningTrail
    evidence: dict[str, Chunk] = field(default_factory=dict)
    tool_results: list[dict] = field(default_factory=list)
    confidence: float = 0.0
    step: int = 0


class ResearchAgent:
    def __init__(
        self,
        retriever: HybridRetriever,
        toolbox: ToolBox,
        llm: LLM | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.retriever = retriever
        self.toolbox = toolbox
        self.llm = llm or get_llm()
        self.settings = settings or get_settings()

    # -- public ------------------------------------------------------------

    def run(self, question: str, ticker: str | None, as_of: datetime) -> AgentState:
        state = AgentState(
            question=question, ticker=ticker, as_of=as_of,
            trail=ReasoningTrail(question=question),
        )
        subqueries = self._decompose(state)
        for sq in subqueries:
            self._retrieve(state, sq)
        self._reason(state)
        return state

    # -- nodes -------------------------------------------------------------

    def _decompose(self, state: AgentState) -> list[str]:
        resp = self.llm.complete(
            DECOMPOSE.format(
                question=state.question,
                ticker=state.ticker or "unspecified",
                max_subqueries=self.settings.agent_max_subqueries,
            ),
            system=self._system(state),
        )
        state.trail.total_tokens += resp.tokens
        subs = resp.json(default=[])
        if not isinstance(subs, list) or not subs:
            subs = [state.question]  # degrade to the original question
        subs = [str(s) for s in subs][: self.settings.agent_max_subqueries]

        state.trail.add(
            AgentStep(index=self._next(state), kind="plan",
                      thought="Decomposed into: " + " | ".join(subs))
        )
        return subs

    def _retrieve(self, state: AgentState, subquery: str) -> list[ScoredChunk]:
        result = self.retriever.retrieve(
            RetrievalQuery(
                text=subquery,
                tickers=[state.ticker] if state.ticker else [],
                as_of=state.as_of,  # the point-in-time gate
                top_k=8,
                graph_hops=1,
            )
        )
        result = apply_priors(result, now=state.as_of)
        for sc in result.chunks:
            state.evidence[sc.chunk.meta.chunk_id] = sc.chunk

        state.trail.add(
            AgentStep(
                index=self._next(state), kind="retrieve", thought=subquery,
                evidence_chunk_ids=[sc.chunk.meta.chunk_id for sc in result.chunks],
                tool_output={"latency_ms": result.latency_ms,
                             "n_graph_edges": len(result.graph_context)},
            )
        )
        return result.chunks

    def _reason(self, state: AgentState) -> None:
        call_history: list[tuple[str, str]] = []
        empty_search_calls = 0
        token_budget = getattr(self.settings, "agent_token_budget", 50000)

        for _ in range(self.settings.agent_max_steps):
            if state.trail.total_tokens >= token_budget:
                log_event(
                    logger,
                    logging.WARNING,
                    "agent_token_budget_exceeded",
                    tokens=state.trail.total_tokens,
                    budget=token_budget,
                )
                state.trail.add(
                    AgentStep(
                        index=self._next(state),
                        kind="plan",
                        thought=f"Token budget reached ({state.trail.total_tokens} >= {token_budget}). Stopping reasoning loop.",
                    )
                )
                return

            resp = self.llm.complete(
                REASON.format(
                    as_of=state.as_of.date(),
                    question=state.question,
                    evidence=render_evidence(state.evidence.values()),
                    tool_results=json.dumps(state.tool_results[-6:], default=str)[:4000],
                ),
                system=self._system(state),
                tools=self.toolbox.specs,
            )
            state.trail.total_tokens += resp.tokens
            payload = resp.json(default={}) or {}

            state.confidence = float(payload.get("confidence", state.confidence) or 0.0)
            state.trail.add(
                AgentStep(
                    index=self._next(state),
                    kind="reason",
                    thought=str(payload.get("reasoning", ""))[:4000],
                    evidence_chunk_ids=list(state.evidence),
                )
            )

            # Resolve tool call from structured tool_calls or JSON payload
            tool = None
            if resp.tool_calls:
                tc = resp.tool_calls[0]
                tool = {"name": tc.get("name"), "input": tc.get("input", {})}
            elif payload.get("needs_tool") and isinstance(payload.get("tool"), dict):
                tool = payload.get("tool")

            if not tool or not isinstance(tool, dict) or not tool.get("name"):
                return

            name = str(tool["name"])
            payload_in = tool.get("input") or {}
            canonical_input = json.dumps(payload_in, sort_keys=True, default=str)

            # Circuit breaker check: detect repeated identical calls
            call_sig = (name, canonical_input)
            call_history.append(call_sig)
            if call_history.count(call_sig) >= 3:
                log_event(
                    logger,
                    logging.WARNING,
                    "agent_circuit_breaker_tripped",
                    tool=name,
                    repeated_count=call_history.count(call_sig),
                )
                state.trail.add(
                    AgentStep(
                        index=self._next(state),
                        kind="plan",
                        thought=f"Circuit breaker tripped: repeated identical call to tool '{name}'. Halting tool loop.",
                    )
                )
                return

            output = self.toolbox.call(name, payload_in if isinstance(payload_in, dict) else {})
            state.tool_results.append({"tool": name, "input": payload_in, "output": output})

            state.trail.add(
                AgentStep(
                    index=self._next(state),
                    kind="tool",
                    tool_name=name,
                    tool_input=payload_in,
                    tool_output=_truncate(output),
                )
            )

            # a search tool that returned passages must feed back into evidence
            if name == "search_documents" and isinstance(output, list):
                if not output:
                    empty_search_calls += 1
                    if empty_search_calls >= 2:
                        state.trail.add(
                            AgentStep(
                                index=self._next(state),
                                kind="plan",
                                thought="No additional matching documents found; proceeding to synthesis.",
                            )
                        )
                        return
                ids = [row.get("chunk_id") for row in output if isinstance(row, dict)]
                for chunk in self.retriever.vector_store.get([i for i in ids if i]):
                    if chunk.meta.as_of <= state.as_of:
                        state.evidence[chunk.meta.chunk_id] = chunk

    # -- helpers -----------------------------------------------------------

    def _system(self, state: AgentState) -> str:
        return SYSTEM.format(as_of=state.as_of.date())

    @staticmethod
    def _next(state: AgentState) -> int:
        state.step += 1
        return state.step


def render_evidence(chunks, limit: int = 24, chars: int = 1200) -> str:
    parts = []
    for chunk in list(chunks)[:limit]:
        parts.append(
            f"<chunk id=\"{chunk.meta.chunk_id}\" "
            f"date=\"{chunk.meta.as_of:%Y-%m-%d}\" "
            f"source=\"{chunk.meta.doc_type.value}\" "
            f"section=\"{chunk.meta.section or ''}\">\n"
            f"{chunk.text[:chars]}\n</chunk>"
        )
    return "\n\n".join(parts) if parts else "(no evidence retrieved)"


def _truncate(value, limit: int = 2000):
    """Keep tool output out of the trail if it is huge, but keep it readable."""
    text = json.dumps(value, default=str)
    if len(text) <= limit:
        return value
    return {"truncated": True, "preview": text[:limit], "original_chars": len(text)}
