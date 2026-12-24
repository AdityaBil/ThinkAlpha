"""LLM-based entity + relation extraction for the knowledge graph.

Runs only on chunks that pass a relevance gate -- extracting relations from
every chunk of every 10-K is expensive and mostly returns boilerplate.
Entity resolution is intentionally simple (normalised name + label); replace
`resolve` with a ticker/CIK-backed resolver before you trust cross-document
joins.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable

from alpha.llm import LLM, ProviderUnavailableError, format_provider_error, get_llm
from alpha.schemas import (
    Chunk,
    ExtractionResult,
    GraphEdge,
    GraphNode,
    NodeLabel,
)
from alpha.utils import get_logger, log_event, stable_id

logger = get_logger("extraction")

RELATION_VOCAB = [
    "executive_of", "board_member_of", "subsidiary_of", "parent_of",
    "supplier_to", "customer_of", "competitor_of", "operates_in",
    "acquired", "invested_in", "reports_metric", "exposed_to", "mentions",
]

SYSTEM = (
    "You extract a knowledge graph from financial documents. "
    "You never infer facts that are not stated in the text. "
    "You return JSON only, with no commentary."
)

PROMPT = """Extract entities and relationships from the excerpt below.

Allowed node labels: Company, Person, Event, Industry, Metric
Allowed relations: {relations}

Rules:
- Only extract relationships explicitly stated or unambiguously implied by the text.
- Use the full name as written. Do not abbreviate or expand.
- If a relationship's subject is the filing company, use its name: {company}
- Return [] if the excerpt contains no extractable relationships.

Return a JSON array where each element is:
{{"source": {{"name": str, "label": str}},
  "relation": str,
  "target": {{"name": str, "label": str}},
  "confidence": float between 0 and 1}}

EXCERPT:
{text}
"""

# chunks worth spending an LLM call on
_SIGNAL_TERMS = re.compile(
    r"\b(acquisition|acquired|merger|subsidiary|supplier|customer|competitor|"
    r"partnership|joint venture|appointed|resigned|chief executive|chief financial|"
    r"segment|guidance|contract|litigation|divest)\b",
    re.IGNORECASE,
)


def is_extraction_worthy(chunk: Chunk) -> bool:
    if chunk.meta.section and any(
        k in chunk.meta.section.lower() for k in ("item 1", "item 7", "qa", "prepared")
    ):
        return bool(_SIGNAL_TERMS.search(chunk.text))
    return len(_SIGNAL_TERMS.findall(chunk.text)) >= 2


class RelationExtractor:
    def __init__(self, llm: LLM | None = None) -> None:
        self.llm = llm or get_llm()
        self.last_warning: str | None = None
        self.last_completed_calls: int = 0
        self.last_skipped_calls: int = 0

    def extract(self, chunk: Chunk, company: str | None = None) -> ExtractionResult:
        prompt = PROMPT.format(
            relations=", ".join(RELATION_VOCAB),
            company=company or chunk.meta.ticker or "the filing company",
            text=chunk.text[:6000],
        )
        raw = self.llm.complete(prompt, system=SYSTEM).json(default=[])
        if not isinstance(raw, list):
            return ExtractionResult()

        nodes: dict[str, GraphNode] = {}
        edges: list[GraphEdge] = []

        for item in raw:
            try:
                src = self._node(item["source"])
                tgt = self._node(item["target"])
                relation = item["relation"]
            except (KeyError, TypeError, ValueError):
                continue
            if relation not in RELATION_VOCAB:
                continue
            nodes[src.node_id] = src
            nodes[tgt.node_id] = tgt
            edges.append(
                GraphEdge(
                    source_id=src.node_id,
                    target_id=tgt.node_id,
                    relation=relation,
                    as_of=chunk.meta.as_of,
                    doc_id=chunk.meta.doc_id,
                    confidence=float(item.get("confidence", 0.7)),
                    props={"chunk_id": chunk.meta.chunk_id},
                )
            )
        return ExtractionResult(nodes=list(nodes.values()), edges=edges)

    def extract_many(
        self,
        chunks: list[Chunk],
        company: str | None = None,
        max_calls: int = 8,
        max_seconds: float | None = 25.0,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> ExtractionResult:
        self.last_warning = None
        self.last_completed_calls = 0
        self.last_skipped_calls = 0
        candidates = [c for c in chunks if is_extraction_worthy(c)]
        candidates.sort(
            key=lambda c: (-len(_SIGNAL_TERMS.findall(c.text)), c.meta.position),
        )
        selected = candidates[:max_calls]
        nodes: dict[str, GraphNode] = {}
        edges: list[GraphEdge] = []
        deadline = (time.monotonic() + max_seconds) if max_seconds is not None else None
        for idx, chunk in enumerate(selected):
            if deadline is not None and idx > 0 and time.monotonic() >= deadline:
                self.last_skipped_calls = len(selected) - idx
                self.last_warning = (
                    f"Graph extraction paused after {idx}/{len(selected)} sections (time budget reached)."
                )
                log_event(
                    logger,
                    logging.WARNING,
                    "graph_extraction_budget_reached",
                    completed_calls=idx,
                    skipped=len(selected) - idx,
                )
                break
            try:
                result = self.extract(chunk, company)
            except ProviderUnavailableError:
                raise
            except Exception as exc:
                if type(exc).__name__ in ("AuthenticationError", "PermissionDeniedError"):
                    raise
                self.last_skipped_calls = len(selected) - idx
                self.last_warning = (
                    f"Graph extraction stopped after {idx}/{len(selected)} sections: "
                    f"{format_provider_error(exc)}"
                )
                log_event(
                    logger,
                    logging.WARNING,
                    "graph_extraction_stopped",
                    chunk_id=chunk.meta.chunk_id,
                    completed_calls=idx,
                    error=str(exc),
                )
                break
            self.last_completed_calls = idx + 1
            for n in result.nodes:
                nodes[n.node_id] = n
            edges.extend(result.edges)
            if progress_cb is not None:
                progress_cb(idx + 1, len(selected))
        return ExtractionResult(nodes=list(nodes.values()), edges=edges)

    @staticmethod
    def _node(raw: dict) -> GraphNode:
        name = str(raw["name"]).strip()
        label = NodeLabel(raw.get("label", "Company"))
        if not name:
            raise ValueError("empty entity name")
        return GraphNode(node_id=resolve(name, label), label=label, name=name)


_LEGAL_SUFFIX = re.compile(
    r"\b(inc|incorporated|corp|corporation|llc|ltd|limited|plc|co|company|group|holdings)\b\.?",
    re.IGNORECASE,
)


def resolve(name: str, label: NodeLabel) -> str:
    """Canonical node id. Naive but deterministic -- swap for a ticker/CIK
    resolver before relying on cross-document entity joins."""
    canon = _LEGAL_SUFFIX.sub("", name.lower())
    canon = re.sub(r"[^a-z0-9 ]", "", canon)
    canon = " ".join(canon.split())
    return stable_id(label.value, canon or name.lower())
