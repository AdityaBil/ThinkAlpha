"""Cross-encoder style reranking via the LLM, plus a cheap heuristic prior.

The heuristic runs always; the LLM rerank is opt-in because it costs a call
per batch. Recency and section priors matter a lot in filings: a risk factor
from the current 10-K outranks the identical paragraph from three years ago.
"""

from __future__ import annotations

from datetime import datetime

from alpha.llm import LLM, get_llm
from alpha.schemas import RetrievalResult
from alpha.utils import to_utc, utcnow

SECTION_PRIOR = {
    "item 7": 1.20,   # MD&A -- management's own framing
    "item 1a": 1.15,  # risk factors
    "qa": 1.15,       # unscripted answers
    "item 8": 1.05,
    "prepared_remarks": 1.00,
}

RERANK_PROMPT = """Rate how directly each passage helps answer the question.

Question: {question}

Passages:
{passages}

Return a JSON array of objects: {{"id": <passage number>, "score": <0-10 integer>}}
Score 0 for passages that are boilerplate or off-topic. Return the JSON array only."""


def recency_weight(as_of: datetime, now: datetime, half_life_days: float = 365.0) -> float:
    age = max((to_utc(now) - to_utc(as_of)).days, 0)
    return 0.5 ** (age / half_life_days)


def apply_priors(result: RetrievalResult, now: datetime | None = None) -> RetrievalResult:
    now_dt = to_utc(now) if now else (result.query.as_of or utcnow())
    for sc in result.chunks:
        section = (sc.chunk.meta.section or "").lower()
        prior = next((v for k, v in SECTION_PRIOR.items() if section.startswith(k)), 1.0)
        rec = 0.6 + 0.4 * recency_weight(sc.chunk.meta.as_of, now_dt)
        sc.components["section_prior"] = prior
        sc.components["recency"] = round(rec, 4)
        sc.score *= prior * rec
    result.chunks.sort(key=lambda s: s.score, reverse=True)
    return result


class LLMReranker:
    def __init__(self, llm: LLM | None = None, batch: int = 20) -> None:
        self.llm = llm or get_llm()
        self.batch = batch

    def rerank(self, result: RetrievalResult, top_k: int | None = None) -> RetrievalResult:
        chunks = result.chunks[: self.batch]
        if not chunks:
            return result

        passages = "\n\n".join(
            f"[{i}] {sc.chunk.text[:700]}" for i, sc in enumerate(chunks)
        )
        scores = self.llm.complete(
            RERANK_PROMPT.format(question=result.query.text, passages=passages)
        ).json(default=[])

        if isinstance(scores, list) and scores:
            by_id = {int(s["id"]): float(s["score"]) for s in scores if "id" in s}
            for i, sc in enumerate(chunks):
                rel = by_id.get(i)
                if rel is not None:
                    sc.components["llm_rerank"] = rel
                    # blend rather than replace: fusion rank still carries signal
                    sc.score = sc.score * (0.3 + 0.7 * (rel / 10.0))
            chunks.sort(key=lambda s: s.score, reverse=True)
            chunks = [c for c in chunks if c.components.get("llm_rerank", 1) > 0]

        result.chunks = chunks[: top_k or result.query.top_k]
        return result
