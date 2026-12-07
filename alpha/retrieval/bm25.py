"""Minimal BM25 with the same point-in-time filtering as the vector store.

Kept dependency-free on purpose. Lexical search matters more in finance than
in most RAG domains: exact tokens like "goodwill impairment", "DSO", or a
specific segment name are exactly what a dense embedding smooths away.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

from alpha.schemas import Chunk, RetrievalQuery, ScoredChunk
from alpha.utils import to_utc

TOKEN = re.compile(r"[a-z0-9][a-z0-9'\-]*")
STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "for", "on", "is", "are",
    "was", "were", "be", "been", "as", "at", "by", "with", "that", "this", "it",
}


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP and len(t) > 1]


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self._docs: dict[str, Chunk] = {}
        self._tf: dict[str, Counter] = {}
        self._df: Counter = Counter()
        self._len: dict[str, int] = {}
        self._postings: dict[str, set[str]] = defaultdict(set)
        self._avg_len = 0.0

    def add(self, chunks: list[Chunk]) -> int:
        for c in chunks:
            cid = c.meta.chunk_id
            if cid in self._docs:
                continue
            toks = tokenize(c.text)
            tf = Counter(toks)
            self._docs[cid] = c
            self._tf[cid] = tf
            self._len[cid] = len(toks)
            for term in tf:
                self._df[term] += 1
                self._postings[term].add(cid)
        self._avg_len = (sum(self._len.values()) / len(self._len)) if self._len else 0.0
        return len(chunks)

    def search(self, query: RetrievalQuery) -> list[ScoredChunk]:
        q_terms = tokenize(query.text)
        if not q_terms:
            return []
        n = len(self._docs) or 1
        candidates: set[str] = set()
        for term in q_terms:
            candidates |= self._postings.get(term, set())

        scored: list[ScoredChunk] = []
        for cid in candidates:
            chunk = self._docs[cid]
            if not self._matches(chunk, query):
                continue
            score = 0.0
            dl = self._len[cid] or 1
            for term in q_terms:
                f = self._tf[cid].get(term, 0)
                if not f:
                    continue
                idf = math.log(1 + (n - self._df[term] + 0.5) / (self._df[term] + 0.5))
                denom = f + self.k1 * (1 - self.b + self.b * dl / (self._avg_len or 1))
                score += idf * (f * (self.k1 + 1)) / denom
            if score > 0:
                scored.append(
                    ScoredChunk(chunk=chunk, score=score,
                                components={"bm25": score}, retriever="bm25")
                )
        scored.sort(key=lambda s: s.score, reverse=True)
        return scored[: query.top_k]

    @staticmethod
    def _matches(chunk: Chunk, q: RetrievalQuery) -> bool:
        m = chunk.meta
        if q.as_of and to_utc(m.as_of) > to_utc(q.as_of):
            return False
        if q.tickers and (m.ticker or "") not in q.tickers:
            return False
        if q.source_types and m.source_type not in q.source_types:
            return False
        return True
