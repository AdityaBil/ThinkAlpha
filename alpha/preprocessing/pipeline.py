"""Chunk -> enrich -> dedup. The full preprocessing stage."""

from __future__ import annotations

import hashlib

from alpha.config import Settings, get_settings
from alpha.preprocessing.chunker import SemanticChunker
from alpha.preprocessing.metadata import enrich
from alpha.schemas import Chunk, RawDocument


class Preprocessor:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.chunker = SemanticChunker(self.settings)

    def run(self, docs: list[RawDocument]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for doc in docs:
            chunks.extend(self.chunker.chunk(doc))
        chunks = [enrich(c) for c in chunks]
        return self.dedup(chunks)

    @staticmethod
    def dedup(chunks: list[Chunk]) -> list[Chunk]:
        """Drop duplicates by normalised content hash, keeping the EARLIEST.

        Filings repeat boilerplate verbatim quarter after quarter. Without
        this, retrieval returns eight copies of the same risk factor and the
        agent's context window fills with noise.

        Keeping the earliest copy is the point-in-time-correct choice: it
        records when the market first saw that language. Keeping the latest
        would make old boilerplate look like fresh disclosure and quietly
        inflate any recency-weighted score built on top of it.
        """
        best: dict[str, Chunk] = {}
        order: list[str] = []
        for c in chunks:
            body = c.text.split("\n", 1)[-1]  # strip the metadata header
            key = hashlib.sha1(" ".join(body.lower().split()).encode()).hexdigest()
            existing = best.get(key)
            if existing is None:
                best[key] = c
                order.append(key)
            elif c.meta.as_of < existing.meta.as_of:
                best[key] = c
        return [best[k] for k in order]
